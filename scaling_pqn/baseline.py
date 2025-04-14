"""This script uses BatchRenorm for more effective batch normalization in long training runs."""

import ast
import dataclasses
import logging
import os
import sys
import time
from functools import partial
from pathlib import Path
from typing import Any, TypedDict

import chex
import hydra
import hydra_zen
import hydra_zen.typing
import jax
import jax.experimental
import jax.numpy as jnp
import numpy as np
import omegaconf
import optax
import rich
import rich.logging
import rich.syntax
import yaml
from craftax.craftax_env import make_craftax_env_from_name
from flax.training.train_state import TrainState
from flax.traverse_util import flatten_dict, unflatten_dict
from gymnax.environments.environment import (  # noqa
    Environment,
    EnvParams,
    EnvState,
    TEnvParams,
    TEnvState,
)
from hydra.conf import HydraConf
from hydra.core.hydra_config import HydraConfig
from jax.experimental.shard_map import shard_map
from jax.sharding import AbstractMesh, Mesh, PartitionSpec, get_abstract_mesh
from omegaconf import OmegaConf
from safetensors.flax import load_file, save_file
from xtils.jitpp import Static

import wandb
from scaling_pqn.config import Config
from scaling_pqn.craftax_wrappers import BatchEnvWrapper, LogWrapper, OptimisticResetVecEnvWrapper
from scaling_pqn.networks.rnn import RNNQNetwork
from scaling_pqn.slurm_env import SlurmDistributedEnv
from scaling_pqn.utils import (
    dataclass,
    register_dataclass,
    scan_with_progress,
)

logger = logging.getLogger(__name__)
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

SCRATCH = Path(os.environ["SCRATCH"])
omegaconf.OmegaConf.register_new_resolver("eval", ast.literal_eval)
omegaconf.OmegaConf.register_new_resolver("min", min)
omegaconf.OmegaConf.register_new_resolver("max", max)

# Trying to use this to cut down the time to jit the training function (current ~5 minutes)
# jax.config.update("jax_compilation_cache_dir", "/tmp/jax_cache")
# jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
# jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
# jax.config.update(
#     "jax_persistent_cache_enable_xla_caches", "xla_gpu_per_fusion_autotune_cache_dir"
# )


if "SLURM_JOB_ID" in os.environ:
    SLURM_ENV = SlurmDistributedEnv()
    omegaconf.OmegaConf.register_new_resolver(
        "slurm_env", lambda attribute: getattr(SLURM_ENV, attribute)
    )
else:
    SLURM_ENV = None

    def _error(*args):
        raise RuntimeError("'slurm_env' resolver is only usable when in a SLURM job!")

    omegaconf.OmegaConf.register_new_resolver("slurm_env", _error)

# cs = ConfigStore.instance()
# cs.store("base_config", Config)

type HydraConfigFor[T] = hydra_zen.typing.Builds[type[T]]
type HydraPartialConfigFor[T] = hydra_zen.typing.PartialBuilds[type[T]]


@register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class Transition:
    # todo: could be put into a sub-dataclass for the network outputs or similar.
    last_hs: list[tuple[jax.Array, jax.Array]]
    obs: jax.Array
    action: jax.Array
    reward: jax.Array
    done: jax.Array
    last_done: jax.Array
    last_action: jax.Array
    q_vals: jax.Array


class CustomTrainState(TrainState):
    batch_stats: Any
    timesteps: int = 0
    n_updates: int = 0
    grad_steps: int = 0


@register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class ExplorationState:
    hs: list[tuple[jax.Array, jax.Array]]
    obs: jax.Array
    done: jax.Array
    action: jax.Array
    env_state: EnvState
    # rng: chex.PRNGKey

    @classmethod
    def init(
        cls,
        env_key: chex.PRNGKey,
        env: Static[BatchEnvWrapper | OptimisticResetVecEnvWrapper],
        env_params: Static[EnvParams],
        network: Static[RNNQNetwork],
        num_envs: Static[int],
    ):
        # rng, env_key = jax.random.split(rng)
        _initial_obs, _initial_env_state = env.reset(env_key, env_params)
        return ExplorationState(
            hs=network.initialize_carry(num_envs),
            obs=_initial_obs,
            done=jnp.zeros((num_envs), dtype=bool),
            action=jnp.zeros((num_envs), dtype=int),
            env_state=_initial_env_state,
            # rng=rng,
        )


class Metrics(TypedDict):
    td_loss: jax.Array
    qvals: jax.Array
    discount: jax.Array
    returned_episode: jax.Array
    returned_episode_lengths: jax.Array
    returned_episode_returns: jax.Array
    timestep: jax.Array
    update_steps: int


@dataclass
class RunnerState:
    train_state: CustomTrainState
    memory_transitions: Transition  # (removed)
    expl_state: ExplorationState
    test_metrics: dict | None  # why is this in here?
    rng: chex.PRNGKey


class Results(TypedDict):
    runner_state: RunnerState
    train_metrics: dict[str, jax.Array]
    test_metrics: dict[str, jax.Array]


def make_train(config: Config):
    return Baseline.from_config(config).train


@register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class Baseline:
    env: Static[OptimisticResetVecEnvWrapper | BatchEnvWrapper]
    env_params: EnvParams
    test_env: Static[OptimisticResetVecEnvWrapper | BatchEnvWrapper]
    test_env_params: EnvParams
    network: Static[RNNQNetwork]
    config: Config
    eps_scheduler: Static[optax.Schedule]
    lr: Static[optax.ScalarOrSchedule]

    @classmethod
    def from_config(cls, config: Config):
        assert (config.NUM_STEPS * config.NUM_ENVS) % config.NUM_MINIBATCHES == 0, (
            "NUM_MINIBATCHES must divide NUM_STEPS*NUM_ENVS"
        )
        env, env_params, test_env, test_env_params = cls.make_envs(config)
        network = cls.make_network(env, env_params, config)

        eps_scheduler = optax.linear_schedule(
            config.EPS_START,
            config.EPS_FINISH,
            int(config.EPS_DECAY * config.NUM_UPDATES_DECAY),
        )

        lr = (
            optax.linear_schedule(
                init_value=config.LR,
                end_value=1e-20,
                transition_steps=(
                    config.NUM_UPDATES_DECAY * config.NUM_MINIBATCHES * config.NUM_EPOCHS
                ),
            )
            if config.LR_LINEAR_DECAY
            else config.LR
        )

        return cls(
            config=config,
            env=env,
            env_params=env_params,
            test_env=test_env,
            test_env_params=test_env_params,
            network=network,
            eps_scheduler=eps_scheduler,
            lr=lr,
        )

    @classmethod
    def make_envs[TrainEnvParams: EnvParams, TestEnvParams: EnvParams](
        cls, config: Config
    ) -> tuple[
        Environment[EnvState, TrainEnvParams],
        TrainEnvParams,
        Environment[EnvState, TestEnvParams],
        TestEnvParams,
    ]:
        basic_env = make_craftax_env_from_name(
            config.ENV_NAME, auto_reset=not config.USE_OPTIMISTIC_RESETS
        )
        log_env = LogWrapper(basic_env)
        if config.USE_OPTIMISTIC_RESETS:
            env = OptimisticResetVecEnvWrapper(
                log_env,
                num_envs=config.NUM_ENVS,
                reset_ratio=min(config.OPTIMISTIC_RESET_RATIO, config.NUM_ENVS),
            )
            test_env = OptimisticResetVecEnvWrapper(
                log_env,
                num_envs=config.TEST_NUM_ENVS,
                reset_ratio=min(config.OPTIMISTIC_RESET_RATIO, config.TEST_NUM_ENVS),
            )
        else:
            env = BatchEnvWrapper(log_env, num_envs=config.NUM_ENVS)
            test_env = BatchEnvWrapper(log_env, num_envs=config.TEST_NUM_ENVS)

        env_params = basic_env.default_params
        test_env_params = test_env.default_params

        return env, env_params, test_env, test_env_params

    @classmethod
    def make_network(
        cls, env: Environment[EnvState, TEnvParams], env_params: TEnvParams, config: Config
    ):
        return RNNQNetwork(
            action_dim=env.action_space(env_params).n,
            hidden_size=config.HIDDEN_SIZE,
            num_layers=config.NUM_LAYERS,
            num_rnn_layers=config.NUM_RNN_LAYERS,
            norm_type=config.NORM_TYPE,
            norm_input=config.NORM_INPUT,
            add_last_action=config.ADD_LAST_ACTION,
        )

    def train(
        self,
        rng: chex.PRNGKey,
        runner_state: RunnerState | None = None,
    ):
        if rng.shape == (1,):
            # shard-map does this, prevents us from doing jax.random.split with the value.
            rng = rng[0]

        runner_state = self.initial_state(rng) if runner_state is None else runner_state

        env_steps_per_update_step = self.config.NUM_ENVS * self.config.NUM_STEPS
        if get_mesh_axis_size("batch"):
            # Use psum to get the total value (could also just multiply by the value, but eh)
            env_steps_per_update_step = jax.lax.psum(env_steps_per_update_step, axis_name="batch")
        # todo: Is this right? Should we add one if we're resuming?
        current_update = runner_state.train_state.timesteps // env_steps_per_update_step
        # todo: should we shard_map here instead of around `train`?
        # Perhaps we'd get the progress bar and wandb logging to work then, no?
        runner_state, metrics = scan_with_progress(
            self.update_step,
            init=runner_state,
            xs=jnp.arange(current_update, self.config.NUM_UPDATES),
            length=self.config.NUM_UPDATES - current_update,
            # progress bar args:
            initial=current_update,
            total=self.config.NUM_UPDATES,
            disable=not (jax.process_index() == 0 and sys.stdout.isatty()),
            unit_scale=env_steps_per_update_step,
            unit="Environment steps",
            desc="Training...",
        )

        return {"runner_state": runner_state, "metrics": metrics}

    def iteration(self, runner_state: RunnerState, update_index: jax.Array):
        distributed_update_step = shard_map(
            self.update_step,
            mesh=get_abstract_mesh(),
            in_specs=(PartitionSpec("seed"), PartitionSpec("seed")),
            out_specs=(PartitionSpec("seed"), PartitionSpec("seed")),
            check_rep=False,
        )
        runner_state, train_metrics = distributed_update_step(runner_state, update_index)
        config = self.config

        if config.TEST_DURING_TRAINING:
            rng, _rng = jax.random.split(runner_state.rng)
            test_metrics = jax.lax.cond(
                runner_state.train_state.n_updates % int(config.NUM_UPDATES * config.TEST_INTERVAL)
                == 0,
                lambda _: self.get_test_metrics(runner_state.train_state, _rng),
                lambda _: test_metrics,
                operand=None,
            )
            # metrics.update({f"test_{k}": v for k, v in test_metrics.items()})

        # report on wandb if required
        if config.WANDB_MODE != "disabled":
            jax.experimental.io_callback(
                wandb.log,
                (),
                train_metrics,
                step=runner_state.train_state.timesteps,
                # sharding=SingleDeviceSharding(jax.devices()[0]),
            )
            if test_metrics is not None:
                jax.experimental.io_callback(
                    wandb.log,
                    (),
                    {f"test/{k}": v for k, v in test_metrics.items()},
                    step=runner_state.train_state.timesteps,
                    # sharding=SingleDeviceSharding(jax.devices()[0]),
                )

    def initial_state(self, rng: chex.PRNGKey):
        config = self.config
        env = self.env
        env_params = self.env_params
        # test_env = self.test_env
        network = self.network

        # INIT NETWORK AND OPTIMIZER

        # create_agent_fn = lambda rng: create_agent(
        rng, _rng = jax.random.split(rng)
        train_state = self.create_agent(
            rng,
            # env=env,
            # env_params=env_params,
            # network=network,
        )

        # TRAINING LOOP

        rng, _rng = jax.random.split(rng)
        test_metrics = self.get_test_metrics(
            train_state,
            _rng,
            # config=config,
            # network=network,
            # test_env=test_env,
            # env_params=env_params,
        )

        rng, _rng = jax.random.split(rng)
        expl_state = ExplorationState.init(
            _rng,
            env=env,
            env_params=env_params,
            network=network,
            num_envs=config.NUM_ENVS,
        )

        # step randomly to have the initial memory window
        rng, _rng = jax.random.split(rng)
        env_steps_per_loop_iteration = config["NUM_ENVS"] * config["NUM_STEPS"]

        (expl_state, rng), memory_transitions = scan_with_progress(
            lambda expl_state_and_rng, _update_index: self._random_step(
                expl_state_and_rng,
                _update_index,
                train_state=train_state,
                # env=env,
                # env_params=env_params,
                # network=network,
                # config=config,
            ),
            init=(expl_state, _rng),
            xs=jnp.arange(config.MEMORY_WINDOW + config.NUM_STEPS),
            length=config.MEMORY_WINDOW + config.NUM_STEPS,
            desc="Collecting initial random transitions",
            disable=not (jax.process_index() == 0 and sys.stdout.isatty()),
            unit_scale=env_steps_per_loop_iteration,
            unit="Environment steps",
        )

        # train
        rng, _rng = jax.random.split(rng)
        return RunnerState(
            train_state=train_state,
            memory_transitions=memory_transitions,
            expl_state=expl_state,
            test_metrics=test_metrics,
            rng=_rng,
        )

    # @jit
    def get_test_metrics(
        self,
        train_state: CustomTrainState,
        rng: chex.PRNGKey,
    ):
        config = self.config
        network = self.network
        test_env = self.test_env
        env_params = self.env_params
        if not config.get("TEST_DURING_TRAINING", False):
            return None

        rng, _rng = jax.random.split(rng)
        init_obs, env_state = test_env.reset(_rng, env_params)
        init_done = jnp.zeros((config["TEST_NUM_ENVS"]), dtype=bool)
        init_action = jnp.zeros((config["TEST_NUM_ENVS"]), dtype=int)
        init_hs = network.initialize_carry(config["TEST_NUM_ENVS"])  # (n_envs, hs_size)
        step_state = (
            ExplorationState(
                hs=init_hs, obs=init_obs, done=init_done, action=init_action, env_state=env_state
            ),
            _rng,
        )
        step_state, infos = jax.lax.scan(
            lambda expl_state_and_rng, _step_index: self._greedy_env_step(
                expl_state_and_rng,
                _step_index,
                train_state=train_state,
                # config=config,
                # network=network,
                # test_env=test_env,
                # env_params=env_params,
            ),
            init=step_state,
            xs=jnp.arange(config.TEST_NUM_STEPS),
            length=config.TEST_NUM_STEPS,
        )
        # return mean of done infos
        # todo: this `returned_episode` will always have a mean of 1 where it is non-zero
        done_infos = jax.tree.map(
            lambda x: jnp.mean(x, where=infos["returned_episode"]),
            infos,
        )
        return done_infos

    # todo: understand why this is a different function (does basically the same as step_env no?)
    def _greedy_env_step(
        self,
        step_state: tuple[ExplorationState, chex.PRNGKey],
        _unused_step_index: jax.Array,
        *,
        train_state: CustomTrainState,
    ):
        config = self.config
        network = self.network
        test_env = self.test_env
        env_params = self.env_params

        expl_state, rng = step_state
        # hs, last_obs, last_done, last_action, env_state, rng = step_state
        hs = expl_state.hs
        last_obs = expl_state.obs
        last_done = expl_state.done
        last_action = expl_state.action
        env_state = expl_state.env_state
        rng, rng_a, rng_s = jax.random.split(rng, 3)
        _obs = last_obs[np.newaxis]  # (1 (dummy time), num_envs, obs_size)
        _done = last_done[np.newaxis]  # (1 (dummy time), num_envs)
        _last_action = last_action[np.newaxis]  # (1 (dummy time), num_envs)
        new_hs, q_vals = network.apply(
            {
                "params": train_state.params,
                "batch_stats": train_state.batch_stats,
            },
            hs,
            _obs,
            _done,
            _last_action,
            train=False,
        )  # (num_envs, hidden_size), (1, num_envs, num_actions)
        assert isinstance(q_vals, jax.Array)
        q_vals = q_vals.squeeze(axis=0)  # (num_envs, num_actions) remove the time dim

        # Simplification:
        # new_action = jax.vmap(test_env.action_space(env_params).sample)(
        #     jax.random.split(rng_a, config.TEST_NUM_ENVS)
        # )

        eps = jnp.full(config.TEST_NUM_ENVS, config.EPS_TEST)
        new_action = jax.vmap(self.eps_greedy_exploration)(
            jax.random.split(rng_a, config["TEST_NUM_ENVS"]), q_vals, eps
        )
        # todo: there's a bug here with which rng seed is used.
        new_obs, new_env_state, reward, new_done, info = test_env.step(
            rng_s, env_state, new_action, env_params
        )
        step_state = (
            ExplorationState(
                hs=new_hs, obs=new_obs, done=new_done, action=new_action, env_state=new_env_state
            ),
            rng,
        )
        return step_state, info

    # @jit
    def _random_step(
        self,
        carry: tuple[ExplorationState, chex.PRNGKey],
        _unused_step_index: jax.Array,
        *,
        train_state: CustomTrainState,
    ):
        network = self.network
        config = self.config
        env = self.env
        env_params = self.env_params

        expl_state, rng = carry
        hs = expl_state.hs
        last_obs = expl_state.obs
        last_done = expl_state.done
        last_action = expl_state.action
        env_state = expl_state.env_state

        rng, rng_a, rng_s = jax.random.split(rng, 3)
        assert isinstance(rng, jax.Array)

        _obs = last_obs[np.newaxis]  # (1 (dummy time), num_envs, obs_size)
        _done = last_done[np.newaxis]  # (1 (dummy time), num_envs)
        _last_action = last_action[np.newaxis]  # (1 (dummy time), num_envs)
        new_hs, q_vals = network.apply(
            {
                "params": train_state.params,
                "batch_stats": train_state.batch_stats,
            },
            hs,
            _obs,
            _done,
            _last_action,
            train=False,
        )  # (num_envs, hidden_size), (1, num_envs, num_actions)
        assert isinstance(q_vals, jax.Array)
        q_vals = q_vals.squeeze(axis=0)  # (num_envs, num_actions) remove the time dim
        _rngs = jax.random.split(rng_a, config["NUM_ENVS"])

        # Simplification:
        # eps = jnp.full(config["NUM_ENVS"], 1.0)  # random actions
        # new_action = jax.vmap(eps_greedy_exploration)(_rngs, q_vals, eps)
        new_action = jax.vmap(env.action_space(env_params).sample)(_rngs)
        assert isinstance(new_action, jax.Array)

        new_obs, new_env_state, reward, new_done, info = env.step(
            rng_s, env_state, new_action, env_params
        )
        transition = Transition(
            last_hs=hs,
            obs=last_obs,
            action=new_action,
            reward=config.REW_SCALE * reward,
            done=new_done,
            last_done=last_done,
            last_action=last_action,
            q_vals=q_vals,
        )
        expl_state = ExplorationState(
            hs=new_hs,
            obs=new_obs,
            done=new_done,
            action=new_action,
            env_state=new_env_state,
        )
        return (expl_state, rng), transition

    # @jit
    def update_step(
        self,
        runner_state: RunnerState,
        _unused_update_index: jax.Array,
    ) -> tuple[RunnerState, Metrics]:
        """Performs one round of gathering data followed by multiple epochs of training with that
        data.

        This is the body of the "for loop" that is done in `train`.
        """
        jax.debug.print("Update step {}", _unused_update_index)
        config = self.config

        # train_state, memory_transitions, expl_state, test_metrics, rng = runner_state
        train_state = runner_state.train_state
        memory_transitions = runner_state.memory_transitions
        expl_state = runner_state.expl_state
        test_metrics = runner_state.test_metrics
        rng = runner_state.rng

        # SAMPLE PHASE
        # step the env
        rng, _rng = jax.random.split(rng)
        (expl_state, rng), (transitions, infos) = jax.lax.scan(
            lambda expl_state_and_rng, _unused_step_index: self._step_env(
                expl_state_and_rng,
                _unused_step_index,
                train_state=train_state,
            ),
            init=(expl_state, _rng),
            xs=jnp.arange(config.NUM_STEPS),
            length=config.NUM_STEPS,
        )

        train_state = train_state.replace(
            timesteps=train_state.timesteps + config.NUM_STEPS * config.NUM_ENVS
        )  # update timesteps count

        # insert the transitions into the memory
        memory_transitions = jax.tree.map(
            lambda x, y: jnp.concatenate([x[config.NUM_STEPS :], y], axis=0),
            memory_transitions,
            transitions,
        )

        # NETWORKS UPDATE
        rng, _rng = jax.random.split(rng)
        (train_state, rng), (loss, qvals) = jax.lax.scan(
            lambda train_state_and_rng, _epoch_index: self._learn_epoch(
                train_state_and_rng,
                _epoch_index,
                memory_transitions=memory_transitions,
            ),
            init=(train_state, rng),
            xs=jnp.arange(config.NUM_EPOCHS),
            length=config.NUM_EPOCHS,
        )
        assert isinstance(loss, jax.Array)
        assert isinstance(qvals, jax.Array)

        train_state = dataclasses.replace(
            train_state,
            n_updates=train_state.n_updates + 1,
        )
        train_metrics = {
            "env_step": train_state.timesteps,
            "update_steps": train_state.n_updates,
            "grad_steps": train_state.grad_steps,
            "td_loss": loss.mean(),
            "qvals": qvals.mean(),
        }

        done_infos = jax.tree.map(
            lambda x: jnp.mean(x, where=infos["returned_episode"]),
            infos,
        )
        train_metrics.update(done_infos)

        if config.TEST_DURING_TRAINING:
            rng, _rng = jax.random.split(rng)
            test_metrics = jax.lax.cond(
                train_state.n_updates % int(config.NUM_UPDATES * config.TEST_INTERVAL) == 0,
                lambda _: self.get_test_metrics(train_state, _rng),
                lambda _: test_metrics,
                operand=None,
            )
            # metrics.update({f"test_{k}": v for k, v in test_metrics.items()})

        # report on wandb if required
        if config.WANDB_MODE != "disabled":
            jax.experimental.io_callback(
                wandb.log,
                (),
                train_metrics,
                step=runner_state.train_state.timesteps,
                # sharding=SingleDeviceSharding(jax.devices()[0]),
            )
            if test_metrics is not None:
                jax.experimental.io_callback(
                    wandb.log,
                    (),
                    {f"test/{k}": v for k, v in test_metrics.items()},
                    step=runner_state.train_state.timesteps,
                    # sharding=SingleDeviceSharding(jax.devices()[0]),
                )

            # jax.experimental.io_callback(
            #     wandb.log, (), train_metrics, step=runner_state.train_state.timesteps
            # )

            # jax.experimental.io_callback(
            #     wandb.log,
            #     (),
            #     {"env_steps_per_second": env_steps_per_second},
            #     step=runner_state.train_state.timesteps,
            #     # todo: use the sharding argument to only run this callback on the first task somehow?
            #     # sharding=...,
            # )
            # def callback(metrics: dict[str, Any]):
            #     if not config.LOG_ACHIEVEMENTS:
            #         # remove achievement metrics if not logging them
            #         metrics = {k: v for k, v in metrics.items() if "achievement" not in k.lower()}
            #     # if config.WANDB_LOG_ALL_SEEDS:
            #     #     metrics.update({f"rng{int(original_rng)}/{k}": v for k, v in metrics.items()})
            #     wandb.log(dict(metrics), step=runner_state.train_state.timesteps)

            # jax.debug.callback(callback, train_metrics)
            # if test_metrics is not None:
            #     jax.debug.callback(callback, {f"test/{k}": v for k, v in test_metrics.items()})

        runner_state = RunnerState(
            train_state=train_state,
            memory_transitions=memory_transitions,
            expl_state=expl_state,
            test_metrics=test_metrics,
            rng=rng,
        )

        return runner_state, train_metrics

    # @jit
    def _learn_epoch(
        self,
        carry: tuple[CustomTrainState, chex.PRNGKey],
        _unused_epoch_index: jax.Array,
        *,
        memory_transitions: Transition,
    ):
        config = self.config
        train_state, rng = carry

        def preprocess_transition(x, rng):
            # x: (num_steps, num_envs, ...)
            # todo: use einops to simplify this.
            x = jax.random.permutation(rng, x, axis=1)  # shuffle the transitions
            x = x.reshape(
                x.shape[0], config.NUM_MINIBATCHES, -1, *x.shape[2:]
            )  # num_steps, minibatches, batch_size/num_minbatches,
            x = jnp.swapaxes(x, 0, 1)  # (minibatches, num_steps, batch_size/num_minbatches, ...)
            return x

        rng, _rng = jax.random.split(rng)
        minibatches = jax.tree_util.tree_map(
            lambda x: preprocess_transition(x, _rng),
            memory_transitions,
        )  # num_minibatches, num_steps+memory_window, batch_size/num_minbatches, ...

        rng, _rng = jax.random.split(rng)
        (train_state, rng), (loss, qvals) = jax.lax.scan(
            lambda train_state_and_rng, minibatch: self._learn_phase(
                train_state_and_rng,
                minibatch,
            ),
            (train_state, rng),
            minibatches,
        )

        return (train_state, rng), (loss, qvals)

    @jax.jit
    def _learn_phase(
        self,
        carry: tuple[CustomTrainState, chex.PRNGKey],
        minibatch: Transition,
    ):
        # minibatch shape: num_steps, batch_size, ...
        # with batch_size = num_envs/num_minibatches

        train_state, rng = carry
        hs = jax.tree.map(
            lambda x: x[0], minibatch.last_hs
        )  # hs of oldest step (batch_size, hidden_size)
        agent_in = (
            minibatch.obs,
            minibatch.last_done,
            minibatch.last_action,
        )

        (loss, (updates, qvals)), grads = jax.value_and_grad(
            lambda params: self._loss_fn(
                params,
                minibatch=minibatch,
                train_state=train_state,
                agent_in=agent_in,
                hs=hs,
                # network=network,
                # config=config,
            ),
            has_aux=True,
        )(train_state.params)
        batch_stats = updates["batch_stats"]

        if get_mesh_axis_size("batch"):  # Using data parallelism
            # todo: would be nice to always be able to do this, but unfortunately
            # if we're not in a shard-map context this mean errors out because there is no 'batch' axis.
            grads = jax.lax.pmean(grads, axis_name="batch")
            # todo: what to do about the batch statistics though? Is averaging them ok?
            batch_stats = jax.lax.pmean(batch_stats, axis_name="batch")

        train_state = train_state.apply_gradients(grads=grads)
        train_state = dataclasses.replace(
            train_state,
            grad_steps=train_state.grad_steps + 1,
            batch_stats=batch_stats,
        )
        return (train_state, rng), (loss, qvals)

    # @jit
    def _loss_fn(
        self,
        params: dict[str, jax.Array],
        *,
        minibatch: Transition,
        train_state: CustomTrainState,
        agent_in: tuple[jax.Array, jax.Array, jax.Array],
        hs: Any,
    ):
        network = self.network
        (_, q_vals), updates = partial(network.apply, train=True, mutable=["batch_stats"])(
            {"params": params, "batch_stats": train_state.batch_stats},
            hs,
            *agent_in,
        )  # (num_steps, batch_size, num_actions)

        # lambda returns are computed using NUM_STEPS as the horizon, and optimizing from t=0 to NUM_STEPS-1
        target_q_vals = jax.lax.stop_gradient(q_vals)
        last_q = target_q_vals[-1].max(axis=-1)
        target = self._compute_targets(
            last_q,  # q_vals at t=NUM_STEPS-1
            target_q_vals[:-1],
            minibatch.reward[:-1],
            minibatch.done[:-1],
        ).reshape(-1)  # (num_steps-1*batch_size,)

        chosen_action_qvals = jnp.take_along_axis(
            q_vals,
            jnp.expand_dims(minibatch.action, axis=-1),
            axis=-1,
        ).squeeze(axis=-1)  # (num_steps, num_agents, batch_size,)
        chosen_action_qvals = chosen_action_qvals[:-1].reshape(-1)  # (num_steps-1*batch_size,)

        loss = 0.5 * jnp.square(chosen_action_qvals - target).mean()

        return loss, (updates, chosen_action_qvals)

    # @jit
    def _compute_targets(
        self,
        last_q: jax.Array,
        q_vals: jax.Array,
        reward: jax.Array,
        done: jax.Array,
    ):
        config = self.config

        def _get_target(lambda_returns_and_next_q, rew_q_done):
            reward, q, done = rew_q_done
            lambda_returns, next_q = lambda_returns_and_next_q
            target_bootstrap = reward + config["GAMMA"] * (1 - done) * next_q
            delta = lambda_returns - next_q
            lambda_returns = target_bootstrap + config["GAMMA"] * config["LAMBDA"] * delta
            lambda_returns = (1 - done) * lambda_returns + done * reward
            next_q = jnp.max(q, axis=-1)
            return (lambda_returns, next_q), lambda_returns

        lambda_returns = reward[-1] + config["GAMMA"] * (1 - done[-1]) * last_q
        last_q = jnp.max(q_vals[-1], axis=-1)
        _, targets = jax.lax.scan(
            _get_target,
            (lambda_returns, last_q),
            jax.tree.map(lambda x: x[:-1], (reward, q_vals, done)),
            reverse=True,
        )
        targets = jnp.concatenate([targets, lambda_returns[np.newaxis]])
        return targets

    # @jit
    def _step_env(
        self,
        carry: tuple[ExplorationState, chex.PRNGKey],
        _unused_step_index: jax.Array,
        *,
        train_state: CustomTrainState,
    ):
        env = self.env
        env_params = self.env_params
        network = self.network
        config = self.config
        eps_scheduler = self.eps_scheduler
        expl_state, rng = carry
        hs = expl_state.hs
        last_obs = expl_state.obs
        last_done = expl_state.done
        last_action = expl_state.action
        env_state = expl_state.env_state
        # hs, last_obs, last_done, last_action, env_state, rng = carry
        rng, rng_a, rng_s = jax.random.split(rng, 3)

        _obs = last_obs[np.newaxis]  # (1 (dummy time), num_envs, obs_size)
        _done = last_done[np.newaxis]  # (1 (dummy time), num_envs)
        _last_action = last_action[np.newaxis]  # (1 (dummy time), num_envs)

        new_hs, q_vals = network.apply(
            {
                "params": train_state.params,
                "batch_stats": train_state.batch_stats,
            },
            hs,
            _obs,
            _done,
            _last_action,
            train=False,
        )  # (num_envs, hidden_size), (1, num_envs, num_actions)
        assert isinstance(q_vals, jax.Array)
        q_vals = q_vals.squeeze(axis=0)  # (num_envs, num_actions) remove the time dim

        _rngs = jax.random.split(rng_a, config.NUM_ENVS)
        eps = jnp.full(config.NUM_ENVS, eps_scheduler(train_state.n_updates))
        new_action = jax.vmap(self.eps_greedy_exploration)(_rngs, q_vals, eps)

        new_obs, new_env_state, reward, new_done, info = env.step(
            rng_s, env_state, new_action, env_params
        )

        transition = Transition(
            last_hs=hs,
            obs=last_obs,
            action=new_action,
            reward=config.REW_SCALE * reward,
            done=new_done,
            last_done=last_done,
            last_action=last_action,
            q_vals=q_vals,
        )
        expl_state = ExplorationState(
            hs=new_hs, obs=new_obs, done=new_done, action=new_action, env_state=new_env_state
        )
        assert isinstance(rng, jax.Array)
        return (expl_state, rng), (transition, info)

    @staticmethod
    def eps_greedy_exploration(rng: jax.Array, q_vals: jax.Array, eps: jax.Array):
        rng_a, rng_e = jax.random.split(
            rng
        )  # a key for sampling random actions and one for picking
        greedy_actions = jnp.argmax(q_vals, axis=-1)
        chosed_actions = jnp.where(
            jax.random.uniform(rng_e, greedy_actions.shape)
            < eps,  # pick the actions that should be random
            jax.random.randint(
                rng_a, shape=greedy_actions.shape, minval=0, maxval=q_vals.shape[-1]
            ),  # sample random actions,
            greedy_actions,
        )
        return chosed_actions

    # # @jit
    def create_agent(
        self,
        rng: chex.PRNGKey,
    ):
        env = self.env
        env_params = self.env_params
        network = self.network
        lr = self.lr
        max_grad_norm = self.config.MAX_GRAD_NORM

        init_x = (
            jnp.zeros(
                (1, 1, *env.observation_space(env_params).shape)
            ),  # (time_step, batch_size, obs_size)
            jnp.zeros((1, 1)),  # (time_step, batch size)
            jnp.zeros((1, 1)),  # (time_step, batch size)
        )  # (obs, dones, last_actions)
        init_hs = network.initialize_carry(1)  # (batch_size, hidden_dim)
        network_variables = network.init(rng, init_hs, *init_x, train=False)
        tx = optax.chain(
            optax.clip_by_global_norm(max_grad_norm),
            optax.radam(learning_rate=lr),
        )

        train_state = CustomTrainState.create(
            apply_fn=network.apply,
            params=network_variables["params"],
            batch_stats=network_variables["batch_stats"],
            tx=tx,
        )
        return train_state


def setup_logging(local_rank: int, num_processes: int, verbose: int):
    logging.basicConfig(
        level=logging.WARNING,
        # Add the [{local_rank}/{num_processes}] prefix to log messages
        format=(
            (f"[{local_rank + 1}/{num_processes}] " if num_processes > 1 else "") + "%(message)s"
        ),
        handlers=[rich.logging.RichHandler(show_time=False, rich_tracebacks=True, markup=True)],
        force=True,
    )
    if verbose == 0:
        # logger.setLevel(logging.ERROR)
        logger.setLevel(logging.WARNING)
    elif verbose == 1:
        logger.setLevel(logging.INFO)
    elif verbose >= 2:
        logger.setLevel(logging.DEBUG)
    # else:
    #     assert verbose >= 3

    logging.getLogger("jax").setLevel(
        logging.DEBUG if verbose == 3 else logging.INFO if verbose == 2 else logging.WARNING
    )


def get_mesh_axis_size(axis_name: str, mesh: Mesh | AbstractMesh | None = None) -> int | None:
    mesh = mesh if mesh is not None else get_abstract_mesh()
    if axis_name not in mesh.axis_names:
        return None
    return mesh.axis_sizes[mesh.axis_names.index(axis_name)]


def wandb_init(
    dist_env: SlurmDistributedEnv | None,
    config: Config,
    hydra_config: HydraConf,
    mesh: Mesh | AbstractMesh | None = None,
):
    effective_num_envs = config.NUM_ENVS
    if data_parallel_devices := get_mesh_axis_size("batch", mesh=mesh):
        effective_num_envs *= data_parallel_devices

    # steps per environment in each update
    effective_batch_size = effective_num_envs * config.NUM_STEPS
    num_seeds = get_mesh_axis_size("seed", mesh=mesh) or 1

    print(f"Effective number of environments: {effective_num_envs}")
    print(f"Environment steps per 'epoch': {effective_batch_size}")
    print(f"Number of seeds being used in parallel: {num_seeds}")

    save_dir = Path(config.SAVE_PATH or "logs/default")

    if save_dir.exists():
        # TODO: Properly resume the wandb run that was initiated in the existing save_dir.
        name = save_dir.stem
        id = save_dir.stem
        group = save_dir.stem
    elif dist_env:
        name = f"{dist_env.job_id}_{dist_env.global_rank}"
        if hydra_config.job.config_name:
            name = f"{hydra_config.job.config_name}_{name}"
        id = f"{dist_env.job_id}_{dist_env.global_rank}"
        group = str(dist_env.job_id)
    else:
        name = hydra_config.job.override_dirname
        id = None  # let wandb figure out the ID to use.
        group = None

    tags = [
        config["ENV_NAME"].upper(),
        f"jax_{jax.__version__}",
    ]
    if hydra_config.job.config_name:
        tags.append(hydra_config.job.config_name)
    # jax.experimental.io_callback(wandb.log, )
    # todo: return a list of wandb.Run objects? is that possible?
    # wandb_runs = []
    # for seed in range(config["NUM_SEEDS"]):
    #     wandb_runs.append(wandb.init(...))
    # return wandb_runs

    return wandb.init(
        entity=config.ENTITY if config.ENTITY else None,
        project=config.PROJECT if config.PROJECT else None,
        # dir=save_dir,  # todo: not sure this is actually good to use.
        mode=config.get("WANDB_MODE", "online" if "http_proxy" in os.environ else "offline"),
        resume="allow",
        tags=tags,
        name=name,
        id=id,
        group=group,
        # mode=config["WANDB_MODE"],
        # todo: use a flattened config with '.' as separator.
        config=dict(
            **{k: v for k, v in config.items() if k not in ["ENTITY", "PROJECT", "WANDB_MODE"]},
            dist_env=dataclasses.asdict(dist_env) if dist_env else None,
            effective_num_envs=effective_num_envs,
            effective_batch_size=effective_batch_size,
        ),
        settings=wandb.Settings(code_dir="."),
        save_code=True,
    )


@hydra.main(version_base=None, config_path="./configs", config_name="baseline")
def main(dict_config: omegaconf.DictConfig):
    _config_dict = OmegaConf.to_container(dict_config, resolve=True)
    assert isinstance(_config_dict, dict)

    config = hydra.utils.instantiate(_config_dict)
    assert isinstance(config, Config)

    # save_path = Path(config["SAVE_PATH"])
    log_level = config.get("LOG_LEVEL", 1)
    if SLURM_ENV:
        setup_logging(SLURM_ENV.global_rank, SLURM_ENV.num_tasks, log_level)
        task_gpus = list(range(SLURM_ENV.gpus_per_task))
        jax.distributed.initialize(local_device_ids=task_gpus)
    else:
        setup_logging(0, 1, log_level)
        task_gpus = None

    # If we didn't use srun and used more than one task per node
    # (e.g. one task per GPU, we would use this):
    # task_gpus = list(
    #     range(
    #         dist_env.local_rank * dist_env.gpus_per_task,
    #         (dist_env.local_rank + 1) * dist_env.gpus_per_task,
    #     )
    # )
    # With `srun`, it seems like all tasks see the GPU as having id=0, but the distributed init
    # doesn't quite work in Jax.

    print("Starting.")

    if jax.process_index() == 0:
        if SLURM_ENV:
            print("Distributed env:")
            rich.print(rich.syntax.Syntax(yaml.dump(dataclasses.asdict(SLURM_ENV)), lexer="yaml"))
        print("Config:")
        rich.print(rich.syntax.Syntax(yaml.dump(_config_dict), lexer="yaml"))

    logger.info(f"{jax.devices()=}, {jax.local_devices()=}")

    rng = jax.random.key(config["SEED"])

    from jax.sharding import PartitionSpec as P, AxisType, set_mesh, get_abstract_mesh  # noqa
    from jax.experimental.shard import reshard, auto_axes  # noqa

    # todo: make this other argument configurable:
    # TODO: Test 512 envs x 2 gpus VS 1024 envs x 1gpu: make sure that it gives the same results.
    data_parallel_devices = 1  # if doing data parallelism, controls # of gpus per seed.
    if config.NUM_SEEDS == 1 and (n_devices := jax.device_count()) > 1:
        logging.warning(
            f"NUM_SEEDS is set to 1, and there are {n_devices} devices available. "
            f"Turning on data parallelism. Consider setting NUM_SEEDS>1 to make the "
            f"most out of each GPU, or set `data_parallel_devices` to some value to "
            f"silence this warning."
        )
        data_parallel_devices = n_devices

    # Could potentially enable doing a 2seeds X 2 gpus per seed (rectangular setup).
    mesh = jax.make_mesh(
        (jax.device_count() // data_parallel_devices, data_parallel_devices), ("seed", "batch")
    )
    # set it globally,
    set_mesh(mesh)

    wandb_init(SLURM_ENV, config, hydra_config=HydraConfig.get(), mesh=mesh)

    # TODO: Look into `flax.jax_utils.replicate` and how it is used in the Stoix repo
    # https://github.com/EdanToledo/Stoix/blob/main/stoix/systems/q_learning/ff_qr_dqn.py

    logger.info("starting to create and JIT the train_fn.")
    t0 = time.time()

    # TODO: Add profiling hooks following https://docs.jax.dev/en/latest/profiling.html
    train_fn = make_train(config)

    # if config.NUM_SEEDS > 1:
    # todo: only vmap the train function if we're running multiple seeds to make it
    # possible to use a progress bar.
    train_fn = jax.vmap(train_fn, axis_name="seed")

    train_fn = shard_map(
        train_fn,
        mesh=mesh,
        in_specs=PartitionSpec("seed"),
        out_specs=PartitionSpec("seed"),
        check_rep=False,
    )

    # Create a different RNG for each run
    rngs = jax.random.split(rng, config.NUM_SEEDS)
    jax.debug.visualize_array_sharding(
        jax.device_put(rngs, jax.NamedSharding(mesh, PartitionSpec("seed")))
    )

    train_fn = jax.jit(train_fn).lower(rngs).compile()
    logger.info(f"Took {time.time() - t0} to JIT the train_fn.")

    _start = time.time()

    outs: Results = train_fn(rngs)
    outs = jax.block_until_ready(outs)

    time_taken = time.time() - _start
    logger.info(f"Took {time_taken} seconds to complete.")
    n_steps_done = outs["runner_state"].train_state.timesteps
    logger.info(
        f"{n_steps_done} env steps were done ({n_steps_done / time_taken} steps/s overall, including time to JIT.)"
    )

    # logger.info(jax.tree.map(jnp.shape, outs["metrics"]))
    # logger.info(outs["metrics"])

    print(
        *[
            f"{k}: {v}"
            for k, v in outs["train_metrics"].items()
            if not k.startswith("Achievements")
        ],
        sep="\n",
    )

    # mean_metrics = jax.lax.pmean(outs["metrics"], ("x", "y"))
    # print(jax.tree.map(jnp.shape, mean_metrics))

    jax.distributed.shutdown()


def save_params(params: dict, filename: str | os.PathLike) -> None:
    flattened_dict = flatten_dict(params, sep=",")
    save_file(flattened_dict, filename)  # type: ignore


def load_params(filename: str | os.PathLike) -> dict:
    flattened_dict = load_file(filename)
    return unflatten_dict(flattened_dict, sep=",")


def log_wandb(thing: Any, *, step: int | jax.Array):
    jax.experimental.io_callback(wandb.log, (), thing, step=step)


# @hydra.main(version_base=None, config_path="./configs", config_name="baseline")
# def main(config):
#     config = hydra.utils.instantiate(config)
#     assert isinstance(config, Config)
#     # config = OmegaConf.to_container(config)
#     print("Config:")
#     rich.pretty.pprint(config)
#     if config["HYP_TUNE"]:
#         tune(config)
#     else:
#         single_run(config)


if __name__ == "__main__":
    main()
