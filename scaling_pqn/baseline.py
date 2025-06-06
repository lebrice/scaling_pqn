import contextlib
import dataclasses
import functools
import inspect
import logging
import sys
import typing
from collections.abc import Callable
from pathlib import Path
from typing import Any, Generic, Self, TypedDict, TypeVar
from jax._src.core import get_axis_env

import chex
import einops
import flax
import flax.jax_utils
import flax.linen
import flax.struct
import gymnax
import gymnax.environments.spaces
import jax
import jax.numpy as jnp
import numpy as np
import optax
from gymnax.environments.environment import (  # noqa
    Environment,
    EnvParams,
    EnvState,
    TEnvParams,
    TEnvState,
)
from gymnax.visualize.visualizer import Visualizer
from matplotlib import pyplot as plt
from pydantic import PositiveFloat, PositiveInt
from xtils.jitpp import Static

from scaling_pqn.atari_wrappers import JaxLogEnvPoolWrapper
from scaling_pqn.craftax_wrappers import (
    BatchEnvWrapper,
    LogEnvState,
    LogWrapper,
    OptimisticResetVecEnvWrapper,
)
from scaling_pqn.utils import rearrange
from scaling_pqn.networks.cnn import CnnQNetwork
from scaling_pqn.networks.network import QNetworkOutput
from scaling_pqn.networks.rnn import RnnNetworkOutput, RNNQNetwork, TrainStateWithBatchStats
from scaling_pqn.utils import get_mesh_axis_size, register_dataclass, scan_with_progress

logger = logging.getLogger(__name__)


# Trying to use this to cut down the time to jit the training function (current ~5 minutes)
# jax.config.update("jax_compilation_cache_dir", "/tmp/jax_cache")
# jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
# jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
# jax.config.update(
#     "jax_persistent_cache_enable_xla_caches", "xla_gpu_per_fusion_autotune_cache_dir"
# )


@register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class Transition:
    obs: jax.Array
    action: jax.Array
    reward: jax.Array
    done: jax.Array
    last_done: jax.Array
    last_action: jax.Array
    # todo: could be put into a sub-dataclass for the network outputs or similar.
    # last_hs: list[tuple[jax.Array, jax.Array]]
    q_vals: jax.Array
    network_output: QNetworkOutput


NetworkOutputT = TypeVar("NetworkOutputT")


@register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class StepData(Generic[NetworkOutputT]):
    # todo: could be put into a sub-dataclass for the network outputs or similar.
    obs: jax.Array
    env_state: EnvState
    last_action: jax.Array
    # reward: jax.Array
    done: jax.Array
    network_output: NetworkOutputT


@register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class FullTransition(Generic[NetworkOutputT]):
    before: StepData[NetworkOutputT]
    after: StepData[NetworkOutputT]
    reward: jax.Array
    info: dict[str, jax.Array]


class CustomTrainState(TrainStateWithBatchStats):
    batch_stats: Any
    timesteps: int = 0
    n_updates: int = 0
    grad_steps: int = 0
    # apply_fn: Callable = flax.struct.field(pytree_node=False, default=None)
    # tx: optax.GradientTransformation = flax.struct.field(pytree_node=False, default=None)


@register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class ExplorationState:
    obs: jax.Array
    done: jax.Array
    action: jax.Array
    env_state: LogEnvState
    network_output: RnnNetworkOutput
    # hs: list[tuple[jax.Array, jax.Array]]
    # rng: chex.PRNGKey

    @classmethod
    def init(
        cls,
        env_key: chex.PRNGKey,
        env: Static[BatchEnvWrapper | JaxLogEnvPoolWrapper],
        env_params: Static[EnvParams],
        network: Static[RNNQNetwork | CnnQNetwork],
        # num_envs: Static[int],
    ):
        assert env.num_envs
        # rng, env_key = jax.random.split(rng)
        _initial_obs, _initial_env_state = env.reset(env_key, env_params)
        # network_init_key = jax.random.split(env_key, num_envs)
        net_key = env_key  # NOTE: might want to separate these two if at some point the network carry becomes random
        return ExplorationState(
            network_output=network.initialize_carry_2(net_key, env=env, env_params=env_params),
            obs=_initial_obs,
            env_state=_initial_env_state,
            done=jnp.zeros((env.num_envs,), dtype=bool),
            action=jnp.zeros((env.num_envs,), dtype=int),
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


@register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class RunnerState:
    train_state: CustomTrainState
    memory_transitions: Transition
    expl_state: ExplorationState
    # test_metrics: dict | None  # why is this in here?
    rng: chex.PRNGKey  # todo: remove to make more explicit?


class Results(TypedDict):
    runner_state: RunnerState
    train_metrics: Metrics | dict[str, jax.Array]
    test_metrics: Metrics | dict[str, jax.Array]


@register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class AlgoConfig:
    network: Static[flax.linen.Module]

    total_timesteps: Static[int | float]
    # TODO: Actually get only the base train and test envs (and params) and let the algo create the wrappers.
    # TODO: Also leave the config entries for the wrappers in the algo.
    num_envs: Static[PositiveInt]
    num_steps: Static[PositiveInt]
    test_num_envs: Static[int]
    test_num_steps: int

    num_minibatches: Static[int]
    num_epochs: Static[int]

    total_timesteps_decay: Static[PositiveInt | PositiveFloat]
    """Total number of timesteps used for decay functions."""

    eps_start: float
    eps_finish: float
    eps_decay: Static[float]
    eps_test: float
    lr: float
    # norm_type: Static[Literal["layer_norm", "batch_norm"] | None]
    # norm_input: bool

    test_interval: float
    max_grad_norm: float
    lamda: float
    gamma: float

    # Fields specificic to this file (compared to pqn_gymnax)
    use_optimistic_resets: Static[bool]
    memory_window: Static[int]

    optimistic_reset_ratio: int

    rew_scale: float = 1.0
    # network options:
    hidden_size: int = 128
    num_layers: int = 2
    num_rnn_layers: int = 1
    norm_input: bool = False
    add_last_action: bool = False

    lr_linear_decay: Static[bool] = False
    log_achievements: Static[bool] = False
    test_during_training: Static[bool] = False

    def __post_init__(self):
        assert (self.num_steps * self.num_envs) % self.num_minibatches == 0, (
            "num_minibatches must divide num_steps*num_envs"
        )

    @property
    def NUM_UPDATES(self) -> int:
        # NOTE: slightly different from the original that does a // b // c
        return int(self.total_timesteps // (self.num_envs * self.num_steps))

    @property
    def NUM_UPDATES_DECAY(self) -> int:
        return int(self.total_timesteps_decay // (self.num_envs * self.num_steps))

    # def adjust_for_data_parallelism(self, data_parallel_devices: int) -> Self:
    #     # IDEA: This method could be used to divide the num_envs, num_updates, or similar, to account for
    #     # the fact that the update_step and initial_state are sharded across `data_parallel_devices`.

    def get_global_config_for_logging(self, data_parallel_devices: int) -> Self:
        """Get the "global" config (with global num_envs, batch_size, etc) for wandb.init purposes.

        This assumes that the config at `self.config` is the device-specific config.
        """
        # TODO: Do we want to change the learning rate or something?
        return dataclasses.replace(
            self,
            num_envs=self.num_envs * data_parallel_devices,
            test_num_envs=self.test_num_envs * data_parallel_devices,
        )


@register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class Baseline:
    env: Static[Environment[EnvState, EnvParams]]
    """The base environment (without any wrappers)."""
    env_params: EnvParams
    base_test_env: Static[Environment[EnvState, EnvParams]]
    base_test_env_params: EnvParams

    # Wrapped environments:
    train_env: Static[BatchEnvWrapper]
    train_env_params: EnvParams
    test_env: Static[BatchEnvWrapper]
    test_env_params: EnvParams

    config: AlgoConfig

    network: Static[RNNQNetwork | CnnQNetwork]
    eps_scheduler: Static[optax.Schedule]
    lr: Static[optax.ScalarOrSchedule]

    # TODO: rework this a bit.
    @classmethod
    def from_config(
        cls,
        env: Environment[EnvState, TEnvParams],
        env_params: TEnvParams,
        test_env: Environment[EnvState, TEnvParams],
        test_env_params: TEnvParams,
        config: AlgoConfig | None = None,
        **kwargs,
    ):
        if config is None:
            # get the type of config class to use from the class annotations.
            config_class = typing.get_type_hints(cls)["config"]
            config = config_class(**kwargs)
        elif kwargs:
            logger.debug(f"Overriding these items in the config: {kwargs}")
            config = dataclasses.replace(config, **kwargs)
        assert isinstance(config, AlgoConfig)

        # num_updates_decay = int(total_timesteps_decay) // (config.num_envs * config.num_steps)
        train_env, train_env_params = cls.wrap_env(
            env=env, env_params=env_params, train=True, config=config
        )
        # train_env_params = env_params  # those don't change.

        wrapped_test_env, wrapped_test_env_params = cls.wrap_env(
            env=env, env_params=env_params, train=False, config=config
        )
        # test_env_params = env_params  # those don't change.

        # NOTE: To add or change the wrappers, override this method:
        # train_env, train_env_params, wrapped_test_env, wrapped_test_env_params = cls.wrap_envs(
        #     env=env,
        #     env_params=env_params,
        #     test_env=test_env,
        #     test_env_params=test_env_params,
        #     config=config,
        # )
        network = cls.make_network(env=env, env_params=env_params, config=config)

        eps_scheduler = optax.linear_schedule(
            init_value=config.eps_start,
            end_value=config.eps_finish,
            transition_steps=int(config.NUM_UPDATES_DECAY * config.eps_decay),
        )

        lr = (
            optax.linear_schedule(
                init_value=config.lr,
                end_value=1e-20,
                transition_steps=(
                    config.NUM_UPDATES_DECAY * config.num_minibatches * config.num_epochs
                ),
            )
            if config.lr_linear_decay
            else config.lr
        )

        return cls(
            config=config,
            env=env,
            env_params=env_params,
            base_test_env=test_env,
            base_test_env_params=test_env_params,
            train_env=train_env,
            train_env_params=train_env_params,
            test_env=wrapped_test_env,
            test_env_params=test_env_params,
            network=network,
            eps_scheduler=eps_scheduler,
            lr=lr,
        )

    # todo: remove (unused).
    def adapt_for_data_parallelism(self, data_parallel_devices: int) -> Self:
        """Adapt the algo for data-parallellism.

        Assuming that the current config is the "global" config (with data parallelism turned on),
        this returns the same algo, but with some config entries changed (num_envs, test_num_envs,
        etc).
        """
        new_config = dataclasses.replace(
            self.config,
            num_envs=self.config.num_envs // data_parallel_devices,
            test_num_envs=self.config.test_num_envs // data_parallel_devices,
        )
        train_env, train_env_params, test_env, test_env_params = self.wrap_envs(
            env=self.env,
            env_params=self.env_params,
            test_env=self.base_test_env,
            test_env_params=self.base_test_env_params,
            config=new_config,
        )
        return dataclasses.replace(
            self,
            train_env=train_env,
            train_env_params=train_env_params,
            test_env=test_env,
            test_env_params=test_env_params,
            config=new_config,
        )

    @classmethod
    def wrap_envs(
        cls,
        *,
        env: Environment[EnvState, TEnvParams],
        env_params: TEnvParams,
        test_env: Environment[EnvState, TEnvParams] | None = None,
        test_env_params: TEnvParams | None = None,
        config: AlgoConfig,
    ):
        if test_env is None:
            test_env = env
        if test_env_params is None:
            test_env_params = env_params

        if isinstance(env, JaxLogEnvPoolWrapper):
            assert isinstance(test_env, JaxLogEnvPoolWrapper)
            train_env = env
            train_env_params = env_params
            test_env = test_env
            test_env_params = test_env_params
            return train_env, train_env_params, test_env, test_env_params

        train_env = LogWrapper(env)
        train_env_params = env_params
        test_env = LogWrapper(test_env)
        test_env_params = test_env_params

        if config.use_optimistic_resets:
            train_env = OptimisticResetVecEnvWrapper(
                train_env,
                num_envs=config.num_envs,
                reset_ratio=min(config.optimistic_reset_ratio, config.num_envs),
            )
            # TODO: How could we POSSIBLY want this optimistic reset during evaluation? Doesn't it make no sense?
            test_env = OptimisticResetVecEnvWrapper(
                test_env,
                num_envs=config.test_num_envs,
                reset_ratio=min(config.optimistic_reset_ratio, config.test_num_envs),
            )
            # FIXME: We definitely should be using full-length episodes for evaluation:
            # test_env = BatchEnvWrapper(test_env, num_envs=config.test_num_envs)
        else:
            # NOTE: If we didn't change the `auto_reset` argument to `make_craftax_env_from_name`, we would have to use this:
            # env = AutoResetEnvWrapper(env)
            train_env = BatchEnvWrapper(train_env, num_envs=config.num_envs)
            test_env = BatchEnvWrapper(test_env, num_envs=config.test_num_envs)
        return train_env, train_env_params, test_env, test_env_params

    @classmethod
    def wrap_env(
        cls,
        env: Environment[TEnvState, TEnvParams],
        env_params: TEnvParams,
        train: bool,
        config: AlgoConfig,
    ) -> tuple[BatchEnvWrapper[LogEnvState[TEnvState], TEnvParams], TEnvParams]:
        if isinstance(env, JaxLogEnvPoolWrapper):
            return env, env_params

        logenv = LogWrapper(env)
        num_envs = config.num_envs if train else config.test_num_envs
        if config.use_optimistic_resets:
            vecenv = OptimisticResetVecEnvWrapper(
                logenv,
                num_envs=num_envs,
                reset_ratio=min(config.optimistic_reset_ratio, num_envs),
            )
        else:
            vecenv = BatchEnvWrapper(logenv, num_envs=num_envs)
        return vecenv, env_params

    @classmethod
    def make_network(
        cls, env: Environment[EnvState, TEnvParams], env_params: TEnvParams, config: AlgoConfig
    ):
        action_space = env.action_space(env_params)
        assert isinstance(action_space, gymnax.environments.spaces.Discrete)
        action_dim = action_space.n
        # NOTE: For now, we assume that the network initialization gives us a "stateless" class (doesn't
        # create any weights or do rng-dependent things).
        # todo: Move this network initialization into the `initial_state` perhaps, so that we can
        # also support flax.nnx modules at some point.
        assert isinstance(config.network, functools.partial)
        assert inspect.isclass(config.network.func) and issubclass(
            config.network.func, flax.linen.Module
        )
        network = config.network(action_dim=action_dim)
        # return RNNQNetwork(
        #     action_dim=env.action_space(env_params).n,
        #     hidden_size=config.hidden_size,
        #     num_layers=config.num_layers,
        #     num_rnn_layers=config.num_rnn_layers,
        #     norm_type=config.norm_type,
        #     norm_input=config.norm_input,
        #     add_last_action=config.add_last_action,
        # )
        return network

    def train(
        self,
        rng: chex.PRNGKey,
        runner_state: RunnerState | None = None,
    ):
        if rng.shape == (1,):
            # shard-map does this, prevents us from doing jax.random.split with the value.
            rng = rng[0]

        runner_state = (
            self.initial_state(rng, env_rng=rng) if runner_state is None else runner_state
        )

        env_steps_per_update_step = self.config.num_envs * self.config.num_steps
        # if get_mesh_axis_size("batch"):
        # Use psum to get the total value (could also just multiply by the value, but eh)
        env_steps_per_update_step = jax.lax.psum(env_steps_per_update_step, axis_name="batch")
        # todo: Is this right? Should we add one if we're resuming?
        current_update = runner_state.train_state.timesteps // env_steps_per_update_step
        # todo: should we shard_map here instead of around `train`?
        # Perhaps we'd get the progress bar and wandb logging to work then, no?
        total_updates = int(self.config.total_timesteps // env_steps_per_update_step)
        runner_state, train_metrics = scan_with_progress(
            self.update_step,
            init=runner_state,
            xs=jnp.arange(current_update, total_updates),
            length=total_updates - current_update,
            # progress bar args:
            initial=current_update,
            total=total_updates,
            disable=not (jax.process_index() == 0 and sys.stdout.isatty()),
            unit_scale=env_steps_per_update_step,
            unit="Environment steps",
            desc="Training...",
        )
        test_seed = 42  # todo: put in config
        test_metrics = self.get_test_metrics(
            runner_state.train_state, rng=jax.random.key(test_seed)
        )
        return Results(
            runner_state=runner_state, train_metrics=train_metrics, test_metrics=test_metrics
        )

    def initial_state(self, rng: chex.PRNGKey, env_rng: chex.PRNGKey | None = None):
        if env_rng is None:
            env_rng = jax.random.fold_in(rng, 1)
        # jax.debug.print("Computing initial state with rng={} and env_seed={}", rng, env_seed)

        config = self.config
        train_env = self.train_env
        env_params = self.train_env_params
        # test_env = self.test_env
        network = self.network

        # INIT NETWORK AND OPTIMIZER

        new_rng, agent_rng = jax.random.split(rng)
        train_state = self.create_agent(agent_rng)

        # TRAINING LOOP
        # NOTE: the original implementation would get initial test metrics here in initial_state.
        # test_metrics = self.get_test_metrics(
        #     train_state,
        #     test_metrics_key,
        #     # config=config,
        #     # network=network,
        #     # test_env=test_env,
        #     # env_params=env_params,
        # )
        initial_env_reset_key, initial_buffer_key = jax.random.split(env_rng)

        # rng, _rng = jax.random.split(rng)
        expl_state = ExplorationState.init(
            env_key=initial_env_reset_key,
            env=train_env,
            env_params=env_params,
            network=network,
        )

        # step randomly to have the initial memory window

        # Attempt to get the carry input and output to be replicated the same way, doesn't work!
        # (expl_state, _rng), (_first_memory_transition, _first_infos) = self._step_env(
        #     (expl_state, initial_buffer_key),
        #     jnp.asarray(0),
        #     train_state=train_state,
        #     epsilon=1.0,  # random actions
        #     env=self.train_env,
        #     env_params=self.train_env_params,
        #     reward_scale=self.config.rew_scale,
        # )

        (expl_state, env_rng_after_exploration), (memory_transitions, _infos) = jax.lax.scan(
            lambda expl_state_and_rng, _update_index: self._step_env(
                expl_state_and_rng,
                _update_index,
                train_state=train_state,
                epsilon=1.0,  # random actions
                env=self.train_env,
                env_params=self.train_env_params,
                reward_scale=self.config.rew_scale,
            ),
            init=(expl_state, initial_buffer_key),
            xs=jnp.arange(config.memory_window),
            length=(config.memory_window),
            # desc="Collecting initial random transitions",
            # disable=not (jax.process_index() == 0 and sys.stdout.isatty()),
            # unit_scale=env_steps_per_loop_iteration,
            # unit="Environment steps",
        )
        # memory_transitions = jax.tree.map(
        #     lambda first, next: jnp.concatenate([jnp.expand_dims(first, 0), next], axis=1),
        #     _first_memory_transition,
        #     memory_transitions,
        # )
        # _infos = jax.tree_map(
        #     lambda first, next: jnp.concatenate([first, next], axis=0),
        #     _first_infos,
        #     _infos,
        # )
        # TODO: Trying to set the rng of the RunnerState that is returned to be different for each
        # data-parallel worker
        # new_rng = env_rng_after_exploration
        # TODO: If we want to be really precise with the number of environment steps used,
        # The number of environment steps taken at this point isn't zero!
        # train_state = dataclasses.replace(
        #     train_state, timesteps=config.num_steps + config.memory_window
        # )

        return RunnerState(
            train_state=train_state,
            memory_transitions=memory_transitions,
            expl_state=expl_state,
            # test_metrics=test_metrics,
            rng=new_rng,
        )

    # @jit
    def get_test_metrics(
        self,
        train_state: CustomTrainState,
        rng: chex.PRNGKey,
    ) -> dict[str, jax.Array]:
        # IDEA: Could maybe reuse the `collect_transitions` function, dropping some output arguments that aren't used?
        # - Would the jax.jit compiler be smart enough not to compute intermediate values things that aren't used?
        # jax.debug.print("get_test_metrics with rng {}", rng)
        config = self.config
        network = self.network
        test_env = self.test_env
        env_params = self.train_env_params

        rng, env_key = jax.random.split(rng)

        # TODO: Replace with common `collect_transitions` function.
        # transitions, states, infos = self.collect_transitions(
        #     train_state,
        #     rng,
        #     # env=self.base_test_env,
        #     # env_params=self.base_test_env_params,
        #     # num_envs=config.test_num_envs,
        #     # num_steps=config.test_num_steps,
        # )

        # init_obs, env_state = test_env.reset(_rng, env_params)
        # init_done = jnp.zeros((config.test_num_envs), dtype=bool)
        # init_action = jnp.zeros((config.test_num_envs), dtype=int)
        # init_hs = network.initialize_carry(config.test_num_envs)  # (n_envs, hs_size)

        expl_state = ExplorationState.init(
            env_key=env_key,
            env=test_env,
            env_params=env_params,
            network=network,
        )
        rng = env_key
        # todo: some error in sharding input/output here causes us to have to use check_rep=False
        # in shard_map of initial_step.
        (_expl_state, _rng), (_transitions, infos) = jax.lax.scan(
            lambda expl_state_and_rng, _step_index: self._step_env(
                expl_state_and_rng,
                _step_index,
                train_state=train_state,
                env=self.test_env,
                env_params=self.test_env_params,
                epsilon=config.eps_test,
                reward_scale=self.config.rew_scale,
            ),
            init=(expl_state, rng),
            xs=jnp.arange(config.test_num_steps),
            length=config.test_num_steps,
        )
        # return mean of done infos
        # todo: this `returned_episode` will always have a mean of 1 where it is non-zero
        done_infos = jax.tree.map(
            lambda x: jnp.mean(x, where=infos["returned_episode"]),
            infos,
        )
        # if get_mesh_axis_size("batch"):
        from jax._src.core import get_axis_env

        if get_axis_env().axis_exists("batch"):
            done_infos = jax.lax.pmean(done_infos, axis_name="batch")
        return done_infos

    # todo: understand why this is a different function (does basically the same as step_env but with epsilon=0, no?)
    def _greedy_env_step(
        self,
        step_state: tuple[ExplorationState, chex.PRNGKey],
        _unused_step_index: jax.Array,
        *,
        train_state: CustomTrainState,
        env: BatchEnvWrapper[EnvState, TEnvParams],
        env_params: TEnvParams,
        num_envs: int,
        epsilon: float,
    ):
        expl_state, rng = step_state
        env_state = expl_state.env_state
        rng, rng_a, rng_s = jax.random.split(rng, 3)
        random_action = env.action_space(env_params).sample(rng_a)
        network_action, network_outputs = self.get_action(
            obs=expl_state.obs,
            done=expl_state.done,
            last_action=expl_state.action,
            last_network_output=expl_state.network_output,
            train_state=train_state,
        )
        new_action = jnp.where(
            jax.random.uniform(rng_a, (num_envs,)) < epsilon,
            random_action,
            network_action,
        )
        assert isinstance(new_action, jax.Array)
        # todo: there's a bug here with which rng seed is used.
        new_obs, new_env_state, reward, new_done, info = env.step(
            rng_s, env_state, new_action, env_params
        )
        step_state = (
            ExplorationState(
                network_output=network_outputs,
                obs=new_obs,
                done=new_done,
                action=new_action,
                env_state=new_env_state,
            ),
            rng,
        )
        return step_state, info

    def get_action(
        self,
        obs: jax.Array,
        done: jax.Array,
        last_network_output: RnnNetworkOutput,
        train_state: CustomTrainState,
        train: bool = False,
    ):
        action, network_output = self.network.get_action(
            obs,
            done,
            last_network_output=last_network_output,
            train_state=train_state,
            train=train,
        )
        return action, network_output

    # @jit
    def _random_step(
        self,
        carry: tuple[ExplorationState, chex.PRNGKey],
        _unused_step_index: jax.Array,
        *,
        train_state: CustomTrainState,
    ):
        return self._step_env(
            carry,
            _unused_step_index,
            train_state=train_state,
            epsilon=1.0,  # random actions
            env=self.train_env,
            env_params=self.train_env_params,
            reward_scale=self.config.rew_scale,
        )

    # @jit
    def update_step(
        self,
        runner_state: RunnerState,
        _unused_update_index: jax.Array,
    ) -> tuple[RunnerState, dict[str, jax.Array] | Metrics]:
        """Performs one round of gathering data followed by multiple epochs of training with that
        data.

        This is the body of the "for loop" that is done in `train`.
        """
        # jax.debug.print(
        #     "Update {} with runner_state.rng={}", _unused_update_index, runner_state.rng
        # )

        # jax.debug.print("Update step {}", _unused_update_index)
        config = self.config

        # train_state, memory_transitions, expl_state, test_metrics, rng = runner_state
        train_state = runner_state.train_state
        memory_transitions = runner_state.memory_transitions
        expl_state = runner_state.expl_state
        rng = runner_state.rng

        # new_rng is passed as the RNG for the next step.
        new_rng, rng = jax.random.split(rng)

        # SAMPLE PHASE
        # step the env
        epsilon = self.eps_scheduler(train_state.n_updates)
        epsilon = jnp.asarray(epsilon)
        # TODO: Why is `rng` being overwritten here?
        (expl_state, _rng), (transitions, infos) = jax.lax.scan(
            lambda expl_state_and_rng, _unused_step_index: self._step_env(
                expl_state_and_rng,
                _unused_step_index,
                train_state=train_state,
                epsilon=epsilon,
                env=self.train_env,
                env_params=self.train_env_params,
                reward_scale=self.config.rew_scale,
            ),
            init=(expl_state, rng),
            xs=jnp.arange(config.num_steps),
            length=config.num_steps,
        )
        # NOTE: Also needs to take into account data parallelism.
        env_steps_taken = config.num_steps * config.num_envs
        if num_dp_devices := get_mesh_axis_size("batch"):
            env_steps_taken *= num_dp_devices

        # update timesteps count
        train_state = train_state.replace(timesteps=train_state.timesteps + env_steps_taken)
        # There are `config.memory_window` transitions in the memory buffer.

        if config.memory_window > 0:
            # Create the train data by concatenating the memory + current transitions.
            train_transitions = jax.tree.map(
                lambda memory, current: jnp.concatenate([memory, current]),
                memory_transitions,
                transitions,
            )
            assert config.memory_window > 0
            # Take the last `memory_window` transitions as the new memory buffer.
            memory_transitions = jax.tree.map(
                lambda buffer: buffer[-config.memory_window :],
                train_transitions,
            )
        else:
            train_transitions = transitions
            # The memory_transitions just stays as-is (a 0-length array).

        # NETWORKS UPDATE
        (train_state, rng), (loss, qvals) = jax.lax.scan(
            lambda train_state_and_rng, _epoch_index: self._learn_epoch(
                train_state_and_rng,
                _epoch_index,
                transitions=train_transitions,
            ),
            init=(train_state, rng),
            xs=jnp.arange(config.num_epochs),
            length=config.num_epochs,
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
        if get_axis_env().axis_exists("batch"):
            train_metrics = jax.lax.pmean(train_metrics, axis_name="batch")
        # TODO: Re-add this outside `update_step` (in a sharded, smart way).
        # if config.test_during_training:
        #     rng, _rng = jax.random.split(rng)
        #     test_metrics = jax.lax.cond(
        #         train_state.n_updates % int(config.NUM_UPDATES * config.test_interval) == 0,
        #         lambda _: self.get_test_metrics(train_state, _rng),
        #         lambda _: test_metrics,
        #         operand=None,
        #     )
        # metrics.update({f"test_{k}": v for k, v in test_metrics.items()})

        runner_state = RunnerState(
            train_state=train_state,
            memory_transitions=memory_transitions,
            expl_state=expl_state,
            # test_metrics=test_metrics,
            rng=new_rng,
        )

        return runner_state, train_metrics

    # @jit
    def _learn_epoch(
        self,
        carry: tuple[CustomTrainState, chex.PRNGKey],
        _unused_epoch_index: jax.Array,
        *,
        transitions: Transition,
    ):
        config = self.config
        train_state, rng = carry

        def preprocess_transition(x, rng):
            # x: (num_steps, num_envs, ...)
            # todo: use einops to simplify this.
            x = jax.random.permutation(rng, x, axis=1)  # shuffle along the envs axis
            x = einops.rearrange(
                x,
                "t (minibatches envs) ... -> minibatches t envs ...",
                minibatches=config.num_minibatches,
            )
            # x = x.reshape(
            #     x.shape[0], config.num_minibatches, -1, *x.shape[2:]
            # )  # num_steps, minibatches, batch_size/num_minbatches,
            # x = jnp.swapaxes(x, 0, 1)  # (minibatches, num_steps, batch_size/num_minbatches, ...)
            return x

        rng, _rng = jax.random.split(rng)
        # num_minibatches, num_steps+memory_window, batch_size/num_minbatches, ...
        minibatches = jax.tree_util.tree_map(lambda x: preprocess_transition(x, _rng), transitions)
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

    # @jax.jit
    def _learn_phase(
        self,
        carry: tuple[CustomTrainState, chex.PRNGKey],
        minibatch: Transition,
    ):
        # minibatch shape: num_steps, batch_size, ...
        # with batch_size = num_envs/num_minibatches

        train_state, rng = carry

        (loss, (updates, qvals)), grads = jax.value_and_grad(
            lambda params: self._loss_fn(
                params,
                minibatch=minibatch,
                train_state=train_state,
                # hs=hs,
                # network=network,
                # config=config,
            ),
            has_aux=True,
        )(train_state.params)
        batch_stats = updates["batch_stats"]

        # if get_mesh_axis_size("batch"):  # Using data parallelism
        # todo: what to do about the batch statistics though? Is averaging them ok?
        # grads = jax.lax.pmean(grads, axis_name="batch")
        # batch_stats = jax.lax.pmean(batch_stats, axis_name="batch")
        # TODO: this is the same across all devices.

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
    ):
        network = self.network
        if isinstance(network, RNNQNetwork):
            assert isinstance(minibatch.network_output, RnnNetworkOutput)
            # hs of oldest step (batch_size, hidden_size)
            hs = minibatch.network_output.hidden[0]

            (_hs, q_vals), updates = network.apply(
                {"params": params, "batch_stats": train_state.batch_stats},
                hs,
                minibatch.obs,
                minibatch.last_done,
                minibatch.last_action,
                train=True,
                mutable=["batch_stats"],
            )
            assert isinstance(q_vals, jax.Array)  # (num_steps, batch_size, num_actions)
        else:
            # CNN can't handle the timestamp + batch dimensions here. Collapse them.
            # minibatch = rearrange(minibatch, "t b ... -> (t b) ...")

            def _fn(obs):
                q_vals, updates = network.apply(
                    {"params": params, "batch_stats": train_state.batch_stats},
                    obs,
                    train=True,
                    mutable=["batch_stats"],
                )
                assert isinstance(q_vals, jax.Array)
                return q_vals, updates

            q_vals, updates = jax.vmap(_fn)(minibatch.obs)
            updates = jax.tree.map(lambda v: jnp.mean(v, axis=0), updates)
            # q_vals, updates = network.apply(
            #     {"params": params, "batch_stats": train_state.batch_stats},
            #     minibatch.obs,
            #     train=True,
            #     mutable=["batch_stats"],
            # )
            assert isinstance(q_vals, jax.Array)
        # lambda returns are computed using num_steps as the horizon,
        # and optimizing from t=0 to num_steps-1
        target_q_vals = jax.lax.stop_gradient(q_vals)
        last_q = target_q_vals[-1].max(axis=-1)
        target = self._compute_targets(
            last_q,  # q_vals at t=num_steps-1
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
        # if get_mesh_axis_size("batch"):
        from jax._src.core import get_axis_env

        if get_axis_env().axis_exists("batch"):
            loss = jax.lax.pmean(loss, axis_name="batch")
        # todo: probably not necessary (already passing the `axis_name="batch"` to the BatchNorm layers)
        # updates = jax.lax.pmean(updates, axis_name="batch")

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
            target_bootstrap = reward + config.gamma * (1 - done) * next_q
            delta = lambda_returns - next_q
            lambda_returns = target_bootstrap + config.gamma * config.lamda * delta
            lambda_returns = (1 - done) * lambda_returns + done * reward
            next_q = jnp.max(q, axis=-1)
            return (lambda_returns, next_q), lambda_returns

        lambda_returns = reward[-1] + config.gamma * (1 - done[-1]) * last_q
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
        epsilon: float | jax.Array,
        env: BatchEnvWrapper | None = None,
        env_params: EnvParams | None = None,
        reward_scale: float | None = None,
    ):
        if env is None:
            env = self.train_env
        if env_params is None:
            env_params = self.train_env_params
        if reward_scale is None:
            reward_scale = self.config.rew_scale
        # env = env or self.train_env
        # env_params = env_params or self.train_env_params

        _config = self.config
        expl_state, rng = carry
        # hs = expl_state.hs
        last_obs = expl_state.obs
        last_done = expl_state.done
        last_action = expl_state.action
        env_state = expl_state.env_state

        num_envs = expl_state.done.shape[0]

        # hs, last_obs, last_done, last_action, env_state, rng = carry
        rng, rng_a, rng_s = jax.random.split(rng, 3)

        # _obs = last_obs[np.newaxis]  # (1 (dummy time), num_envs, obs_size)
        # _done = last_done[np.newaxis]  # (1 (dummy time), num_envs)
        # _last_action = last_action[np.newaxis]  # (1 (dummy time), num_envs)

        # new_hs, q_vals = network.apply(
        #     {
        #         "params": train_state.params,
        #         "batch_stats": train_state.batch_stats,
        #     },
        #     hs,
        #     _obs,
        #     _done,
        #     _last_action,
        #     train=False,
        # )  # (num_envs, hidden_size), (1, num_envs, num_actions)
        # assert isinstance(q_vals, jax.Array)
        # q_vals = q_vals.squeeze(axis=0)  # (num_envs, num_actions) remove the time dim
        network_actions, network_outputs = self.get_action(
            obs=expl_state.obs,
            done=expl_state.done,
            last_network_output=expl_state.network_output,
            train_state=train_state,
            # (TODO: check if/when `train=True` would make sense to use with batch_norm in flax)
            # always collecting with 'train=False' it seems.
            train=False,
        )
        # a key for sampling random actions and one for picking
        rng_act, rng_epsilon = jax.random.split(rng_a)
        action_space = env.action_space(env_params)
        if isinstance(action_space, gymnax.environments.spaces.Discrete):
            action_space.dtype = jnp.int32
        random_actions = action_space.sample(rng_act)
        new_action = jnp.where(
            jax.random.uniform(rng_epsilon, (num_envs,)) < epsilon,
            random_actions,
            network_actions,
        )
        assert isinstance(new_action, jax.Array)
        new_obs, new_env_state, reward, new_done, info = env.step(
            rng_s, env_state, new_action, env_params
        )
        assert isinstance(info, dict), info

        transition = Transition(
            obs=last_obs,
            action=new_action,
            reward=reward_scale * reward,
            done=new_done,
            last_done=last_done,
            # TODO: Very strange: combination of old and new stuff:
            last_action=last_action,  # OLD last action
            q_vals=network_outputs.q_values,  # NEW q-values
            network_output=network_outputs,
            # last_hs=expl_state.network_output.hidden,  # OLD hidden states
        )
        expl_state = ExplorationState(
            # hs=new_hs,
            obs=new_obs,
            done=new_done,
            action=new_action,
            env_state=new_env_state,
            network_output=network_outputs,
        )
        assert isinstance(rng, jax.Array)
        return (expl_state, rng), (transition, info)

    @staticmethod
    def _eps_greedy_exploration(rng: jax.Array, q_vals: jax.Array, eps: jax.Array):
        rng_a, rng_e = jax.random.split(
            rng
        )  # a key for sampling random actions and one for picking
        greedy_actions = jnp.argmax(q_vals, axis=-1)
        chosen_actions = jnp.where(
            jax.random.uniform(rng_e, greedy_actions.shape)
            < eps,  # pick the actions that should be random
            jax.random.randint(
                rng_a, shape=greedy_actions.shape, minval=0, maxval=q_vals.shape[-1]
            ),  # sample random actions,
            greedy_actions,
        )
        return chosen_actions

    # # @jit
    def create_agent(
        self,
        rng: chex.PRNGKey,
    ):
        env = self.env
        env_params = self.env_params
        network = self.network
        lr = self.lr
        max_grad_norm = self.config.max_grad_norm
        observation_space = env.observation_space(env_params)
        obs = observation_space.sample(rng)
        done = jnp.zeros_like(obs, shape=(), dtype=bool)
        # done = jnp.zeros((), dtype=bool)
        action_space = env.action_space(env_params)
        # Avoids a UserWarning because the space uses jnp.int_ (int64).
        if isinstance(action_space, gymnax.environments.spaces.Discrete):
            action_space.dtype = jnp.int32
        last_action = action_space.sample(rng)
        # (time_step, batch_size, obs_size)
        (obs, done, last_action) = jax.tree.map(
            lambda v: jnp.expand_dims(v, axis=[0, 1]), (obs, done, last_action)
        )
        # init_x = (
        #     jnp.zeros(
        #         (1, 1, *env.observation_space(env_params).shape)
        #     ),  # (time_step, batch_size, obs_size)
        #     jnp.zeros((1, 1)),  # (time_step, batch size)
        #     jnp.zeros((1, 1)),  # (time_step, batch size)
        # )  # (obs, dones, last_actions)
        # FIXME:
        if isinstance(network, RNNQNetwork):
            init_hs = network.initialize_carry(1)  # (batch_size, hidden_dim)
            # todo: shard_map errors in there:
            # Exception: Scan carry input and output got mismatched replication types [None, None] and [{'batch'}, {'batch'}].
            network_variables = network.init(rng, init_hs, obs, done, last_action, train=False)
        else:
            # todo: fix this, sort-of assumes that it's a CNN.
            network_variables = network.init(rng, obs, train=False)

        tx = optax.chain(
            optax.clip_by_global_norm(max_grad_norm),
            optax.radam(learning_rate=lr),
        )
        train_state = CustomTrainState.create(
            # apply_fn=network.apply, # TODO: Never actually used, makes it harder to specify in_specs for shard-map!
            apply_fn=None,
            params=network_variables["params"],
            batch_stats=network_variables["batch_stats"],
            tx=tx,
        )
        return train_state

    def collect_transitions(
        self,
        train_state: CustomTrainState,
        rng: chex.PRNGKey,
        # IDEA: reuse this function in other places than just gif creation.
        # *,
        env: Environment[TEnvState, TEnvParams],
        env_params: TEnvParams,
        num_envs: int = 1,
        num_steps: int = 200,
        epsilon: float = 0.0,
        use_train_wrappers: bool = True,
    ) -> tuple[Transition, LogEnvState[TEnvState], dict[str, jax.Array]]:
        """Collect transitions, including the full env state at each step, for rendering."""
        # TODO: Use fewer environments for just creating the gif, assuming the network can still be used
        # and if we use just one env, make sure that batch_norm layers in the network are okay with that.
        # todo: something lower than the 10_000 of test_num_steps but higher than the 128 of num_steps?
        # num_steps = self.config.test_num_steps
        # env = self.base_test_env

        # env = self.env
        # env_params = self.env_params

        # todo: when making a gif, we'd use fewer environments than when collecting transitions
        # for training or testing.

        # num_envs = (
        #     4
        #     if isinstance(
        #         env,
        #         CraftaxSymbolicEnv
        #         | CraftaxPixelsEnv
        #         | CraftaxClassicSymbolicEnv
        #         | EnvironmentNoAutoReset,
        #     )
        #     else 1
        # )
        # env_params = self.base_test_env_params

        fewer_envs_config = dataclasses.replace(
            self.config,
            num_envs=num_envs,
            num_steps=num_steps,
            test_num_envs=num_envs,
            test_num_steps=num_steps,
        )
        vec_env, vec_env_params = self.wrap_env(
            env=env, env_params=env_params, train=use_train_wrappers, config=fewer_envs_config
        )

        # IDEA: Could also start from some existing exploration state (or a slice of it)
        # if we wanted to reuse this function elsewhere?
        # expl_state = runner_state.expl_state
        # train_state = runner_state.train_state
        # expl_state = jax.tree.map(lambda v: v[:num_envs], runner_state.expl_state)

        expl_state = ExplorationState.init(
            env_key=rng, env=vec_env, env_params=vec_env_params, network=self.network
        )
        self = dataclasses.replace(self, config=fewer_envs_config)

        def _step_env_and_keep_env_state(
            expl_state_and_rng: tuple[ExplorationState, chex.PRNGKey],
            _unused_step_index: jax.Array,
        ):
            (expl_state, rng), (transition, info) = self._step_env(
                expl_state_and_rng,
                _unused_step_index,
                train_state=train_state,
                epsilon=epsilon,
                env=vec_env,
                env_params=vec_env_params,
                reward_scale=self.config.rew_scale,
            )
            # Add the environment state as an output.
            return (expl_state, rng), (transition, info, expl_state.env_state)

        # TODO: Scan carry input and output got mismatched replication types [None, None, None, None, None, None, None] and [{'batch'}, None, None, None, None, None, None].
        # if (mesh := get_abstract_mesh()) and get_mesh_axis_size("batch"):
        #     # ValueError: The spec of NamedSharding passed to with_sharding_constraint can only refer to Auto axes of the mesh. Got spec=PartitionSpec('batch',) and mesh=AbstractMesh('batch': 2, axis_types=(Manual,))
        #     expl_state = jax.lax.with_sharding_constraint(
        #         expl_state,
        #         shardings=jax.NamedSharding(mesh, jax.sharding.PartitionSpec("batch")),
        #         # *(None for _ in expl_state),
        #     )
        (_expl_state, _rng), (transitions, infos, env_states) = jax.lax.scan(
            lambda expl_state_and_rng, _unused_step_index: _step_env_and_keep_env_state(
                expl_state_and_rng,
                _unused_step_index,
            ),
            init=(expl_state, rng),
            xs=jnp.arange(num_steps),
            length=num_steps,
        )
        return transitions, env_states, infos


def render_episode(
    actor: Callable[
        [jax.Array, jax.Array, NetworkOutputT, chex.PRNGKey], tuple[jax.Array, NetworkOutputT]
    ],
    env: Environment[Any, TEnvParams],
    env_params: TEnvParams,
    initial_network_output: NetworkOutputT,
    gif_path: Path,
    rng: chex.PRNGKey,
    num_steps: int = 200,
):
    state_seq, reward_seq = [], []
    rng, rng_reset = jax.random.split(rng)
    obs, env_state = env.reset(rng_reset, env_params)
    network_output = initial_network_output
    done = jnp.zeros(1, dtype=bool)
    for step in range(num_steps):
        state_seq.append(env_state)
        rng, rng_act, rng_step = jax.random.split(rng, 3)
        action, network_output = actor(obs, done, network_output, rng_act)
        next_obs, next_env_state, reward, done, info = env.step(
            key=rng_step, state=env_state, action=action, params=env_params
        )
        reward_seq.append(reward)
        # if done or step >= 500:
        #     break
        obs = next_obs
        env_state = next_env_state

    cum_rewards = jnp.cumsum(jnp.array(reward_seq))
    vis = Visualizer(env, env_params, state_seq, cum_rewards)
    # gif_path = Path(log_dir) / f"epoch_{current_epoch}.gif"
    logger.info(f"Saving gif to {gif_path}")
    # print(f"Saving gif to {gif_path}")
    # Disable the "ffmpeg moviewriter not available, using Pillow" print to stderr that happens in
    # there.
    gif_path.parent.mkdir(exist_ok=True, parents=True)
    with contextlib.redirect_stderr(None):
        vis.animate(str(gif_path))
    plt.close(vis.fig)
