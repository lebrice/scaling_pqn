"""
This script uses BatchRenorm for more effective batch normalization in long training runs.

```
JAX_TRACEBACK_FILTERING=off srun --pty --nodes=1 --ntasks-per-node=1 --gpus-per-task=4 --cpus-per-task=48 --mem=0 --partition=gpubase_bynode_b3 \
    uv run python train.py
```

TODOS:
- read "Meta-learning optimizers for communication-efficient learning."
- Remove shard_map or use it to shard the seeds instead of the batch dimension.
- Add a script that uses Orion + jax.vmap to super-efficiently tune the hparams.
- Figure out a good metric that is correlated with the optimization working well (baseline).
    - Something to do with the gradient magniture or variance?
    - Something about the data-per-update ratio? (also checkout the paper about scaling the LR in RL)
"""

from __future__ import annotations

import ast
import dataclasses
import functools
import logging
import os
import sys
import time
import typing
import warnings
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import (
    Any,
    Literal,
    NamedTuple,
    ParamSpec,
    TypedDict,
    TypeVar,
)

import chex
import einops
import flax.core.frozen_dict
import flax.struct
import hydra
import hydra_zen
import hydra_zen.typing
import jax
import jax.distributed
import jax.experimental
import jax.experimental.shard_map
import jax.numpy as jnp
import numpy as np
import omegaconf
import optax
import orbax.checkpoint as ocp
import rich.logging
import rich.syntax
import rich.text
import yaml
from flax.core.frozen_dict import FrozenDict
from flax.training.train_state import TrainState
from flax.traverse_util import flatten_dict, unflatten_dict
from hydra.conf import HydraConf
from hydra.core.hydra_config import HydraConfig
from jax.experimental.shard_map import shard_map
from jax.sharding import Mesh, PartitionSpec
from omegaconf import OmegaConf
from rich import print
from safetensors.flax import load_file, save_file
from typing_extensions import NotRequired
from xtils.jitpp import Donate, Static, jit

import wandb
from scaling_pqn.craftax_wrappers import (
    BatchEnvWrapper,
    OptimisticResetVecEnvWrapper,
)
from scaling_pqn.networks.rnn import RNNQNetwork
from scaling_pqn.slurm_env import SlurmDistributedEnv
from scaling_pqn.utils import scan_with_progress

if typing.TYPE_CHECKING:
    # Importing these loads textures and stuff with Jax.
    # This is bad since we can't initialize jax distributed after jax is used.
    from craftax.craftax.craftax_state import EnvParams, EnvState
    from craftax.craftax.envs.craftax_symbolic_env import (  # noqa
        CraftaxSymbolicEnv,
        CraftaxSymbolicEnvNoAutoReset,
    )
else:
    EnvParams, EnvState = Any, Any
    CraftaxSymbolicEnv, CraftaxSymbolicEnvNoAutoReset = Any, Any


P = ParamSpec("P")
OutT = TypeVar("OutT")

logger = logging.getLogger(__name__)

SCRATCH = Path(os.environ["SCRATCH"])
omegaconf.OmegaConf.register_new_resolver("eval", ast.literal_eval)
omegaconf.OmegaConf.register_new_resolver("min", min)
omegaconf.OmegaConf.register_new_resolver("max", max)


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


# https://docs.jax.dev/en/latest/persistent_compilation_cache.html#quick-start
# jax.config.update("jax_compilation_cache_dir", str(SCRATCH / "jax_cache"))
# jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
# jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
# jax.config.update(
#     "jax_persistent_cache_enable_xla_caches", "xla_gpu_per_fusion_autotune_cache_dir"
# )


class Transition(flax.struct.PyTreeNode):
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
    # grad_steps: int = 0  # removed: already always the same as `step` (from the base class)


class ExplorationState(NamedTuple):
    hs: list[tuple[jax.Array, jax.Array]]
    obs: jax.Array
    done: jax.Array
    action: jax.Array
    env_state: EnvState
    # rng: chex.PRNGKey

    @staticmethod
    def init(
        env_key: chex.PRNGKey,
        env: Static[BatchEnvWrapper | OptimisticResetVecEnvWrapper],
        env_params: Static[EnvParams],
        network: Static[RNNQNetwork],
        num_envs: Static[int],
    ):
        _initial_obs, _initial_env_state = env.reset(env_key, env_params)
        return ExplorationState(
            hs=network.initialize_carry(num_envs),
            obs=_initial_obs,
            done=jnp.zeros((num_envs), dtype=bool),
            action=jnp.zeros((num_envs), dtype=int),
            env_state=_initial_env_state,
        )


class RunnerState(NamedTuple):
    train_state: CustomTrainState
    # memory_transitions: Transition  # (removed)
    expl_state: ExplorationState
    # test_metrics: dict | None  # why is this in here?
    rng: chex.PRNGKey


# @flax.struct.dataclass  # <-- required for JAX transformations
# class MyMetrics(clu.metrics.Collection):
#     td_loss: clu.metrics.Average.from_output("td_loss")
#     # accuracy: clu.metrics.Accuracy


class Results(TypedDict):
    runner_state: RunnerState
    train_metrics: dict[str, jax.Array]
    test_metrics: dict[str, jax.Array]


type HydraConfigFor[T] = hydra_zen.typing.Builds[type[T]]
type HydraPartialConfigFor[T] = hydra_zen.typing.PartialBuilds[type[T]]

from gymnax.environments.environment import Environment, TEnvParams, TEnvState  # noqa

type WrapperFn[Env: Environment] = Callable[[Env], Environment]


@dataclasses.dataclass(frozen=True)
class EnvConfig:
    base_env: HydraConfigFor[Environment]

    common_wrappers: dict[int, HydraPartialConfigFor[Callable[[Environment], Environment]]]

    train_wrappers: dict[int, HydraPartialConfigFor[Callable[[Environment], Environment]]]
    test_wrappers: dict[int, HydraPartialConfigFor[Callable[[Environment], Environment]]]


class Config(TypedDict):
    env: EnvConfig

    SEED: int
    NUM_SEEDS: int
    TOTAL_TIMESTEPS: int
    NUM_STEPS: int
    NUM_ENVS: int
    TOTAL_TIMESTEPS_DECAY: int
    NUM_ENVS: int
    NUM_MINIBATCHES: int
    NUM_EPOCHS: int
    ENV_NAME: str
    EPS_START: float
    EPS_FINISH: float
    EPS_DECAY: int
    EPS_TEST: float
    LR: float
    NORM_TYPE: Literal["layer_norm", "batch_norm"] | None
    NORM_INPUT: NotRequired[bool]
    NORM_LAYERS: NotRequired[int]
    TEST_NUM_ENVS: int
    TEST_INTERVAL: int
    MAX_GRAD_NORM: float
    LAMBDA: float
    GAMMA: float
    REW_SCALE: float
    HIDDEN_SIZE: NotRequired[int]
    NUM_LAYERS: NotRequired[int]
    ENTITY: str
    PROJECT: str
    WANDB_MODE: NotRequired[Literal["disabled", "online", "offline"]]
    ALG_NAME: str
    SAVE_PATH: str
    WANDB_LOG_ALL_SEEDS: NotRequired[bool]
    HYP_TUNE: bool

    # Fields specificic to this file (compared to pqn_gymnax)
    USE_OPTIMISTIC_RESETS: bool
    MEMORY_WINDOW: int
    # Fields that are written-to in `make_train`:
    # todo: move these out of here.
    NUM_UPDATES: int
    NUM_UPDATES_DECAY: int
    OPTIMISTIC_RESET_RATIO: int
    TEST_NUM_STEPS: int


@hydra.main(version_base=None, config_path="./configs", config_name="baseline")
def main(dict_config: omegaconf.DictConfig):
    _config_dict = OmegaConf.to_container(dict_config, resolve=True)
    assert isinstance(_config_dict, dict)
    _config = _config_dict
    config: Config = typing.cast(Config, _config)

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
        rich.print(rich.syntax.Syntax(yaml.dump(dict(_config)), lexer="yaml"))

    logger.info(f"{jax.devices()=}, {jax.local_devices()=}")

    rng = jax.random.key(config["SEED"])

    wandb_init(SLURM_ENV, config, hydra_config=HydraConfig.get())

    # TODO: Look into `flax.jax_utils.replicate` and how it is used in the Stoix repo
    # https://github.com/EdanToledo/Stoix/blob/main/stoix/systems/q_learning/ff_qr_dqn.py

    # TODO: Add profiling hooks following https://docs.jax.dev/en/latest/profiling.html
    assert (config["NUM_STEPS"] * config["NUM_ENVS"]) % config["NUM_MINIBATCHES"] == 0, (
        "NUM_MINIBATCHES must divide NUM_STEPS*NUM_ENVS"
    )

    # todo: Would like to remove this "optimistic resets" wrapper, since it would make the code much simpler
    # and give us explicit control over the vmapping of step/reset.
    train_env, train_env_params, test_env, test_env_params = make_envs(
        hydra_zen.instantiate(config["env"], _recursive_=False)
    )
    # make_craftax_env_from_name(config["ENV_NAME"], auto_reset=not config["USE_OPTIMISTIC_RESETS"])
    # assert isinstance(base_env, CraftaxSymbolicEnv | CraftaxSymbolicEnvNoAutoReset)
    # env_params = base_env.default_params

    # TODO: Disabling multiple seeds for now, to make it simpler to learn how to distribute
    # this across devices.
    # num_seeds = config["NUM_SEEDS"]
    # rngs = jax.random.split(rng, num_seeds)
    train_fn = functools.partial(
        train,
        config=FrozenDict(config),  # type: ignore
        train_env=train_env,
        train_env_params=train_env_params,
        test_env=test_env,
        test_env_params=test_env_params,
    )
    seeds_per_gpu = config["NUM_SEEDS"]

    mesh = jax.make_mesh((jax.device_count(),), ("seed",))

    train_fn = jax.vmap(train_fn, axis_name="seeds")

    train_fn = shard_map(
        train_fn, mesh=mesh, in_specs=PartitionSpec("seed"), out_specs=PartitionSpec("seed")
    )
    # Create a different RNG for each run
    rngs = jax.random.split(rng, mesh.size * seeds_per_gpu)
    # rngs = jnp.reshape(rngs, (jax.device_count() // gpus_per_run, seeds_per_gpu))

    # if num_seeds := config["NUM_SEEDS"] > 1:
    #     rngs = jax.random.split(rng, num_seeds)
    #     train_fn = jax.vmap(train_fn, axis_name="seeds")
    # else:
    #     rngs = rng

    logger.info("starting to JIT the train_fn.")
    t0 = time.time()
    train_fn = jax.jit(train_fn).lower(rngs).compile()
    logger.info(f"Took {time.time() - t0} to JIT the train_fn.")

    _start = time.time()

    outs: Results = train_fn(rngs)
    outs = jax.block_until_ready(outs)

    time_taken = time.time() - _start
    logger.info(f"Took {time_taken} seconds to complete.")
    n_steps_done = outs["runner_state"].train_state.timesteps
    logger.info(
        f"{n_steps_done} env steps were done ({n_steps_done / time_taken:.3f} steps/s overall, including time to JIT.)"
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


def make_envs(env_config: EnvConfig):
    train_env = hydra_zen.instantiate(env_config.base_env)
    test_env = hydra_zen.instantiate(env_config.base_env)
    # train_wrappers = env_config.pop("train_wrappers", {})
    # test_wrappers = env_config.pop("test_wrappers", {})

    for _wrapper_key, wrapper_config in sorted(env_config.common_wrappers.items()):
        common_wrapper_fn = hydra_zen.instantiate(wrapper_config)
        logger.info(
            f"Applying wrapper (key={_wrapper_key}) {common_wrapper_fn} to both train and test envs."
        )
        train_env = common_wrapper_fn(train_env)
        test_env = common_wrapper_fn(test_env)

    for wrapper_index_key, wrapper_config in sorted(env_config.train_wrappers.items()):
        wrapper_partial = hydra.utils.instantiate(wrapper_config)
        assert isinstance(wrapper_partial, functools.partial), wrapper_partial
        logger.info(f"Applying wrapper (key={wrapper_index_key}) {wrapper_partial} to Train env.")
        train_env = wrapper_partial(train_env)

    for wrapper_index_key, wrapper_config in sorted(env_config.test_wrappers.items()):
        wrapper_partial = hydra.utils.instantiate(wrapper_config)
        assert isinstance(wrapper_partial, functools.partial), wrapper_partial
        logger.info(f"Applying wrapper (key={wrapper_index_key}) {wrapper_partial} to test env.")
        test_env = wrapper_partial(test_env)

    # Would be nice to also change those, actually.
    train_env_params = train_env.default_params
    test_env_params = test_env.default_params
    return train_env, train_env_params, test_env, test_env_params


def get_distributed_testing_fn(
    mesh: Mesh,
    network: Static[RNNQNetwork],
    test_env: Static[OptimisticResetVecEnvWrapper | BatchEnvWrapper],
    env_params: Static[EnvParams],
    total_test_steps: int,
    test_num_envs: int,
    eps_test: float,
):
    # todo: Check Craftax, it might be necessary to set a minimum number of steps
    # so that at least an episode is done per device, or something similar?
    test_steps_per_device = total_test_steps // mesh.devices.size

    @jit
    @functools.partial(
        jax.experimental.shard_map.shard_map,
        mesh=mesh,
        in_specs=(
            replicated,  # Replicate these on each  # type: ignore
            replicated,  # Replicate these on each  # type: ignore
            per_device,  # type: ignore
        ),
        out_specs=PartitionSpec(),
        check_rep=False,  # get weird error with scan input / output sharding being different?
    )
    def _distributed_test(
        train_state: CustomTrainState, env_key: jax.Array, actor_key: jax.Array
    ) -> dict[str, jax.Array]:
        if actor_key.shape == (1,):
            actor_key = actor_key[0]  # This is only true with shard_map?
        metrics = get_test_metrics(
            train_state,
            env_key,
            actor_key,
            network=network,
            test_env=test_env,
            env_params=env_params,
            test_num_steps=test_steps_per_device,
            test_num_envs=test_num_envs,
            eps_test=eps_test,
        )
        mean_metrics = jax.lax.pmean(metrics, axis_name="batch")
        return mean_metrics

    return _distributed_test


per_device = PartitionSpec("batch")
replicated = PartitionSpec()


def get_train_epoch_fn(
    mesh: Static[Mesh],
    env: Static[BatchEnvWrapper | OptimisticResetVecEnvWrapper],
    network: Static[RNNQNetwork],
    env_params: Static[EnvParams],
    eps_scheduler: Static[optax.Schedule],
    num_steps_per_env: Static[int],
    num_envs: Static[int],
    num_minibatches: Static[int],
    gamma: Static[float],
    lambda_: Static[float],
    reward_scaling_coefficient: Static[float],
    num_epochs: Static[int],
):
    train_epoch_fn = functools.partial(
        distributed_train_epoch,
        # carry,
        # epoch,
        env=env,
        network=network,
        env_params=env_params,
        eps_scheduler=eps_scheduler,
        num_steps_per_env=num_steps_per_env,
        num_envs=num_envs,
        num_minibatches=num_minibatches,
        gamma=gamma,
        lambda_=lambda_,
        reward_scaling_coefficient=reward_scaling_coefficient,
        num_epochs=num_epochs,
    )
    return shard_map(
        train_epoch_fn,
        mesh=mesh,
        in_specs=(
            RunnerState(
                replicated,  # train_state: CustomTrainState  # type: ignore
                per_device,  # expl_state: _ExplorationState  # type: ignore
                per_device,  # rng: chex.PRNGKey  # type: ignore
            ),
            replicated,  # update
        ),
        out_specs=(
            RunnerState(
                replicated,  # train_state: CustomTrainState  # type: ignore
                per_device,  # expl_state: _ExplorationState  # type: ignore
                per_device,  # rng: chex.PRNGKey  # type: ignore
            ),
            replicated,  # metrics
        ),
        check_rep=False,  # get weird error with scan input / output sharding being different?
    )


@jit
def distributed_train_epoch(
    carry: RunnerState,
    epoch: jax.Array,
    *,
    network: Static[RNNQNetwork],
    num_envs: Static[int],
    num_steps_per_env: Static[int],
    num_minibatches: Static[int],
    gamma: float,
    lambda_: float,
    env: Static[BatchEnvWrapper | OptimisticResetVecEnvWrapper],
    env_params: EnvParams,
    eps_scheduler: Static[optax.Schedule],
    num_epochs: Static[int],
    reward_scaling_coefficient: float,
):
    train_state, exploration_state, rng = carry
    if rng.shape == (1,):
        # shard_map does this.
        rng = rng[0]
    jax.debug.print("rng: {}", rng)
    rng, actor_rng, env_rng = jax.random.split(rng, 3)
    (new_train_state, exploration_state), (loss, qvals, infos) = train_epoch(
        (train_state, exploration_state),
        epoch,
        env_base_rng=env_rng,
        actor_base_rng=actor_rng,
        num_envs=num_envs,
        num_steps_per_env=num_steps_per_env,
        network=network,
        num_minibatches=num_minibatches,
        gamma=gamma,
        lambda_=lambda_,
        env=env,
        env_params=env_params,
        eps_scheduler=eps_scheduler,
        num_epochs=num_epochs,
        reward_scaling_coefficient=reward_scaling_coefficient,
    )
    returned_episode = infos["returned_episode"]
    assert isinstance(returned_episode, jax.Array)

    metrics_to_sum = ["returned_episode", "timestep"]
    # todo: Simplify

    mean_infos_from_completed_episodes = jax.tree.map(
        lambda x: jnp.mean(x, where=returned_episode),
        {k: v for k, v in infos.items() if k != "returned_episode"},
    )
    worker_metrics = {
        "td_loss": loss.mean(),  # mean of the `NUM_MINIBATCHES` updates
        "qvals": qvals.mean(),
        "returned_episode": returned_episode.sum(),
        **mean_infos_from_completed_episodes,
    }
    # jax.debug.print("rng: {} Loss {}", rng, loss)
    # Some metrics shouldn't be averaged! They should be summed.
    # for example `returned_episode`w
    # todo: Check if the achievements should be averaged.
    # todo: How to control wether to sync or not? We can't leave the pmean
    # if not under shard_map!
    summed_metrics = jax.lax.psum(
        {k: v for k, v in worker_metrics.items() if k in metrics_to_sum},
        axis_name="batch",
    )
    averaged_metrics = jax.lax.pmean(
        {k: v for k, v in worker_metrics.items() if k not in metrics_to_sum},
        axis_name="batch",
    )
    metrics = {**summed_metrics, **averaged_metrics}

    # TODO: Figure out why this isn't already the case
    new_train_state = dataclasses.replace(
        new_train_state,
        timesteps=train_state.timesteps + num_steps_per_env * num_envs * jax.device_count(),
    )

    rng = jnp.expand_dims(rng, 0)  # for shard_map, seems to be necessary.
    return RunnerState(new_train_state, exploration_state, rng), metrics


def log_wandb(step: jax.Array, *stuff):
    jax.experimental.io_callback(wandb.log, (), *stuff, step=step)


# todo: doubt that this `train` function could be jitted, and even so,
# not sure if there's really a benefit in doing so.
@jit
def train(
    rng: chex.PRNGKey,  # global base rng (same on all nodes and tasks).
    config: Static[Config],
    train_env: Static[OptimisticResetVecEnvWrapper | BatchEnvWrapper],
    train_env_params: Static[EnvParams],
    test_env: Static[OptimisticResetVecEnvWrapper | BatchEnvWrapper],
    test_env_params: Static[EnvParams],
) -> Results:
    env = train_env
    num_envs: int = config["NUM_ENVS"]
    test_num_envs: int = config["TEST_NUM_ENVS"]
    num_steps_per_env: int = config["NUM_STEPS"]

    # Purely data-parallel for now.
    gpus_per_run = 1  # jax.device_count()

    mesh = jax.make_mesh(
        (
            # jax.device_count() // gpus_per_run,  # idea, use shard-map to distribute the seeds over the gpus?
            gpus_per_run,
        ),
        ("batch"),
    )

    env_steps_per_loop_iteration = num_steps_per_env * num_envs * jax.device_count()
    total_timesteps = int(config["TOTAL_TIMESTEPS"])
    total_timesteps_decay = int(config["TOTAL_TIMESTEPS_DECAY"])

    # todo: this is weird, fix this later where the schedulers are used.
    num_epochs = int(total_timesteps / env_steps_per_loop_iteration)
    num_updates_decay = int(config["TOTAL_TIMESTEPS_DECAY"] / env_steps_per_loop_iteration)
    assert config["EPS_DECAY"] * num_updates_decay > 0

    eps_scheduler = optax.linear_schedule(
        config["EPS_START"],
        config["EPS_FINISH"],
        config["EPS_DECAY"] * total_timesteps_decay,
    )
    assert num_updates_decay * config["NUM_MINIBATCHES"] * config["NUM_EPOCHS"] > 0
    lr_scheduler = optax.linear_schedule(
        init_value=config["LR"],
        end_value=1e-20,
        transition_steps=total_timesteps_decay,
        # transition_steps=(num_updates_decay)
        # * config["NUM_MINIBATCHES"]
        # * config["NUM_EPOCHS"],
    )
    lr = lr_scheduler if config.get("LR_LINEAR_DECAY", False) else config["LR"]

    # INIT NETWORK AND OPTIMIZER
    network = RNNQNetwork(
        action_dim=env.action_space(train_env_params).n,
        hidden_size=config.get("HIDDEN_SIZE", 128),
        num_layers=config.get("NUM_LAYERS", 2),
        num_rnn_layers=config.get("NUM_RNN_LAYERS", 1),
        norm_type=config["NORM_TYPE"],
        norm_input=config.get("NORM_INPUT", False),
        add_last_action=config.get("ADD_LAST_ACTION", False),  # True in config
    )

    # note: `train_state` should be exactly the same on all tasks and all nodes.

    # TODO: Change this into a scan that tests once every `some_fn_of(config["TEST_INTERVAL"])`
    # updates instead.

    # TRAINING LOOP
    # todo: potentially resume this by loading this initial state from a file.

    network_init_rng = rng
    train_state = create_agent(
        network_init_rng,
        env=env,
        env_params=train_env_params,
        max_grad_norm=config["MAX_GRAD_NORM"],
        network=network,
        lr=lr,
    )

    # Get the test metrics as the average of metrics on each device, with a different
    # RNG for action selection in the actor.
    # This is shard_mapped so each device has a different initial exploration_state
    # (just the initial obs and env_state)
    def init_fn(rng: chex.PRNGKey):
        if rng.shape == (1,):
            # shard_map does this.
            # Each device gets a different key of shape (1,) so we need to unpack it.
            rng = rng[0]
        return ExplorationState.init(
            rng,
            env=env,
            env_params=train_env_params,
            network=network,
            num_envs=num_envs,
        )

    exploration_state = init_fn(rng)
    # exploration_state = shard_map(
    #     init_fn, mesh=mesh, in_specs=per_device, out_specs=per_device, check_rep=False
    # )(jax.random.split(rng, jax.device_count()))

    distributed_test_fn = get_distributed_testing_fn(
        mesh=mesh,
        network=network,
        test_env=test_env,
        env_params=test_env_params,
        total_test_steps=config["TEST_NUM_STEPS"],
        test_num_envs=test_num_envs,
        eps_test=config["EPS_TEST"],
    )
    # todo: fix this, don't shard_map over all devices for a single run..
    # TODO: Add a "runs" dimension where nothing is reduced
    distributed_train_epoch_fn = functools.partial(
        distributed_train_epoch,
        # carry,
        # epoch,
        env=env,
        network=network,
        env_params=train_env_params,
        eps_scheduler=eps_scheduler,
        num_steps_per_env=num_steps_per_env,
        num_envs=num_envs,
        num_minibatches=config["NUM_MINIBATCHES"],
        gamma=config["GAMMA"],
        lambda_=config["LAMBDA"],
        num_epochs=config["NUM_EPOCHS"],
        reward_scaling_coefficient=config["REW_SCALE"],
    )

    checkpoint_dir = Path(config["SAVE_PATH"]) if "SAVE_PATH" in config else None

    # Give a different rng key for each device.
    rngs = jax.random.split(rng, jax.device_count())

    if checkpoint_dir is None:
        default_checkpoint_dir = Path(os.environ["SCRATCH"]) / "logs/default"
        print(f"Using a default checkpoint dir of {default_checkpoint_dir}")
        if default_checkpoint_dir.exists():
            warnings.warn(
                RuntimeWarning(f"Removing previous contents of {default_checkpoint_dir}")
            )
        ocp.test_utils.erase_and_create_empty(default_checkpoint_dir)
        checkpoint_dir = default_checkpoint_dir
    checkpoint_dir = checkpoint_dir.resolve()

    # checkpoint_manager = ocp.CheckpointManager(
    #     checkpoint_dir,
    #     options=ocp.CheckpointManagerOptions(max_to_keep=3, save_interval_steps=100),
    # )

    runner_state = RunnerState(train_state=train_state, expl_state=exploration_state, rng=rngs)
    # todo: make this vmap-able as a callback somehow?
    # runner_state, config = _resume_if_checkpoint_exists(
    #     checkpoint_dir, checkpoint_manager, runner_state, config
    # )
    # current_epoch = runner_state.train_state.timesteps // env_steps_per_loop_iteration

    current_epoch = 0
    print(f"Current epoch: {current_epoch} out of {num_epochs} total epochs")

    def iteration(
        runner_state: RunnerState, epoch: jax.Array
    ) -> tuple[RunnerState, dict[str, jax.Array]]:
        # (train_state, exploration_state, rngs)

        start_time = jax.pure_callback(
            time.time,
            result_shape_dtypes=jax.ShapeDtypeStruct((), jnp.float32),
            vmap_method="sequential",
        )
        runner_state, train_metrics = distributed_train_epoch_fn(
            runner_state,
            jnp.asarray(epoch),
        )
        runner_state = jax.block_until_ready(runner_state)
        end_time = jax.pure_callback(
            time.time,
            result_shape_dtypes=jax.ShapeDtypeStruct((), jnp.float32),
            vmap_method="sequential",
        )
        jax.debug.print("Time taken for iteration {}: {}", epoch, end_time - start_time)
        jax.experimental.io_callback(
            lambda *things: logger.info("Time taken for iteration {}: {}", *things),
            (),
            epoch,
            end_time - start_time,
        )
        env_steps_per_second = env_steps_per_loop_iteration / (end_time - start_time)
        # metric_writer.write_scalars(step=train_state.timesteps, scalars=train_metrics)
        jax.experimental.io_callback(
            wandb.log, (), train_metrics, step=runner_state.train_state.timesteps
        )
        jax.experimental.io_callback(
            wandb.log,
            (),
            {"env_steps_per_second": env_steps_per_second},
            step=runner_state.train_state.timesteps,
            # todo: use the sharding argument to only run this callback on the first task somehow?
            # sharding=...,
        )
        # checkpoint_manager.save(
        #     epoch,
        #     args=ocp.args.StandardSave(
        #         RunnerState(train_state=train_state, expl_state=exploration_state, rng=rngs)  # type: ignore
        #     ),
        #     metrics=train_metrics,
        # )
        return runner_state, train_metrics

    # pbar = tqdm.tqdm(
    #     range(current_epoch, num_epochs),
    #     initial=current_epoch,
    #     total=num_epochs,
    #     desc="Training",
    #     disable=not (jax.process_index() == 0 and sys.stdout.isatty()),
    #     unit_scale=env_steps_per_loop_iteration,
    #     unit="Environment steps",
    # )
    # train_metrics = {}
    # todo: These are a bit annoying to setup and use and don't seem to provide much value atm.
    # hooks = [
    #     # Outputs progress via metric writer (in this case logs & TensorBoard).
    #     clu.periodic_actions.ReportProgress(
    #         num_train_steps=total_timesteps, every_secs=60, writer=metric_writer
    #     ),
    #     clu.periodic_actions.ProfileAllHosts(logdir=str(checkpoint_dir)),
    # ]
    # for epoch in pbar:
    #     # start_time = time.time()
    #     start_time = jax.pure_callback(time.time, result_shape_dtypes=(), vmap_method="sequential")
    #     (train_state, exploration_state, rngs), train_metrics = distributed_train_epoch(
    #         (train_state, exploration_state, rngs),
    #         jnp.asarray(epoch),
    #     )
    #     train_metrics = jax.block_until_ready(train_metrics)
    #     end_time = jax.pure_callback(time.time, result_shape_dtypes=(), vmap_method="sequential")
    #     env_steps_per_second = env_steps_per_loop_iteration / (end_time - start_time)
    #     # metric_writer.write_scalars(step=train_state.timesteps, scalars=train_metrics)
    #     jax.experimental.io_callback(wandb.log, train_metrics, step=train_state.timesteps)
    #     jax.experimental.io_callback(
    #         wandb.log,
    #         {"env_steps_per_second": env_steps_per_second},
    #         step=train_state.timesteps,
    #         # todo: use the sharding argument to only run this callback on the first task somehow?
    #         # sharding=...,
    #     )
    #     jax.experimental.io_callback(pbar.set_postfix, metrics_str(train_metrics))

    #     for hook in hooks:
    #         hook(epoch)

    #     checkpoint_manager.save(
    #         epoch,
    #         args=ocp.args.StandardSave(
    #             RunnerState(train_state=train_state, expl_state=exploration_state, rng=rngs)  # type: ignore
    #         ),
    #         metrics=train_metrics,
    #     )

    runner_state, train_metrics = scan_with_progress(
        iteration,
        init=runner_state,
        xs=jnp.arange(current_epoch, num_epochs),
        length=num_epochs - current_epoch,
        # progress bar args:
        initial=current_epoch,
        total=num_epochs,
        disable=not (jax.process_index() == 0 and sys.stdout.isatty()),
        unit_scale=env_steps_per_loop_iteration,
        unit="Environment steps",
        desc="Training...",
    )
    # todo: make this into a vmappable callback.
    # checkpoint_manager.save(
    #     num_epochs,
    #     args=ocp.args.StandardSave(runner_state),  # type: ignore
    #     metrics=train_metrics,
    #     force=True,
    # )
    # checkpoint_manager.close()

    # todo: should have a `test_rng` that is clearly separated from `rng`.
    test_rng = rng
    actor_keys = jax.random.split(test_rng, jax.device_count())
    env_key = test_rng
    test_metrics = distributed_test_fn(train_state, env_key, actor_keys)
    jax.experimental.io_callback(
        lambda metrics: logger.info("Test Metrics: {}", metrics), (), test_metrics
    )
    jax.experimental.io_callback(
        wandb.log,
        (),
        {f"test/{k}": v for k, v in test_metrics.items()},
        step=train_state.timesteps,
    )
    return Results(
        runner_state=runner_state,
        train_metrics=train_metrics,
        test_metrics=test_metrics,
    )


def _evaluate(
    train_state: CustomTrainState,
    val_rng: jax.Array,
    distributed_test_fn: Callable[[CustomTrainState, jax.Array, jax.Array], dict[str, jax.Array]],
) -> dict[str, jax.Array]:
    actor_keys = jax.random.split(val_rng, jax.device_count())
    env_key = val_rng
    val_metrics = distributed_test_fn(train_state, env_key, actor_keys)
    val_metrics = {f"val/{k}": v for k, v in val_metrics.items()}
    jax.debug.callback(wandb.log, val_metrics, step=train_state.timesteps)
    return val_metrics


def _resume_if_checkpoint_exists(
    checkpoint_dir: Path,
    checkpoint_manager: ocp.CheckpointManager,
    initial_runner_state: RunnerState,
    config: Config,
) -> tuple[RunnerState, Config]:
    if not checkpoint_dir.exists() or checkpoint_manager.latest_step() is None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_manager.save(0, args=ocp.args.StandardSave(initial_runner_state))  # type: ignore
        config = flax.core.frozen_dict.unfreeze(config)
        (checkpoint_dir / "config.yaml").write_text(yaml.dump(config))
        return initial_runner_state, config

    latest_step = checkpoint_manager.latest_step()
    logger.info(f"Resuming from checkpoint at step {latest_step} from {checkpoint_dir}")
    # _shapes_dtypes = jax.tree.map(ocp.utils.to_shape_dtype_struct, initial_runner_state)
    runner_state = checkpoint_manager.restore(
        latest_step,
        # args=ocp.args.StandardRestore(_shapes_dtypes),  # type: ignore
    )
    config = yaml.safe_load((checkpoint_dir / "config.yaml").read_text())
    config = flax.core.frozen_dict.freeze(config)

    assert isinstance(runner_state, dict)
    runner_state = RunnerState(
        train_state=dataclasses.replace(
            initial_runner_state.train_state, **runner_state["train_state"]
        ),
        rng=runner_state["rng"],
        expl_state=ExplorationState(**runner_state["expl_state"]),
    )
    return runner_state, config


def metrics_str(metrics: dict[str, jax.Array]):
    filtered = {
        k: v.item() for k, v in metrics.items() if not k.startswith("Achievements") or v != 0
    }
    return {
        k: v
        for k, v in sorted(
            filtered.items(), key=lambda item: item[0].count("return"), reverse=True
        )
    }


class Metrics(TypedDict):
    td_loss: jax.Array
    qvals: jax.Array
    discount: jax.Array
    returned_episode: jax.Array
    returned_episode_lengths: jax.Array
    returned_episode_returns: jax.Array
    timestep: jax.Array


@jit
def initial_state(
    rng: chex.PRNGKey,
    env_params: Static[EnvParams],
    env: Static[BatchEnvWrapper | OptimisticResetVecEnvWrapper],
    test_env: Static[BatchEnvWrapper | OptimisticResetVecEnvWrapper],
    num_envs: Static[int],
    network: Static[RNNQNetwork],
    max_grad_norm: Static[float],
    lr: Static[optax.Schedule | float],
    test_num_envs: Static[int],
    test_num_steps: Static[int],
    eps_test: Static[float],
    with_initial_test_metrics: Static[bool],
    mesh: Static[Mesh],
):
    # Network weights are initialized to the same value on all devices.
    network_init_rng, env_key = jax.random.split(rng)
    train_state = create_agent(
        network_init_rng,
        env=env,
        env_params=env_params,
        max_grad_norm=max_grad_norm,
        network=network,
        lr=lr,
    )
    # Get the test metrics as the average of metrics on each device, with a different
    # RNG for action selection in the actor.
    _initial_obs, _initial_env_state = env.reset(env_key, env_params)
    expl_state = ExplorationState(
        hs=network.initialize_carry(num_envs),
        obs=_initial_obs,
        done=jnp.zeros((num_envs), dtype=bool),
        action=jnp.zeros((num_envs), dtype=int),
        env_state=_initial_env_state,
    )

    return train_state, expl_state


@jit
def random_step(
    carry: tuple[ExplorationState, chex.PRNGKey],
    _step: jax.Array,
    *,
    network: Static[RNNQNetwork],
    train_state: CustomTrainState,
    env: Static[BatchEnvWrapper],
    env_params: Static[EnvParams],
    reward_scaling_factor: float = 1.0,
):
    expl_state, rng = carry
    hs, last_obs, last_done, last_action, env_state = expl_state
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
    # _rngs = jax.random.split(rng_a, num_envs)
    new_action = jax.random.randint(rng_a, shape=q_vals.shape, minval=0, maxval=q_vals.shape[-1])
    # new_action = jax.vmap(eps_greedy_exploration, axis_name="envs")(_rngs, q_vals, eps)
    new_obs, new_env_state, reward, new_done, info = env.step(
        rng_s, env_state, new_action, env_params
    )
    transition = Transition(
        last_hs=hs,
        obs=last_obs,
        action=new_action,
        reward=reward_scaling_factor * reward,
        done=new_done,
        last_done=last_done,
        last_action=last_action,
        q_vals=q_vals,
    )
    new_expl_state = ExplorationState(
        new_hs,
        new_obs,
        new_done,
        new_action,
        new_env_state,
    )
    return (new_expl_state, rng), transition


@jit
def get_test_metrics(
    train_state: CustomTrainState,
    test_env_base_rng: chex.PRNGKey,
    actor_base_rng: chex.PRNGKey,
    *,
    network: Static[RNNQNetwork],
    test_env: Static[OptimisticResetVecEnvWrapper | BatchEnvWrapper],
    env_params: Static[EnvParams],
    test_num_envs: Static[int],
    test_num_steps: Static[int],
    eps_test: float,
):
    # assert config["TEST_DURING_TRAINING"] # otherwise don't call this function!
    # test_during_training = config.get("TEST_DURING_TRAINING", False)
    # test_num_envs: int = config["TEST_NUM_ENVS"]
    # test_num_steps: int = config["TEST_NUM_STEPS"]
    # eps_test: float = config["EPS_TEST"]

    # note: `rng` was unused after this, so using the input (and renaming it to `test_env_rng` instead.)
    # rng, _test_rng = jax.random.split(rng)
    init_obs, env_state = test_env.reset(test_env_base_rng, env_params)
    exploration_state = ExplorationState(
        hs=network.initialize_carry(test_num_envs),  # (n_envs, hs_size)
        obs=init_obs,
        done=jnp.zeros((test_num_envs), dtype=bool),
        action=jnp.zeros((test_num_envs), dtype=int),
        env_state=env_state,
    )

    # We don't care about the resulting exploration state or modified rng here. (_)
    _, infos = jax.lax.scan(
        lambda exploration_state, step: _greedy_env_step(
            exploration_state,
            step,
            actor_base_rng=actor_base_rng,
            test_env_base_rng=test_env_base_rng,
            test_num_envs=test_num_envs,
            eps_test=eps_test,
            network=network,
            train_state=train_state,
            test_env=test_env,
            env_params=env_params,
        ),
        exploration_state,
        xs=jnp.arange(test_num_steps),  # None,
        length=test_num_steps,
        # desc="Testing...",
    )
    returned_episode = infos["returned_episode"]
    assert isinstance(returned_episode, jax.Array)
    # return mean of the infos where the episode is done.
    mean_done_infos = jax.tree.map(
        lambda x: jnp.mean(x, where=returned_episode),
        # lambda x: (x * returned_episode).sum() / returned_episode_sum,
        infos,
    )
    return mean_done_infos


@jit
def _greedy_env_step(
    exploration_state: ExplorationState,
    step: jax.Array,
    actor_base_rng: chex.PRNGKey,
    test_env_base_rng: chex.PRNGKey,
    *,
    test_num_envs: Static[int],
    eps_test: float,
    network: Static[RNNQNetwork],
    train_state: CustomTrainState,
    # config: Static[Config],
    test_env: Static[OptimisticResetVecEnvWrapper | BatchEnvWrapper],
    env_params: Static[EnvParams],
):
    # note: rng_s was unused.
    # rng, action_rng, rng_s = jax.random.split(rng, 3)
    # NOTE: Below this used to pass the same `test_env_rng` to test_env.step at every step.
    # Here instead I'm folding in the step.
    test_env_step_rng = jax.random.fold_in(test_env_base_rng, step)
    actor_rng = jax.random.fold_in(actor_base_rng, step)
    network_forward_pass_rng, action_selection_rng = jax.random.split(actor_rng, 2)

    hs, last_obs, last_done, last_action, env_state = exploration_state

    _obs = last_obs[np.newaxis]  # (1 (dummy time), num_envs, obs_size)
    _done = last_done[np.newaxis]  # (1 (dummy time), num_envs)
    _last_action = last_action[np.newaxis]  # (1 (dummy time), num_envs)

    # (num_envs, hidden_size), (1, num_envs, num_actions)
    new_hs, q_vals = network.apply(
        variables={
            "params": train_state.params,
            "batch_stats": train_state.batch_stats,
        },
        hidden=hs,
        x=_obs,
        done=_done,
        last_action=_last_action,
        train=False,
        # not necessary apparently, since the network forward pass doesn't have any
        # rng-dependent operations.
        # rngs=network_forward_pass_rng,
    )
    assert isinstance(q_vals, jax.Array)
    q_vals = q_vals.squeeze(axis=0)  # (num_envs, num_actions) remove the time dim
    eps = jnp.full(test_num_envs, eps_test)
    new_action = jax.vmap(eps_greedy_exploration)(
        jax.random.split(action_selection_rng, test_num_envs), q_vals, eps
    )
    # huh, why is the reward dropped here?
    new_obs, new_env_state, _reward, new_done, info = test_env.step(
        test_env_step_rng, env_state, new_action, env_params
    )
    new_expl_state = ExplorationState(
        hs=new_hs,
        obs=new_obs,
        done=new_done,
        action=new_action,
        env_state=new_env_state,
    )
    return new_expl_state, info


@jit
def train_epoch(
    carry: Donate[tuple[CustomTrainState, ExplorationState]],
    epoch: jax.Array,
    *,
    env_base_rng: chex.PRNGKey,
    actor_base_rng: chex.PRNGKey,
    num_envs: Static[int],
    num_steps_per_env: Static[int],
    num_minibatches: Static[int],
    network: Static[RNNQNetwork],
    gamma: float,
    lambda_: float,
    env: Static[OptimisticResetVecEnvWrapper | BatchEnvWrapper],
    env_params: Static[EnvParams],
    eps_scheduler: Static[optax.Schedule],
    reward_scaling_coefficient: float,
    num_epochs: Static[int],
):
    """Collects transitions in the environment than performs multiple updates with that data.

    1. Collects `num_steps_per_update * num_envs` transitions from the environment
    2. Shuffles and reshape the data into minibatches
    3. Performs `num_minibatches` updates.
    """
    train_state, expl_state = carry
    # Keys for environment stepping and shuffling transitions from a base key + epoch
    env_base_rng = jax.random.fold_in(env_base_rng, epoch)
    env_base_rng, shuffle_transitions_key = jax.random.split(env_base_rng)

    # Keys for selecting actions
    actor_base_rng = jax.random.fold_in(actor_base_rng, epoch)

    # Collect `num_steps_per_env * num_envs` transitions
    expl_state, (transitions, infos) = jax.lax.scan(
        lambda expl_state, step: step_env(
            expl_state,
            step,
            action_selection_rng=actor_base_rng,
            network=network,
            train_state=train_state,
            eps_scheduler=eps_scheduler,
            env=env,
            env_params=env_params,
            num_envs=num_envs,
            env_step_rng=env_base_rng,
            reward_scaling_coefficient=reward_scaling_coefficient,
        ),
        init=expl_state,
        xs=jnp.arange(num_steps_per_env),  # None
        length=num_steps_per_env,
    )

    # TODO: Allow doing more than one update per sample.

    train_state, (loss, qvals) = jax.lax.scan(
        lambda train_state, epoch: _learn_epoch(
            train_state,
            epoch,
            transitions=transitions,
            rng=env_base_rng,
            num_minibatches=num_minibatches,
            network=network,
            gamma=gamma,
            lambda_=lambda_,
        ),
        train_state,
        xs=jnp.arange(num_epochs),
        length=num_epochs,
    )
    return (train_state, expl_state), (loss, qvals, infos)


@jit
def _learn_epoch(
    train_state: Donate[CustomTrainState],
    epoch: jax.Array,
    *,
    transitions: Transition,
    rng: chex.PRNGKey,
    num_minibatches: Static[int],
    network: Static[RNNQNetwork],
    gamma: float,
    lambda_: float,
):
    """Performs `num_minibatches` updates on the network.

    Args:
        train_state: The current state of the network.
        epoch: The current epoch.
        transitions: The transitions to use for the update.
    """
    shuffle_transitions_key = jax.random.fold_in(rng, epoch)

    # Shuffle and reshape into (minibatches, num_steps, num_envs/minibatches, ...)
    shuffled_transitions_minibatches = jax.tree_util.tree_map(
        lambda x: preprocess_transition(
            x, shuffle_rng=shuffle_transitions_key, num_minibatches=num_minibatches
        ),
        transitions,
    )
    # NOTE: This keep transitions within the same environment next to one another for the RNN
    # to be applied. I think this does backprop-through-time, but I'm not sure.

    # Perform `num_minibatches` updates
    train_state, (loss, qvals) = jax.lax.scan(
        lambda train_state, minibatch: update_network(
            train_state,
            minibatch,
            network=network,
            gamma=gamma,
            lambda_=lambda_,
        ),
        init=train_state,
        xs=shuffled_transitions_minibatches,
        length=num_minibatches,
    )
    assert isinstance(loss, jax.Array)
    assert isinstance(qvals, jax.Array)
    return train_state, (loss, qvals)


@jit
def update_network(
    train_state: Donate[CustomTrainState],
    minibatch: Transition,
    *,
    network: Static[RNNQNetwork],
    gamma: float,
    lambda_: float,
):
    # minibatch shape: num_steps, batch_size, ...
    # with batch_size = num_envs/num_minibatches

    # NOTE: `rng` isn't used here (at all!), removed.
    # train_state, rng = carry
    train_state = train_state

    # hs of oldest step (batch_size, hidden_size)
    hs = jax.tree.map(lambda x: x[0], minibatch.last_hs)
    agent_in = (
        minibatch.obs,
        minibatch.last_done,
        minibatch.last_action,
    )

    (loss, (updates, qvals)), grads = jax.value_and_grad(
        lambda params: loss_fn(
            params,
            network=network,
            train_state=train_state,
            hs=hs,
            agent_in=agent_in,
            minibatch=minibatch,
            gamma=gamma,
            lambda_=lambda_,
        ),
        has_aux=True,
    )(train_state.params)

    grads = jax.lax.pmean(grads, axis_name="batch")
    # todo: would we also need to sync the batch stats here?
    batch_stats = jax.lax.pmean(updates["batch_stats"], axis_name="batch")
    # TODO: this increases `train_state.step` by 1, but we also increase it manually elsewhere!
    # TODO: Idea: How about syncing (pmean) between devices on the same node after each update here,
    # and then syncing after each "epoch" between nodes? Would that make sense?
    train_state = train_state.apply_gradients(grads=grads)
    # todo: Incrementing `grad_steps` here seems unnecessary, since there's already a `step` in all
    # `TrainState` subclasses that gets incremented when calling `train_state.apply_gradients`.
    train_state = train_state.replace(
        # grad_steps=train_state.grad_steps + 1,
        batch_stats=batch_stats,
    )
    return train_state, (loss, qvals)


@jit
def loss_fn(
    params,
    network: Static[RNNQNetwork],
    train_state: CustomTrainState,
    hs: jax.Array,
    agent_in: tuple[jax.Array, ...],
    minibatch: Transition,
    gamma: float,
    lambda_: float,
):
    (_, q_vals), updates = partial(network.apply, train=True, mutable=["batch_stats"])(
        {"params": params, "batch_stats": train_state.batch_stats},
        hs,
        *agent_in,
    )  # (num_steps, batch_size, num_actions)

    # lambda returns are computed using NUM_STEPS as the horizon, and optimizing from t=0 to NUM_STEPS-1
    target_q_vals = jax.lax.stop_gradient(q_vals)
    last_q = target_q_vals[-1].max(axis=-1)
    target = _compute_targets(
        last_q,  # q_vals at t=NUM_STEPS-1
        target_q_vals[:-1],
        minibatch.reward[:-1],
        minibatch.done[:-1],
        gamma=gamma,
        lambda_=lambda_,
    ).reshape(-1)  # (num_steps-1*batch_size,)

    chosen_action_qvals = jnp.take_along_axis(
        q_vals,
        jnp.expand_dims(minibatch.action, axis=-1),
        axis=-1,
    ).squeeze(axis=-1)  # (num_steps, num_agents, batch_size,)
    chosen_action_qvals = chosen_action_qvals[:-1].reshape(-1)  # (num_steps-1*batch_size,)

    loss = 0.5 * jnp.square(chosen_action_qvals - target).mean()

    return loss, (updates, chosen_action_qvals)


@jit
def _compute_targets(
    last_q: jax.Array,
    q_vals: jax.Array,
    reward: jax.Array,
    done: jax.Array,
    gamma: float,
    lambda_: float,
):
    lambda_returns = reward[-1] + gamma * (1 - done[-1]) * last_q
    last_q = jnp.max(q_vals[-1], axis=-1)
    _, targets = jax.lax.scan(
        lambda _lambda_returns_and_last_q, _rew_qval_done: _get_target(
            _lambda_returns_and_last_q, _rew_qval_done, gamma=gamma, lambda_=lambda_
        ),
        (lambda_returns, last_q),
        jax.tree.map(lambda x: x[:-1], (reward, q_vals, done)),
        reverse=True,
    )
    targets = jnp.concatenate([targets, lambda_returns[np.newaxis]])
    return targets


@jit
def _get_target(
    lambda_returns_and_next_q: tuple[jax.Array, jax.Array],
    rew_q_done: tuple[jax.Array, jax.Array, jax.Array],
    *,
    gamma: float,
    lambda_: float,
):
    reward, q, done = rew_q_done
    lambda_returns, next_q = lambda_returns_and_next_q
    target_bootstrap = reward + gamma * (1 - done) * next_q
    delta = lambda_returns - next_q
    lambda_returns = target_bootstrap + gamma * lambda_ * delta
    lambda_returns = (1 - done) * lambda_returns + done * reward
    next_q = jnp.max(q, axis=-1)
    return (lambda_returns, next_q), lambda_returns


@jit
def preprocess_transition(x: jax.Array, shuffle_rng: jax.Array, num_minibatches: Static[int]):
    # x: (num_steps, num_envs, ...)
    # todo: Why do we only shuffle in terms of the environments? Shouldn't we shuffle within episodes also?
    x = jax.random.permutation(shuffle_rng, x, axis=1)  # shuffle the transitions
    return einops.rearrange(
        x,
        "num_steps (num_minibatches nenvs) ... -> num_minibatches num_steps nenvs ...",
        num_minibatches=num_minibatches,
    )


def get_action_and_q_values(
    hs: list[tuple[jax.Array, jax.Array]],
    obs: jax.Array,
    done: jax.Array,
    last_action: jax.Array,
    network: RNNQNetwork,
    train_state: CustomTrainState,
    eps_scheduler: optax.Schedule,
    num_envs: int,
    action_selection_rng: chex.PRNGKey,
):
    obs = obs[np.newaxis]  # (1 (dummy time), num_envs, obs_size)
    done = done[np.newaxis]  # (1 (dummy time), num_envs)
    last_action = last_action[np.newaxis]  # (1 (dummy time), num_envs)

    # (num_envs, hidden_size), (1, num_envs, num_actions)
    new_hs, q_vals = network.apply(
        {
            "params": train_state.params,
            "batch_stats": train_state.batch_stats,
        },
        hidden=hs,
        x=obs,
        done=done,
        last_action=last_action,
        train=False,
    )
    assert isinstance(q_vals, jax.Array)
    q_vals = q_vals.squeeze(axis=0)  # (num_envs, num_actions) remove the time dim

    # TODO: Instead of using this manually-created `n_updates` from the train_state, and having
    # to setup the scheduler with this divider, we could instead use the env steps as the
    #
    # optax.linear_schedule(
    #     config["EPS_START"],
    #     config["EPS_FINISH"],
    #     (config["EPS_DECAY"]) * num_updates_decay,
    # )
    # num_updates_decay = (int(config["TOTAL_TIMESTEPS_DECAY"])
    #     // config["NUM_STEPS"]
    #     // config["NUM_ENVS"]
    # )
    epsilon = eps_scheduler(train_state.timesteps)

    new_action = jax.vmap(eps_greedy_exploration)(
        jax.random.split(action_selection_rng, num_envs),
        q_vals,
        eps=jnp.full(num_envs, epsilon),
    )
    return new_action, q_vals, new_hs


@jit
def step_env(
    carry: ExplorationState,
    step: jax.Array,
    *,
    action_selection_rng: chex.PRNGKey,
    network: Static[RNNQNetwork],
    train_state: CustomTrainState,
    eps_scheduler: Static[optax.Schedule],
    env: Static[BatchEnvWrapper | OptimisticResetVecEnvWrapper],
    env_params: Static[EnvParams],
    num_envs: Static[int],
    env_step_rng: chex.PRNGKey,
    reward_scaling_coefficient: float = 1.0,
):
    exploration_state = carry
    last_hs, last_obs, last_done, last_action, env_state = exploration_state

    action_selection_rng = jax.random.fold_in(action_selection_rng, step)
    env_step_rng = jax.random.fold_in(env_step_rng, step)

    action, q_vals, new_hs = get_action_and_q_values(
        hs=last_hs,
        obs=last_obs,
        done=last_done,
        last_action=last_action,
        network=network,
        train_state=train_state,
        eps_scheduler=eps_scheduler,
        num_envs=num_envs,
        action_selection_rng=action_selection_rng,
    )

    new_obs, new_env_state, reward, new_done, info = env.step(
        env_step_rng, env_state, action, env_params
    )
    # todo: seems to be off by one? The reward at this transition is the reward for the next transition?
    transition = Transition(
        last_hs=last_hs,
        obs=last_obs,  # doesn't store the next observation, interesting.
        action=action,
        reward=reward_scaling_coefficient * reward,
        done=new_done,
        last_done=last_done,
        last_action=last_action,
        q_vals=q_vals,
    )
    new_expl_state = ExplorationState(new_hs, new_obs, new_done, action, new_env_state)
    return new_expl_state, (transition, info)


@jit
def create_agent(
    rng: chex.PRNGKey,
    env: Static[OptimisticResetVecEnvWrapper | BatchEnvWrapper],
    env_params: Static[EnvParams],
    max_grad_norm: Static[float],
    network: Static[RNNQNetwork],
    lr: Static[float | jax.Array | optax.Schedule],
):
    init_x = (  # (obs, dones, last_actions)
        jnp.zeros(
            (1, 1, *env.observation_space(env_params).shape)
        ),  # (time_step, batch_size, *obs_size)
        jnp.zeros((1, 1)),  # (time_step, batch size)
        jnp.zeros((1, 1)),  # (time_step, batch size)
    )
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


# epsilon-greedy exploration
def eps_greedy_exploration(rng: chex.PRNGKey, q_vals: jax.Array, eps: jax.Array):
    # a key for sampling random actions and one for picking
    rng_a, rng_e = jax.random.split(rng)
    greedy_actions = jnp.argmax(q_vals, axis=-1)
    chosed_actions = jnp.where(
        # pick the actions that should be random
        jax.random.uniform(rng_e, greedy_actions.shape) < eps,
        # sample random actions
        # todo: shouldn't this use the action space from the environment instead?
        jax.random.randint(rng_a, shape=greedy_actions.shape, minval=0, maxval=q_vals.shape[-1]),
        greedy_actions,
    )
    return chosed_actions


# Including this here to make this compatible with jaxmarl 0.0.4
# (seems like those functions were removed or moved to a different place?)


def save_params(params: dict, filename: str | os.PathLike) -> None:
    flattened_dict = flatten_dict(params, sep=",")
    save_file(flattened_dict, filename)  # type: ignore


def load_params(filename: str | os.PathLike) -> dict:
    flattened_dict = load_file(filename)
    return unflatten_dict(flattened_dict, sep=",")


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


def wandb_init(dist_env: SlurmDistributedEnv | None, config: Config, hydra_config: HydraConf):
    effective_num_envs = config["NUM_ENVS"] * jax.device_count()
    # steps per environment in each update
    effective_batch_size = effective_num_envs * config["NUM_STEPS"]

    print(f"Effective number of environments: {effective_num_envs}")
    print(f"Environment steps per 'epoch': {effective_batch_size}")
    save_dir = Path(config["SAVE_PATH"])

    if save_dir.exists():
        # TODO: Properly resume the wandb run that was initiated in the existing save_dir.
        name = save_dir.name
        id = save_dir.name
        group = save_dir.name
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
        entity=config["ENTITY"],
        project=config["PROJECT"],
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


if __name__ == "__main__":
    main()
