import contextlib
import dataclasses
import functools
import logging
import math
import operator
import os
import sys
import time
import warnings
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Concatenate

import chex
import einops
import hydra
import hydra_zen
import jax
import jax.experimental
import jax.experimental.multihost_utils
import jax.numpy as jnp
import numpy as np
import omegaconf
import rich
import rich.logging
import rich.pretty
import rich.syntax
import tqdm
import wandb
import yaml
from gymnax.environments.environment import Environment, EnvState, TEnvParams, TEnvState
from hydra_plugins.auto_schema import auto_schema_plugin
from jax.experimental.shard_map import shard_map
from jax.sharding import AxisType, PartitionSpec
from matplotlib import pyplot as plt
from omegaconf import OmegaConf
from wandb.sdk.wandb_run import Run

from scaling_pqn.baseline import (
    Baseline,
    CustomTrainState,
    Metrics,
    Results,
    RunnerState,
    Transition,
)
from scaling_pqn.config import Config
from scaling_pqn.craftax_wrappers import LogEnvState
from scaling_pqn.slurm_env import SlurmDistributedEnv
from scaling_pqn.utils import add_prefix, first_val, vmap_positionals
from scaling_pqn.visualizer import Visualizer
from scaling_pqn.wandb_logging import map_fn_and_log_to_wandb, wandb_init, wandb_log

logger = logging.getLogger(__name__)

# So that we can see how much memory we actually are using in wandb.
# TODO: Check the performance impact of this, and maybe only set this to False when using wandb.
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

SLURM_ENV = SlurmDistributedEnv.current()

omegaconf.OmegaConf.register_new_resolver("min", min, replace=True)
omegaconf.OmegaConf.register_new_resolver("not", lambda v: not bool(v), replace=True)
omegaconf.OmegaConf.register_new_resolver("max", max, replace=True)
omegaconf.OmegaConf.register_new_resolver("bool", bool, replace=True)

type NestedSequence[T] = Sequence[T | NestedSequence[T]]


# Trying to use this to cut down the time to jit the training function (current ~5 minutes)
# jax.config.update("jax_compilation_cache_dir", str((SCRATCH or Path("/tmp")) / "jax_cache"))
# jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
# jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
# jax.config.update(
#     "jax_persistent_cache_enable_xla_caches", "xla_gpu_per_fusion_autotune_cache_dir"
# )


# todo: Creates a .vscode folder with a settings.json file in it, even though there is a .vscode folder just one level up!
# todo: There's also a bug with the modification of the .gitignore file. Appends weirdly to it.
auto_schema_plugin.config = auto_schema_plugin.AutoSchemaPluginConfig(
    add_headers=True,  # temporary workaround for the bad vscode settings.json file location bug.
    schemas_dir=Path(__file__).parent / "configs" / ".schemas",
    # quiet=False,
    verbose=True,
    disable=True,
    # repo_root=Path(__file__).parent.parent, # todo: Add this or a param to control the vscode settings.json file location.
)


@hydra.main(version_base=None, config_path="./configs", config_name="config")
def main(dict_config: omegaconf.DictConfig):
    # save_path = Path(config["SAVE_PATH"])
    log_level = int(dict_config["log_level"])
    if SLURM_ENV and SLURM_ENV.num_tasks > 1:
        setup_logging(SLURM_ENV.global_rank, SLURM_ENV.num_tasks, log_level)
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
        _task_gpus = list(range(SLURM_ENV.gpus_per_task))
        jax.distributed.initialize(local_device_ids=_task_gpus)

    setup_logging(jax.process_index(), jax.process_count(), log_level)
    logger.info(f"{jax.devices()=}, {jax.local_devices()=}")

    # TODO: This is the config dict that should be logged to wandb.
    # Need to pass this to the `wandb.init` call(s) somehow.
    config_dict = OmegaConf.to_container(dict_config, resolve=True)
    assert isinstance(config_dict, dict)

    if jax.process_index() == 0:
        if SLURM_ENV:
            print("Distributed env:")
            rich.print(rich.syntax.Syntax(yaml.dump(dataclasses.asdict(SLURM_ENV)), lexer="yaml"))
        print("Config:")
        rich.print(rich.syntax.Syntax(yaml.dump(config_dict), lexer="yaml"))

    results = time_fn(run)(config_dict)

    jax.distributed.shutdown()
    # todo: return a metric for HPO plugins to work with? What about when using vmap?
    return results


def run(config_dict: dict) -> list[Results]:
    print("Starting.")
    config: Config = hydra_zen.instantiate(config_dict)

    # TODO: Test 512 envs x 2 gpus VS 1024 envs x 1gpu: make sure that it gives the same results.
    data_parallel_devices = config.data_parallel_devices

    if (
        config.NUM_SEEDS == 1
        and (_n_devices := jax.device_count()) > 1
        and data_parallel_devices == 0
    ):
        warnings.warn(
            UserWarning(
                f"NUM_SEEDS is set to 1, and there are {_n_devices} devices available. "
                f"Turning on data parallelism with {_n_devices} devices.\n"
                f"Please consider either:\n"
                f"  1) setting NUM_SEEDS to a multiple of {_n_devices} so that each device\n"
                f"     is used for at least one run, OR:\n"
                f"  2) setting `data_parallel_devices` to {_n_devices} to use all devices\n"
                f"     for a single data-parallel training run."
            )
        )
        config = dataclasses.replace(config, data_parallel_devices=_n_devices)

    assert config.NUM_SEEDS >= 1
    assert 1 <= config.data_parallel_devices <= jax.device_count(), config.data_parallel_devices
    assert jax.device_count() % config.data_parallel_devices == 0

    algo = config.instantiate_algo()

    # if config.NUM_SEEDS == 1:
    #     if config.data_parallel_devices == 1:
    #         return [single_run(algo, config, config_dict)]
    #     return [single_data_parallel_run_shard_map(algo, config, config_dict)]

    # # Multiple seeds to run.
    # if config.data_parallel_devices == 1:
    #     if jax.device_count() == 1:
    #         return run_multiple_seeds_vmap(algo, config, config_dict=config_dict)

    #     # Each run fits within one device.
    #     return run_multiple_seeds_in_grid(algo, config, config_dict=config_dict)

    # Each run needs multiple devices.
    return run_multiple_seeds_in_grid_shard_map(algo, config, config_dict=config_dict)


def single_run(algo: Baseline, config: Config, config_dict: dict):
    logger.info("Single run (one seed, one gpu).")
    # Base case: Simple, single-seed, single-device run:
    initial_state = algo.initial_state
    get_test_metrics = algo.get_test_metrics
    update_step = algo.update_step
    collect_transitions = algo.collect_transitions

    if config.jit:
        initial_state = jax.jit(initial_state)
        get_test_metrics = jax.jit(get_test_metrics)
        update_step = jax.jit(update_step, donate_argnames=("runner_state",))
        collect_transitions = jax.jit(
            algo.collect_transitions,
            static_argnames=("env", "env_params", "num_steps", "num_envs", "use_train_wrappers"),
        )

    test_seed = config.SEED + 123
    rng = jax.random.key(config.SEED)
    test_rng = jax.random.key(test_seed)

    wandb_run = wandb_init(
        config=config_dict | {"seed": config.SEED, "test_seed": test_seed},
        mode=config.WANDB_MODE,
    )

    # todo: Add checkpointing and resuming from a checkpoint.
    results = main_loop(
        algo=algo,
        collect_transitions=collect_transitions,
        config=config,
        initial_state=initial_state,
        get_test_metrics=get_test_metrics,
        update_step=update_step,
        wandb_run=wandb_run,
        rng=rng,
        test_rng=test_rng,
    )
    return results


def run_multiple_seeds_vmap(
    algo: Baseline, config: Config, config_dict: dict[str, Any]
) -> list[Results]:
    """Use jax.vmap to run multiple training runs in parallel, each with a different random seed.

    This uses one GPU.
    """
    # Base case: Simple, single-seed, single-device run:
    update_step = algo.update_step
    initial_state = algo.initial_state
    get_test_metrics = algo.get_test_metrics
    collect_transitions = algo.collect_transitions

    # Vmap to run multiple seeds in parallel.
    update_step = jax.vmap(update_step, in_axes=(0, None))
    initial_state = jax.vmap(initial_state, in_axes=(0,))
    get_test_metrics = jax.vmap(get_test_metrics, in_axes=(0, None))
    collect_transitions = vmap_positionals(collect_transitions, in_axes=(0, None))

    if config.jit:
        update_step = jax.jit(update_step, donate_argnums=0)
        initial_state = jax.jit(initial_state)
        get_test_metrics = jax.jit(get_test_metrics)
        collect_transitions = jax.jit(
            collect_transitions,
            static_argnames=("env", "num_steps", "num_envs", "use_train_wrappers"),
        )

    seeds = config.SEED + jnp.arange(config.NUM_SEEDS)
    test_seed = config.SEED + 123

    wandb_runs = [
        wandb_init(
            i=i,
            config=config_dict | {"seed": seed_i, "test_seed": test_seed},
            mode=config.WANDB_MODE,
        )
        for i, seed_i in enumerate(seeds)
    ]
    rngs = jax.vmap(jax.random.key)(seeds)
    # TODO: Vmap over the test rng as well?
    test_rng = jax.random.key(test_seed)

    stacked_results = main_loop(
        algo=algo,
        collect_transitions=collect_transitions,
        config=config,
        initial_state=initial_state,
        get_test_metrics=get_test_metrics,
        update_step=update_step,
        wandb_run=wandb_runs,
        rng=rngs,
        test_rng=test_rng,
    )
    return [jax.tree.map(operator.itemgetter(i), stacked_results) for i in range(config.NUM_SEEDS)]


def run_multiple_seeds_in_grid(algo: Baseline, config: Config, config_dict: dict) -> list[Results]:
    """Use jax.pmap + jax.vmap to run multiple training runs in parallel on each device.

    This uses all (local?) GPUs, where each GPU runs multiple training runs in parallel.
    """
    # For simplicity, assuming for now that this is being run as the only task that controls all gpus of a node.
    # TODO: Not sure if pmap would work in a multi-node setup.
    assert jax.process_index() == 0 and jax.process_count() == 1

    num_devices = jax.device_count()
    seeds_per_device = config.NUM_SEEDS // jax.device_count()
    assert seeds_per_device >= 1
    logger.info(f"Running multiple seeds in a {num_devices} x {seeds_per_device} grid.")
    assert config.data_parallel_devices == 1
    assert config.NUM_SEEDS % num_devices == 0, (
        f"Can't distribute seeds between gpus: {config.NUM_SEEDS=} is not divisible by {jax.device_count()=}"
    )

    # Vmap to run multiple seeds in parallel on each device
    update_step = jax.vmap(algo.update_step, in_axes=(0, None))
    initial_state = jax.vmap(algo.initial_state, in_axes=(0,))
    get_test_metrics = jax.vmap(algo.get_test_metrics, in_axes=(0, None))
    _collect_transitions = vmap_positionals(algo.collect_transitions, in_axes=(0, None))

    # Pmap to run on multiple devices
    update_step = jax.pmap(update_step, in_axes=(0, None), donate_argnums=0)
    initial_state = jax.pmap(initial_state, in_axes=(0,))
    get_test_metrics = jax.pmap(get_test_metrics, in_axes=(0, None))

    # collect_transitions = lambda _train_state, _rng, **kwargs: jax.pmap(
    #     functools.partial(collect_transitions, **kwargs), in_axes=(0, None)
    # )(_train_state, _rng)
    def collect_transitions(train_state, rng, **kwargs):
        return jax.pmap(
            lambda _train_state, _rng: _collect_transitions(_train_state, _rng, **kwargs),
            in_axes=(0, None),
        )(train_state, rng)

    if not config.jit:
        logger.warning(f"Ignoring {config.jit=} because jax.pmap already jits the functions.")

    seeds = (config.SEED + jnp.arange(config.NUM_SEEDS)).reshape((num_devices, seeds_per_device))
    # Use the same test seed for the evaluation across all runs.
    test_seed = config.SEED + 123
    logger.info(f"Seeds in each device: {seeds}")

    wandb_runs_grid = [
        [
            wandb_init(
                i=i,
                j=j,
                config=config_dict | {"seed": seed, "test_seed": test_seed},
                mode=config.WANDB_MODE,
            )
            for j, seed in enumerate(device_seeds)
        ]
        for i, device_seeds in enumerate(seeds)
    ]
    rngs = jax.vmap(jax.vmap(jax.random.key))(seeds)
    test_rng = jax.random.key(test_seed)
    stacked_results = main_loop(
        algo=algo,
        collect_transitions=collect_transitions,
        config=config,
        initial_state=initial_state,
        get_test_metrics=get_test_metrics,
        update_step=update_step,
        wandb_run=wandb_runs_grid,
        rng=rngs,
        test_rng=test_rng,
    )
    return [
        jax.tree.map(operator.itemgetter((i, j)), stacked_results)
        for i in range(num_devices)
        for j in range(seeds_per_device)
    ]


def single_data_parallel_run_shard_map(algo: Baseline, config: Config, config_dict: dict):
    mesh = jax.make_mesh((jax.device_count(),), ("batch",), axis_types=(AxisType.Explicit,))
    logger.info(f"Running a single seed across a mesh devices of size {mesh.shape}.")
    # divide the number of environments per device and re-wrap the environments? OR,
    # assume that the algo.config.NUM_ENVS is intended to be the number of environment
    # on each device, and then we would need to multiply stuff when logging things to wandb.
    # algo = algo.adapt_for_data_parallelism(data_parallel_devices=mesh.size)
    runner_state_partitionspec = RunnerState(
        train_state=PartitionSpec(),  # type: ignore
        memory_transitions=PartitionSpec(None, "batch"),  # type: ignore
        expl_state=PartitionSpec("batch"),  # type: ignore
        rng=PartitionSpec(),  # type: ignore
    )

    def initial_state(rng: jax.Array) -> RunnerState:
        def _initial_state_single_device(rng: jax.Array, env_rngs: jax.Array):
            assert env_rngs.shape == (1,)
            env_rng = env_rngs[0]
            state = algo.initial_state(rng, env_rng)  # use "full" algo here?
            assert isinstance(state, RunnerState)
            return state

        env_rngs = jax.vmap(jax.random.key)(jnp.arange(mesh.shape["batch"]))
        state = shard_map(
            _initial_state_single_device,
            # lambda _rng, _env_rng: algo.initial_state(_rng, _env_rng[0])
            mesh=mesh,
            in_specs=(PartitionSpec(), PartitionSpec("batch")),
            out_specs=runner_state_partitionspec,
            check_rep=False,  # todo: fix the issue that prevents this from being used.
        )(rng, env_rngs)
        return state

    def collect_transitions(
        train_state: CustomTrainState,
        rng: chex.PRNGKey,
        *,
        env: Environment[TEnvState, TEnvParams],
        env_params: TEnvParams,
        num_envs: int,
        num_steps: int,
        epsilon: float,
        use_train_wrappers: bool = True,
    ) -> tuple[Transition, EnvState, dict[str, jax.Array]]:
        rngs = jax.vmap(jax.random.fold_in, in_axes=(None, 0))(
            rng, jnp.arange(mesh.shape["batch"])
        )

        def _collect_transitions_single_device(_train_state: CustomTrainState, _rngs: jax.Array):
            assert _rngs.shape == (1,)
            _rng = _rngs[0]
            transitions, env_states, infos = algo.collect_transitions(
                _train_state,
                _rng,
                env=env,
                env_params=env_params,
                num_envs=num_envs,
                num_steps=num_steps,
                epsilon=epsilon,
                use_train_wrappers=use_train_wrappers,
            )
            return jax.lax.all_gather(
                (transitions, env_states, infos), axis_name="batch", axis=1, tiled=True
            )

        transitions, env_states, infos = shard_map(
            _collect_transitions_single_device,
            mesh=mesh,
            # same train state across devices, Different rng on each device.
            in_specs=(PartitionSpec(), PartitionSpec("batch")),
            # Same Transitions, env states, infos on all devices (concatenated).
            out_specs=(
                PartitionSpec(),
                PartitionSpec(),
                PartitionSpec(),
                # Alternatively (makes it possible to use `check_rep=True` below, but requires
                # explicit concat which I can't figure out how to do without getting an
                # "unbound axis 'batch'" error:
                # PartitionSpec(None, "batch"),
                # PartitionSpec(None, "batch"),
                # PartitionSpec(None, "batch"),
            ),
            check_rep=False,  # todo: Somehow add the gather below to fix this.
        )(train_state, rngs)

        # Concatenate along the batch axis.
        # TODO: Getting "unbound axis 'batch'"" error
        # transitions, env_states, infos = jax.lax.all_gather(
        #     (transitions, env_states, infos), axis_name="batch", axis=1, tiled=True
        # )
        return transitions, env_states, infos

    def get_test_metrics(train_state: CustomTrainState, rng: jax.Array) -> dict[str, jax.Array]:
        def _get_test_metrics_single_device(_train_state: CustomTrainState, _rng: jax.Array):
            assert _rng.shape == (1,)
            _rng = _rng[0]
            # Note: The pmean across the 'batch' axis is done inside get_test_metrics.
            return algo.get_test_metrics(_train_state, _rng)

        # _transitions, _env_states, infos = vmap_positionals(
        #     collect_transitions, in_axes=(None, 0)
        # )(
        #     train_state,
        #     test_rngs,
        #     env=algo.base_test_env,
        #     env_params=algo.base_test_env_params,
        #     num_envs=algo.config.TEST_NUM_ENVS,
        #     num_steps=algo.config.TEST_NUM_STEPS,
        #     epsilon=algo.config.EPS_TEST,
        #     use_train_wrappers=False,
        # )
        # return jax.lax.pmean(
        #     jax.tree.map(lambda v: jnp.mean(v, where=infos["returned_episode"]), infos),
        #     axis_name="batch",
        # )
        test_rngs = jax.vmap(jax.random.fold_in, in_axes=(None, 0))(
            rng, jnp.arange(mesh.shape["batch"])
        )
        test_metrics = shard_map(
            # Note: The pmean across the 'batch' axis is done inside get_test_metrics.
            _get_test_metrics_single_device,
            mesh=mesh,
            in_specs=(PartitionSpec(), PartitionSpec("batch")),
            out_specs=PartitionSpec(),
            check_rep=False,  # todo: fix the issue that prevents this being used.
        )(train_state, test_rngs)
        return test_metrics

    # get_test_metrics = shard_map(
    #     lambda train_state, rng: jax.vmap(algo.get_test_metrics, in_axes=(None, 0))(
    #         train_state,
    #         jax.vmap(jax.random.fold_in, in_axes=(None, 0))(rng, jnp.arange(mesh.shape["batch"])),
    #     ),
    #     mesh=mesh,
    #     in_specs=(PartitionSpec(), PartitionSpec("batch")),
    #     out_specs=PartitionSpec(),
    #     check_rep=False,
    # )
    update_step = shard_map(
        algo.update_step,
        mesh=mesh,
        in_specs=(runner_state_partitionspec, PartitionSpec()),
        # note: there's already a pmean in update_step across the batch axis for the train metrics.
        out_specs=(runner_state_partitionspec, PartitionSpec()),
        check_rep=False,  # todo: fix the issue that prevents this being used.
    )

    if config.jit:
        initial_state = jax.jit(initial_state)
        update_step = jax.jit(update_step, donate_argnums=0)
        collect_transitions = jax.jit(
            collect_transitions,
            static_argnames=("env", "env_params", "num_envs", "num_steps", "use_train_wrappers"),
        )
        get_test_metrics = jax.jit(get_test_metrics)

    seed = config.SEED
    test_seed = seed + 123

    rng = jax.random.key(seed)
    test_rng = jax.random.key(test_seed)

    wandb_run = wandb_init(
        config=(
            config_dict
            | {
                "seed": config.SEED,
                "test_seed": test_seed,
                "algo": (
                    config_dict["algo"]
                    | {  # Log the effective number of environments with data-parallelism turned on.
                        "NUM_ENVS": algo.config.NUM_ENVS * config.data_parallel_devices,
                        "TEST_NUM_ENVS": algo.config.TEST_NUM_ENVS * config.data_parallel_devices,
                    }
                ),
            }
        ),
        mode=config.WANDB_MODE,
    )
    with jax.sharding.use_mesh(mesh):
        results = main_loop(
            algo=algo,
            config=config,
            initial_state=initial_state,
            get_test_metrics=get_test_metrics,
            update_step=update_step,
            collect_transitions=collect_transitions,
            wandb_run=wandb_run,
            rng=rng,
            test_rng=test_rng,
        )
    return jax.device_put(results, jax.NamedSharding(mesh, PartitionSpec()))


def run_multiple_seeds_in_grid_shard_map(
    algo: Baseline, config: Config, config_dict: dict
) -> list[Results]:
    """Use jax.shard_map with a 2d grid to run multiple training runs in parallel where each run
    uses more potentially than one device.

    For example, if you have 4 GPUS and each run needs 2 gpus, you can execute 2 runs in parallel,
    each with a two gpus.

    This also supports stacking multiple seeds per "slice", but if you know you have enough VRAM
    for more than a single run at a time on a GPU, you should probably disable (or reduce) data
    parallelism to only run one seed per GPU, with no within-run communication between gpus.
    Hopefully that makes sense.

    For example, instead of (1/4, 1/4, 1/4, 1/4) x 4 seeds, it's better to use (1, 1, 1, 1) x 1
    """
    assert jax.device_count() % config.data_parallel_devices == 0, (
        f"Can't distribute {config.NUM_SEEDS=} runs with {config.data_parallel_devices=} devices each: "
        f"{jax.device_count()=} is not divisible by {config.data_parallel_devices}!"
    )
    # Need to run some kind of N x M grid of runs. Probably doable with shard_map.
    mesh = jax.make_mesh(
        (jax.device_count() // config.data_parallel_devices, config.data_parallel_devices),
        ("seed", "batch"),
        axis_types=(AxisType.Explicit, AxisType.Explicit),  # todo: not sure what impact this has.
    )
    logger.info(f"Running {config.NUM_SEEDS} seeds across a device mesh of size {mesh.shape}.")
    # divide the number of environments per device and re-wrap the environments? OR,
    # assume that the algo.config.NUM_ENVS is intended to be the number of environment
    # on each device, and then we would need to multiply stuff when logging things to wandb.
    # algo = algo.adapt_for_data_parallelism(data_parallel_devices=mesh.size)
    runner_state_partitionspec = RunnerState(
        train_state=PartitionSpec("seed"),  # type: ignore
        # TODO: Trying to avoid issues related to the timestep being sharded across devices.
        # train_state=CustomTrainState(
        #     params=PartitionSpec("seed"),  # type: ignore
        #     opt_state=PartitionSpec("seed"),  # type: ignore
        #     batch_stats=PartitionSpec("seed"),  # type: ignore
        #     step=PartitionSpec(),  # type: ignore
        #     timesteps=PartitionSpec(),  # type: ignore
        #     n_updates=PartitionSpec(),  # type: ignore
        #     grad_steps=PartitionSpec(),  # type: ignore
        #     # tricky:
        #     # ValueError: pytree structure error: different pytree metadata at key path
        #     #     shard_map out_specs.train_state
        #     # tx=None,  # type: ignore
        #     # apply_fn=None,  # type: ignore
        # ),
        memory_transitions=PartitionSpec("seed", None, "batch"),  # type: ignore
        expl_state=PartitionSpec("seed", "batch"),  # type: ignore
        rng=PartitionSpec("seed"),  # type: ignore
    )

    def initial_state(rngs: jax.Array) -> RunnerState:
        def _initial_state_single_device(rng: jax.Array, env_rngs: jax.Array):
            assert env_rngs.shape == (1,)
            env_rng = env_rngs[0]
            state = algo.initial_state(rng, env_rng)  # use "full" algo here?
            assert isinstance(state, RunnerState)
            return state

        def _initial_state(rngs: jax.Array):
            # For each key in `rng`, do jax.fold_in(key, i) for i in range(data_parallel_devices).
            env_rngs = jax.vmap(
                jax.vmap(jax.random.fold_in, in_axes=(None, 0)), in_axes=(0, None)
            )(rngs, jnp.arange(mesh.shape["batch"]))
            return shard_map(
                jax.vmap(_initial_state_single_device),
                # lambda _rng, _env_rng: algo.initial_state(_rng, _env_rng[0])
                mesh=mesh,
                in_specs=(PartitionSpec("seed"), PartitionSpec("seed", "batch")),
                out_specs=runner_state_partitionspec,
                check_rep=False,  # todo: fix the issue that prevents this from being used.
            )(rngs, env_rngs)

        return _initial_state(rngs)

    def collect_transitions(
        train_state: CustomTrainState,
        rng: chex.PRNGKey,  # actually a single key atm.
        *,
        env: Environment[TEnvState, TEnvParams],
        env_params: TEnvParams,
        num_envs: int,
        num_steps: int,
        epsilon: float,
        use_train_wrappers: bool = True,
    ) -> tuple[Transition, EnvState, dict[str, jax.Array]]:
        def _collect_transitions_single_device(_train_state: CustomTrainState, _rngs: jax.Array):
            assert _rngs.shape == (), _rngs.shape
            _rng = _rngs
            transitions, env_states, infos = algo.collect_transitions(
                _train_state,
                _rng,
                env=env,
                env_params=env_params,
                num_envs=num_envs,
                num_steps=num_steps,
                epsilon=epsilon,
                use_train_wrappers=use_train_wrappers,
            )
            return jax.lax.all_gather(
                (transitions, env_states, infos), axis_name="batch", axis=1, tiled=True
            )

        def _collect_transitions(rng: jax.Array):
            # For each key in `rng`, do jax.fold_in(key, i) for i in range(data_parallel_devices).
            # Get a 2d grid
            # Get a different seed for each device in the data-parallel axis.
            rngs = jax.vmap(jax.random.fold_in, in_axes=(None, 0))(
                rng, jnp.arange(mesh.shape["batch"])
            )
            rngs = jnp.expand_dims(rngs, 0).repeat(config.NUM_SEEDS, axis=0)

            return shard_map(
                jax.vmap(jax.vmap(_collect_transitions_single_device, in_axes=(None, 0))),
                mesh=mesh,
                # same train state across devices, Different rng on each device.
                in_specs=(PartitionSpec("seed"), PartitionSpec("seed", "batch")),
                # Same Transitions, env states, infos on all devices (concatenated).
                out_specs=(
                    PartitionSpec("seed"),
                    PartitionSpec("seed"),
                    PartitionSpec("seed"),
                    # Alternatively (makes it possible to use `check_rep=True` below, but requires
                    # explicit concat which I can't figure out how to do without getting an
                    # "unbound axis 'batch'" error:
                    # PartitionSpec(None, "batch"),
                    # PartitionSpec(None, "batch"),
                    # PartitionSpec(None, "batch"),
                ),
                check_rep=False,  # todo: Somehow add the gather below to fix this.
            )(train_state, rngs)

        # Concatenate along the batch axis.
        # TODO: Getting "unbound axis 'batch'"" error
        # transitions, env_states, infos = jax.lax.all_gather(
        #     (transitions, env_states, infos), axis_name="batch", axis=1, tiled=True
        # )
        # TODO: Use this and check_rep=True above!
        # jax.experimental.multihost_utils.process_allgather
        transitions, env_states, infos = _collect_transitions(rng)

        transitions, env_states, infos = jax.tree.map(
            lambda v: einops.rearrange(v, "seed 1 num_envs ... -> seed num_envs ..."),
            (transitions, env_states, infos),
        )
        return transitions, env_states, infos

    def get_test_metrics(train_state: CustomTrainState, rng: jax.Array) -> dict[str, jax.Array]:
        def _get_test_metrics_single_device(_train_state: CustomTrainState, _rng: jax.Array):
            assert _rng.shape == (), _rng.shape
            # _rng = _rng[0]
            # Note: The pmean across the 'batch' axis is done inside get_test_metrics.
            return algo.get_test_metrics(_train_state, _rng)

        def _get_test_metrics(rng: jax.Array):
            # Get a different seed for each device in the data-parallel axis.
            rngs = jax.vmap(jax.random.fold_in, in_axes=(None, 0))(
                rng, jnp.arange(mesh.shape["batch"])
            )
            rngs = jnp.expand_dims(rngs, 0).repeat(config.NUM_SEEDS, axis=0)

            # assert False, (jax.tree_map(jax.typeof, train_state.params), jax.typeof(test_rngs))
            return shard_map(
                # Note: The pmean across the 'batch' axis is done inside get_test_metrics.
                jax.vmap(jax.vmap(_get_test_metrics_single_device, in_axes=(None, 0))),
                mesh=mesh,
                # TODO: Could specify a fancier in_specs and in_axes for vmap here since we have
                # the train_state (and its static attributes!)
                # using dataclasses.replace!
                in_specs=(PartitionSpec("seed"), PartitionSpec("seed", "batch")),
                out_specs=PartitionSpec("seed"),
                check_rep=False,  # todo: fix the issue that prevents this being used.
            )(train_state, rngs)

        metrics = _get_test_metrics(rng)
        # FIXME: extra unused dimension introduced by vmap?
        metrics = rearrange(metrics, "seeds 1 ... -> seeds ...")
        return metrics

    update_step = shard_map(
        jax.vmap(algo.update_step, in_axes=(0, None)),
        mesh=mesh,
        in_specs=(runner_state_partitionspec, PartitionSpec()),
        # note: there's already a pmean in update_step across the batch axis for the train metrics.
        out_specs=(runner_state_partitionspec, PartitionSpec("seed")),
        check_rep=False,  # todo: fix the issue that prevents this being used.
    )

    if config.jit:
        initial_state = jax.jit(initial_state)
        update_step = jax.jit(update_step, donate_argnums=0)
        collect_transitions = jax.jit(
            collect_transitions,
            static_argnames=("env", "env_params", "num_envs", "num_steps", "use_train_wrappers"),
        )
        get_test_metrics = jax.jit(get_test_metrics)

    # TODO: If `config.SEED` is already a list, use it directly instead?
    seeds = config.SEED + jnp.arange(config.NUM_SEEDS)
    # TODO: Vary the test rng as well?
    test_seed = config.SEED + 123
    rngs = jax.vmap(jax.random.key)(seeds)
    test_rng = jax.random.key(test_seed)

    # note: doesn't work with devices on a different node apparently.
    # with jax.sharding.use_mesh(mesh):
    #     jax.debug.visualize_array_sharding(
    #         jax.device_put(rngs, jax.NamedSharding(mesh, PartitionSpec("seed")))
    #     )

    wandb_runs = [
        wandb_init(
            i=i,
            # j=j,
            config=config_dict
            | {
                "seed": seed,
                "test_seed": test_seed,
                "algo": (
                    config_dict["algo"]
                    | {  # Log the effective number of environments with data-parallelism turned on.
                        "NUM_ENVS": algo.config.NUM_ENVS * config.data_parallel_devices,
                        "TEST_NUM_ENVS": algo.config.TEST_NUM_ENVS * config.data_parallel_devices,
                    }
                ),
            },
            mode=config.WANDB_MODE,
        )
        # for j, seed in enumerate(device_seeds)
        for i, seed in enumerate(seeds)
    ]

    with jax.sharding.use_mesh(mesh):
        results = main_loop(
            algo=algo,
            config=config,
            initial_state=initial_state,
            get_test_metrics=get_test_metrics,
            update_step=update_step,
            collect_transitions=collect_transitions,
            wandb_run=wandb_runs,
            rng=rngs,
            test_rng=test_rng,
        )
    #
    return jax.device_put(results, jax.NamedSharding(mesh, PartitionSpec()))


def main_loop[**P](
    algo: Baseline,
    config: Config,
    initial_state: Callable[[jax.Array], RunnerState],
    get_test_metrics: Callable[[CustomTrainState, jax.Array], dict[str, jax.Array]],
    update_step: Callable[
        [RunnerState, jax.Array], tuple[RunnerState, dict[str, jax.Array] | Metrics]
    ],
    collect_transitions: Callable[
        Concatenate[CustomTrainState, chex.PRNGKey, P],
        tuple[Transition, LogEnvState | EnvState, dict[str, jax.Array]],
    ],
    wandb_run: Run | NestedSequence[Run],
    rng: jax.Array,
    test_rng: jax.Array,
) -> Results:
    # todo: Add a log_dir argument, or use the wandb_run.dir ?
    base_log_dir = Path(f"logs/{os.environ['SLURM_JOB_ID']}")

    def get_log_dir(grid_pos: tuple[int, ...]) -> Path:
        # Also works fine with empty grid_pos: gives the base log dir.
        suffix = "_".join(map(str, grid_pos))
        return base_log_dir / suffix

    runner_state = time_fn(initial_state)(rng)
    assert isinstance(runner_state, RunnerState)
    logger.info(
        "Initial runner state: %s", rich.pretty.pretty_repr(jax.tree.map(jax.typeof, runner_state))
    )

    current_timestep = int(first_val(runner_state.train_state.timesteps))

    # Log at least every after each 5 % of the total number of updates
    # note, here `data_parallel_devices` is actually assumed to be 1.
    steps_per_iter = algo.config.NUM_ENVS * algo.config.NUM_STEPS * config.data_parallel_devices
    current_iteration = current_timestep // steps_per_iter  # todo: +1 when resuming?
    total_iterations = int(algo.config.TOTAL_TIMESTEPS) // steps_per_iter
    remaining_iterations = (int(algo.config.TOTAL_TIMESTEPS) - current_timestep) // steps_per_iter
    logger.info(f"Total number of iterations left to do: {remaining_iterations}")

    log_interval = min(math.ceil(0.01 * remaining_iterations), 100)
    test_interval = min(math.ceil(0.05 * remaining_iterations), 1000)
    logger.info(
        f"Will log train metrics every {log_interval} iterations ({log_interval * steps_per_iter} env steps)."
    )
    logger.info(
        f"Will evaluate and log test metrics every {test_interval} iterations ({test_interval * steps_per_iter} env steps)."
    )

    test_metrics = get_test_metrics(runner_state.train_state, test_rng)
    logger.debug(
        "test metrics: %s", rich.pretty.pretty_repr(jax.tree.map(jax.typeof, test_metrics))
    )

    logger.info(
        "Initial test metrics: %s",
        jax.experimental.multihost_utils.process_allgather(
            test_metrics["returned_episode_returns"]
        ),
    )
    wandb_log(wandb_run, add_prefix("test/", test_metrics), step=current_timestep)

    def make_and_log_gif(runner_state: RunnerState):
        transitions, env_states, _infos = collect_transitions(
            runner_state.train_state,  # train_state=
            test_rng,  # TODO: Issue when running this in a grid with pmap
            # 0.0,  # epsilon=
            # env,  # env=
            env=algo.base_test_env,
            env_params=algo.base_test_env_params,
            num_steps=algo.config.NUM_STEPS,
            num_envs=max(1, 4 // config.data_parallel_devices),
            epsilon=0.0,
            use_train_wrappers=False,
            # env_params,  # env_params=
            # num_steps,  # num_steps=
            # False,  # train=
        )
        assert isinstance(transitions, Transition)
        log_gif(
            algo.env,
            algo.env_params,
            env_states=env_states,
            rewards=transitions.reward,
            wandb_run=wandb_run,
            runner_state=runner_state,
            current_timestep=runner_state.train_state.timesteps,
            get_log_dir=get_log_dir,
        )

    train_metrics = None
    make_and_log_gif(runner_state)

    for step in tqdm.tqdm(
        range(current_iteration, total_iterations),
        initial=current_iteration,
        total=total_iterations,
        disable=not (jax.process_index() == 0 and sys.stdout.isatty()),
        unit_scale=steps_per_iter,
        unit="Environment steps",
        desc=(
            "Training..."
            if config.NUM_SEEDS == 1
            else f"Training ({config.NUM_SEEDS} seeds in parallel)"
        ),
    ):
        start = time.time()
        runner_state, train_metrics = time_fn(update_step, f"Step {step}")(
            runner_state, jnp.asarray(step)
        )
        runner_state = jax.block_until_ready(runner_state)
        assert isinstance(runner_state, RunnerState)
        dt = time.time() - start
        current_timestep = first_val(runner_state.train_state.timesteps)
        wandb_log(
            wandb_run,
            {"train/steps_per_second": steps_per_iter / dt},
            step=current_timestep,
            unstack=False,
        )
        assert isinstance(runner_state, RunnerState)  # jax.pmap doesn't preserve types :(

        if step % log_interval == 0:
            wandb_log(wandb_run, add_prefix("train/", train_metrics), step=current_timestep)

        if step % test_interval == 0:
            start = time.time()
            test_metrics = get_test_metrics(runner_state.train_state, test_rng)
            test_metrics = jax.block_until_ready(test_metrics)
            dt = time.time() - start
            test_steps = (
                algo.config.TEST_NUM_ENVS
                * algo.config.TEST_NUM_STEPS
                * config.data_parallel_devices
            )
            wandb_log(
                wandb_run,
                {"test/steps_per_second": test_steps / dt},
                step=current_timestep,
                unstack=False,
            )
            logger.info(
                "Test metrics at step %s: %s",
                step,
                jax.experimental.multihost_utils.process_allgather(
                    test_metrics["returned_episode_returns"]
                ),
            )
            wandb_log(wandb_run, add_prefix("test/", test_metrics), step=current_timestep)
    make_and_log_gif(runner_state)

    assert train_metrics is not None

    test_metrics = get_test_metrics(runner_state.train_state, test_rng)
    logger.info("Final test metrics: %s", test_metrics["returned_episode_returns"])

    wandb_log(
        wandb_run,
        jax.device_get(add_prefix("test/", test_metrics)),
        step=runner_state.train_state.timesteps,
    )
    return Results(
        runner_state=runner_state, test_metrics=test_metrics, train_metrics=train_metrics
    )


# todo: Try to run this as a callback with vmap, just once, without getting too deep into that rabbit hole.
def log_gif(
    env: Environment[TEnvState, TEnvParams],
    env_params: TEnvParams,
    env_states: TEnvState,
    rewards: jax.Array,
    wandb_run: Run | NestedSequence[Run],
    runner_state: RunnerState,
    current_timestep: int | jax.Array,
    get_log_dir: Callable[[tuple[int, ...]], Path],
    wandb_log_key: str = "train",
):
    assert isinstance(runner_state.train_state.timesteps, jax.Array)
    # env_states: [num_steps, num_envs, ...]
    current_timestep = int(first_val(current_timestep))

    if isinstance(env_states, LogEnvState):
        env_states = env_states.env_state
    else:
        assert isinstance(env_states, EnvState)

    # AttributeError: 'EnvState' object has no attribute 'map'
    # def write_gif(
    #     grid_pos: tuple[int, ...], frames: jax.Array, env_states: EnvState, rewards: jax.Array
    # ) -> Path:

    def make_gif(grid_pos: tuple[int, ...], env_states: EnvState, rewards: jax.Array):
        # Rearrange to have the 'batch' dimension first.
        env_states, rewards = jax.tree.map(
            lambda v: einops.rearrange(v, "t b ... -> b t ..."), (env_states, rewards)
        )
        gif_path = get_log_dir(grid_pos) / f"step_{current_timestep}.gif"
        # need to use the unwrapped, base env for this since it uses singledispatch.
        vis = Visualizer(env, env_params, state_seq_arg=env_states, reward_seq_arg=rewards)
        gif_path.parent.mkdir(exist_ok=True, parents=True)
        with contextlib.redirect_stderr(None):  # silence "missing ffmpeg, using imageio" warning
            vis.animate(save_fname=str(gif_path))
        plt.close(vis.fig)
        logger.info("Saving gif to %s", gif_path)

        if vis.prerendered_frames:
            # We have all frames for all envs of images in one shot with jax and vmap
            video = wandb.Video(np.asarray(vis.prerendered_frames), fps=10)
        else:
            # Get all frames for all envs of images in one shot with jax and vmap
            video = wandb.Video(str(gif_path), format="gif")
        # Create the gif with the frames from only one env for now.
        # TODO: is it better to log it as a video or as a gif? What's more efficient?
        return {
            f"{wandb_log_key}/gif": wandb.Image(str(gif_path)),
            f"{wandb_log_key}/video": video,
        }

    map_fn_and_log_to_wandb(
        wandb_run,
        current_timestep,
        make_gif,
        env_states=env_states,
        rewards=rewards,
    )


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


def rearrange[T](v: T, pattern: str) -> T:
    """einops.rearrange applicable to pytrees (as well as tensors)."""
    return jax.tree.map(functools.partial(einops.rearrange, pattern=pattern), v)


def time_fn[**P, OutT](fn: Callable[P, OutT], desc: str = ""):
    desc = desc or fn.__name__

    @functools.wraps(fn)
    def _wrapped(*args: P.args, **kwargs: P.kwargs) -> OutT:
        t0 = time.time()
        out = fn(*args, **kwargs)
        out = jax.block_until_ready(out)
        logger.debug(f"`{desc}` took {time.time() - t0} seconds to run.")
        return out

    return _wrapped


if __name__ == "__main__":
    main()
