import contextlib
import copy
import dataclasses
import functools
import logging
import math
import operator
import os
import sys
import time
import warnings
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Concatenate

import chex
import einops
import hydra
import hydra_zen
import jax
import jax.numpy as jnp
import numpy as np
import omegaconf
import rich
import rich.logging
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
from scaling_pqn.utils import vmap_positionals
from scaling_pqn.visualizer import Visualizer

logger = logging.getLogger(__name__)

# So that we can see how much memory we actually are using in wandb.
# TODO: Check the performance impact of this, and maybe only set this to False when using wandb.
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

SLURM_ENV = SlurmDistributedEnv.current()

omegaconf.OmegaConf.register_new_resolver("min", min, replace=True)
omegaconf.OmegaConf.register_new_resolver("not", lambda v: not bool(v), replace=True)
omegaconf.OmegaConf.register_new_resolver("max", max, replace=True)
omegaconf.OmegaConf.register_new_resolver("bool", bool, replace=True)

WandbRuns = Run | Sequence["WandbRuns"]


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
    assert 1 <= config.data_parallel_devices <= jax.device_count()
    assert jax.device_count() % config.data_parallel_devices == 0

    algo = config.instantiate_algo()

    if config.NUM_SEEDS == 1:
        if config.data_parallel_devices == 1:
            return [single_run(algo, config, config_dict)]
        return [single_data_parallel_run_shard_map(algo, config, config_dict)]

    # Multiple seeds to run.
    if config.data_parallel_devices == 1:
        if jax.device_count() == 1:
            return run_multiple_seeds_vmap(algo, config, config_dict=config_dict)

        # Each run fits within one device.
        return run_multiple_seeds_in_grid(algo, config, config_dict=config_dict)

    # Each run needs multiple devices.
    return run_multiple_seeds_in_grid_shard_map(algo, config)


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
    # Base case: Simple, single-seed, single-device run:
    update_step = algo.update_step
    initial_state = algo.initial_state
    get_test_metrics = algo.get_test_metrics
    collect_transitions = algo.collect_transitions

    # Vmap to run multiple seeds in parallel on each device
    update_step = jax.vmap(update_step, in_axes=(0, None))
    initial_state = jax.vmap(initial_state, in_axes=(0,))
    get_test_metrics = jax.vmap(get_test_metrics, in_axes=(0, None))
    collect_transitions = vmap_positionals(algo.collect_transitions, in_axes=(0, None))

    # Pmap to run on multiple devices
    update_step = jax.pmap(update_step, in_axes=(0, None), donate_argnums=0)
    initial_state = jax.pmap(initial_state, in_axes=(0,))
    get_test_metrics = jax.pmap(get_test_metrics, in_axes=(0, None))
    collect_transitions = jax.pmap(collect_transitions, in_axes=(0, None))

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
    # TODO: Use this as the out_axes or in_axes when the runner_state is concerned.
    runner_state_vmap_axes = RunnerState(  # noqa
        train_state=None,  # type: ignore
        # TODO: Match these two with the actual "num_envs" axis!
        memory_transitions=1,  # type: ignore (num_envs dim)
        expl_state=0,  # type: ignore
        # test_metrics=test_metrics,
        rng=0,  # type: ignore
    )

    def initial_state(rng: jax.Array) -> RunnerState:
        def _initial_state(rng, env_rngs):
            state = jax.vmap(
                algo.initial_state,
                in_axes=(None, 0),
                out_axes=runner_state_vmap_axes,
            )(rng, env_rngs)
            assert isinstance(state, RunnerState)
            state = dataclasses.replace(
                state,
                memory_transitions=jax.tree.map(
                    lambda v: einops.rearrange(v, "t 1 num_envs ... -> t num_envs ..."),
                    state.memory_transitions,
                ),
                expl_state=jax.tree.map(
                    lambda v: einops.rearrange(v, "1 num_envs ... -> num_envs ..."),
                    state.expl_state,
                ),
            )
            return state

        # assert False, jax.typeof(algo.initial_state(rng, rng).memory_transitions.reward)
        env_rngs = jax.vmap(jax.random.fold_in, in_axes=(None, 0))(
            rng, jnp.arange(mesh.shape["batch"])
        )
        state = shard_map(
            _initial_state,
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
        num_envs: int = 1,
        num_steps: int = 200,
        epsilon: float = 0.0,
        use_train_wrappers: bool = True,
    ) -> tuple[Transition, EnvState, dict[str, jax.Array]]:
        rngs = jax.vmap(jax.random.fold_in, in_axes=(None, 0))(
            rng, jnp.arange(mesh.shape["batch"])
        )
        # rngs = jax.device_put(rngs, jax.NamedSharding(mesh, PartitionSpec("batch")))

        def _collect_and_concat(_train_state, _rngs):
            transitions, env_states, infos = vmap_positionals(
                algo.collect_transitions,
                # in_axes=(0, 0),
                in_axes=(None, 0),  # todo: train-state shouldn't be vmapped over.
                out_axes=(1, 1, 1),
            )(
                _train_state,
                _rngs,
                env=env,
                env_params=env_params,
                num_envs=num_envs,
                num_steps=num_steps,
                epsilon=epsilon,
                use_train_wrappers=use_train_wrappers,
            )
            # t 1 num_envs -> t 1 batch*num_envs
            transitions, env_states, infos = jax.lax.all_gather(
                (transitions, env_states, infos), axis_name="batch", axis=2, tiled=True
            )
            # t 1 batch*num_envs -> t batch*num_envs
            transitions, env_states, infos = jax.tree_map(
                lambda v: einops.rearrange(v, "t 1 batch_num_envs ... -> t batch_num_envs ..."),
                (transitions, env_states, infos),
            )
            # print(f"{jax.tree.map(jax.typeof, transitions)=}")
            # print(f"{jax.tree.map(jax.typeof, env_states)=}")
            # print(f"{jax.tree.map(jax.typeof, infos)=}")
            return transitions, env_states, infos

        transitions, env_states, infos = shard_map(
            lambda train_state, rngs: _collect_and_concat(
                train_state,
                rngs,
                # env=env,
                # env_params=env_params,
                # num_envs=num_envs,
                # num_steps=num_steps,
                # epsilon=epsilon,
                # use_train_wrappers=use_train_wrappers,
            ),
            mesh=mesh,
            # same train state across devices, Different rng on each device.
            in_specs=(PartitionSpec(), PartitionSpec("batch")),
            # Same Transitions, env states, infos on all devices (concatenated).
            out_specs=(PartitionSpec(), PartitionSpec(), PartitionSpec()),
            check_rep=False,  # todo: fix the issue that prevents this from being used.
        )(train_state, rngs)

        # Concatenate along the batch axis.
        # NOTE: Might be inefficient to transfer buffers between devices.
        # Couldn't we keep the output sharded and do `jax.device_get` only as needed?
        # transitions, env_states, infos = jax.tree.map(
        #     lambda v: einops.rearrange(v, "t num_envs ... -> num_envs t ..."),
        #     (transitions, env_states, infos),
        # )

        return transitions, env_states, infos

    def get_test_metrics(train_state: CustomTrainState, rng: jax.Array) -> dict[str, jax.Array]:
        test_rngs = jax.vmap(jax.random.fold_in, in_axes=(None, 0))(
            rng, jnp.arange(mesh.shape["batch"])
        )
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
        # metrics = jax.lax.pmean(
        #     jnp.mean(infos, where=infos["returned_episode"]), axis_name="batch"
        # )
        # return metrics

        # train_state = flax.jax_utils.replicate(train_state, devices=mesh.devices)

        test_metrics = shard_map(
            # Note: The pmean across the 'batch' axis is done inside get_test_metrics.
            jax.vmap(algo.get_test_metrics, in_axes=(None, 0)),
            mesh=mesh,
            in_specs=(PartitionSpec(), PartitionSpec("batch")),
            out_specs=PartitionSpec(),
            check_rep=False,  # todo: fix the issue that prevents this being used.
        )(train_state, test_rngs)
        return test_metrics

    def update_step(
        runner_state: RunnerState, step: jax.Array
    ) -> tuple[RunnerState, dict[str, jax.Array]]:
        def _update_step(
            runner_state: RunnerState, step: jax.Array
        ) -> tuple[RunnerState, dict[str, jax.Array] | Metrics]:
            runner_state, metrics = jax.vmap(
                algo.update_step,
                # Trying to be more precise about the vmapping of the runner_state.
                in_axes=(runner_state_vmap_axes, None),
                out_axes=(runner_state_vmap_axes, 0),
                # axis_name="batch",
            )(runner_state, step)

            # runner_state, metrics = algo.update_step(
            #     runner_state,
            #     step,
            # )
            assert False, jax.typeof(runner_state.train_state.params["BatchRenorm_0"]["bias"])
            runner_state = dataclasses.replace(
                runner_state,
                train_state=jax.device_put_replicated(runner_state.train_state, mesh.devices),
            )
            return runner_state, metrics

        runner_state, train_metrics = shard_map(
            _update_step,
            mesh=mesh,
            in_specs=(runner_state_partitionspec, PartitionSpec()),
            # note: there's already a pmean in update_step across the batch axis for the train metrics.
            out_specs=(
                runner_state_partitionspec,
                PartitionSpec(),
            ),
            check_rep=False,  # todo: fix the issue that prevents this being used.
        )(runner_state, step)
        # train_metrics = jax.lax.pmean(dp_train_metrics, axis_name="batch")
        # todo: Need to double-check that the `runner_state.train_state` is identical across devices!
        # runner_state = dataclasses.replace(
        #     runner_state,
        #     train_state=jax.device_put_replicated(runner_state.train_state, devices=mesh.devices),
        # )
        return runner_state, train_metrics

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
                "algo": config_dict["algo"]
                | {  # Log the effective number of environments with data-parallelism turned on.
                    "NUM_ENVS": algo.config.NUM_ENVS * config.data_parallel_devices,
                    "TEST_NUM_ENVS": algo.config.TEST_NUM_ENVS * config.data_parallel_devices,
                },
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
    return jax.device_get(results)


def wandb_init[**P, OutT](
    _fn: Callable[P, OutT] = wandb.init,
    /,
    i: int | None = None,
    j: int | None = None,
    extra_config: dict[str, Any] | None = None,
    *args: P.args,
    **kwargs: P.kwargs,
) -> OutT:
    kwargs = dict(copy.deepcopy(kwargs))  # type: ignore
    config: dict[str, Any] = kwargs.pop("config", {})  # type: ignore
    if "SLURM_JOB_ID" in os.environ:
        name = kwargs.get("name", os.environ["SLURM_JOB_ID"])
        assert isinstance(name, str)
        name_with_suffixes = (
            name + (f"_{i}" if i is not None else "") + (f"_{j}" if j is not None else "")
        )
        kwargs["name"] = name_with_suffixes
        kwargs["group"] = os.environ["SLURM_JOB_ID"]
        config.update({k: v for k, v in os.environ.items() if k.startswith("SLURM")})
    if jax.process_index() != 0:
        kwargs["mode"] = "disabled"
    config.update(extra_config or {})
    kwargs["reinit"] = "create_new"
    # entity=config.ENTITY if config.ENTITY else None,
    # project=config.PROJECT if config.PROJECT else None,
    return _fn(*args, **kwargs, config=config | (extra_config or {}))  # type: ignore


def run_multiple_seeds_in_grid_shard_map(algo: Baseline, config: Config) -> list[Results]:
    """Use jax.shard_map (+ jax.vmap?) to run multiple training runs in parallel on each device.

    This uses all GPUs, where each GPU runs multiple training runs in parallel.
    """
    assert jax.device_count() % config.data_parallel_devices == 0, (
        f"Can't distribute {config.NUM_SEEDS=} runs with {config.data_parallel_devices=} devices each: "
        f"{jax.device_count()=} is not divisible by {config.data_parallel_devices}!"
    )
    # Need to run some kind of N x M grid of runs. Probably doable with shard_map.
    _mesh = jax.make_mesh(
        (jax.device_count() // config.data_parallel_devices, config.data_parallel_devices),
        ("seed", "batch"),
        axis_types=(AxisType.Explicit, AxisType.Explicit),  # todo: not sure what impact this has.
    )
    raise NotImplementedError("TODO")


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
    wandb_run: Run | WandbRuns,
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
    current_timestep = int(_first_val(runner_state.train_state.timesteps))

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
    logger.debug("Initial test metrics: %s", test_metrics["returned_episode_returns"])
    wandb_log(
        wandb_run,
        jax.device_get(add_prefix("test/", test_metrics)),
        step=current_timestep,
    )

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
        current_timestep = _first_val(runner_state.train_state.timesteps)
        wandb_log(
            wandb_run,
            {"train/steps_per_second": steps_per_iter / dt},
            step=current_timestep,
            unstack=False,
        )
        assert isinstance(runner_state, RunnerState)  # jax.pmap doesn't preserve types :(

        if step % log_interval == 0:
            wandb_log(
                wandb_run,
                jax.device_get(add_prefix("train/", train_metrics)),
                step=runner_state.train_state.timesteps,
            )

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
                "Test metrics at step %s: %s", step, test_metrics["returned_episode_returns"]
            )
            wandb_log(
                wandb_run,
                jax.device_get(add_prefix("test/", test_metrics)),
                step=current_timestep,
            )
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
    wandb_run: WandbRuns,
    runner_state: RunnerState,
    current_timestep: int | jax.Array,
    get_log_dir: Callable[[tuple[int, ...]], Path],
    wandb_log_key: str = "train",
):
    assert isinstance(runner_state.train_state.timesteps, jax.Array)
    # env_states: [num_steps, num_envs, ...]
    current_timestep = int(_first_val(current_timestep))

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
            video = wandb.Video(str(gif_path), fps=10, format="gif")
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


def slice_obj[V](obj: V, index: int | slice | tuple[int, ...]) -> V:
    return jax.tree.map(operator.itemgetter(index), obj)


def _first_val(v: int | jax.Array):
    if not isinstance(v, jax.Array):
        return v
    if v.ndim == 0:
        return v.item()
    return v.flatten()[0].item()


def wandb_log(
    wandb_run: Run | WandbRuns,
    metrics: Any,
    step: int | jax.Array,
    unstack: bool = True,
):
    """Log metrics to wandb.

    Doesn't work under jax.jit (intentionally so).
    """
    # TODO: Do we have to at least unpack things the same way (run same jax ops)
    # in all processes to avoid potential deadlocks?

    # Assume it's the same timestep for all runs, otherwise things might be tricky.
    step = _first_val(step)
    assert isinstance(step, int)

    if not isinstance(wandb_run, Sequence):
        # Base case: single run, single metric.
        logger.debug("Logging to wandb run %s: metrics=%s step=%s", wandb_run.name, metrics, step)
        wandb_run.log(metrics, step=step)
    else:
        for i, wandb_run in enumerate(wandb_run):
            if unstack:
                metrics_i = jax.tree.map(operator.itemgetter(i), metrics)
            else:
                # log the same metric in all runs.
                metrics_i = metrics
            # Recurse
            wandb_log(wandb_run, metrics_i, step, unstack=unstack)


def map_fn_and_log_to_wandb[**P](
    wandb_run: WandbRuns,
    step: jax.Array | int,
    fn: Callable[Concatenate[tuple[int, ...], P], dict[str, Any]],
    *args: P.args,
    **kwargs: P.kwargs,
):
    """Map a function over the (sliced) arg and kwargs and log the results to wandb.

    `fn` should be a function that takes a grid position (tuple of ints) in addition
    to args and kwargs, then return a dictionary of metrics to log to wandb.

    - If `wandb_run` is a single run, the function will be called with an empty
      tuple as first argument and the args and kwargs unchanged.
    - If `wandb_run` is a list of runs, the function will be called with the
      current position in the grid as the first argument, followed by the sliced
      args and kwargs.

    This works recursively, so the `wandb_run` can be a list of list of wandb runs, etc.
    """
    # Assume it's the same timestep for all runs, otherwise things might be tricky.
    if not isinstance(step, int):
        step = _first_val(step)
        assert isinstance(step, int)

    def log_fn[**P2](
        wandb_run: WandbRuns,
        grid_pos: tuple[int, ...],
        fn: Callable[Concatenate[tuple[int, ...], P2], dict[str, Any]],
        *args: P2.args,
        **kwargs: P2.kwargs,
    ):
        if not isinstance(wandb_run, Sequence):
            metrics = fn(grid_pos, *args, **kwargs)
            # Base case: single run, single metric.
            logger.debug(
                "Logging to wandb run %s: metrics=%s step=%s", wandb_run.name, metrics, step
            )
            wandb_run.log(metrics, step=step)
            return
        for i, wandb_run in enumerate(wandb_run):
            args_i = jax.tree.map(operator.itemgetter(i), args)
            kwargs_i = jax.tree.map(operator.itemgetter(i), kwargs)
            # Recurse
            log_fn(wandb_run, grid_pos + (i,), fn, *args_i, **kwargs_i)

    log_fn(wandb_run, (), fn, *args, **kwargs)


def add_prefix[T](prefix: str, d: Mapping[str, T]) -> dict[str, T]:
    """Add a prefix to all keys in a dictionary."""
    return {f"{prefix}{k}": v for k, v in d.items()}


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
