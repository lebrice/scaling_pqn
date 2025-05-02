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
from typing import Any

import hydra
import hydra_zen
import jax
import jax.numpy as jnp
import omegaconf
import rich
import rich.logging
import rich.pretty
import rich.syntax
import tqdm
import wandb
import yaml
from hydra.conf import HydraConf
from hydra_plugins.auto_schema import auto_schema_plugin
from jax.experimental.shard_map import shard_map
from jax.sharding import AbstractMesh, AxisType, Mesh, PartitionSpec
from omegaconf import OmegaConf
from wandb.sdk.wandb_run import Run

from scaling_pqn.baseline import AlgoConfig, Baseline, CustomTrainState, Results, RunnerState
from scaling_pqn.config import Config
from scaling_pqn.slurm_env import SlurmDistributedEnv
from scaling_pqn.utils import SCRATCH, get_mesh_axis_size

logger = logging.getLogger(__name__)

# So that we can see how much memory we actually are using in wandb.
# TODO: Check the performance impact of this, and maybe only set this to False when using wandb.
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

SLURM_ENV = SlurmDistributedEnv.current()

omegaconf.OmegaConf.register_new_resolver("min", min, replace=True)
omegaconf.OmegaConf.register_new_resolver("not", lambda v: not bool(v), replace=True)
omegaconf.OmegaConf.register_new_resolver("max", max, replace=True)
omegaconf.OmegaConf.register_new_resolver("bool", bool, replace=True)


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

    results = time_fn(main_loop)(config_dict)

    jax.distributed.shutdown()
    # todo: return a metric for HPO plugins to work with? What about when using vmap?
    return results


def main_loop(config_dict: dict) -> list[Results]:
    print("Starting.")
    config: Config = hydra_zen.instantiate(config_dict)

    # TODO: Test 512 envs x 2 gpus VS 1024 envs x 1gpu: make sure that it gives the same results.
    data_parallel_devices = config.data_parallel_devices

    if (
        config.NUM_SEEDS == 1
        and (_n_devices := jax.device_count()) > 1
        and data_parallel_devices == 1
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
        # Each run fits within one device.
        return run_multiple_seeds_in_grid(algo, config, config_dict=config_dict)

    # Each run needs multiple devices.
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
    with jax.sharding.use_mesh(mesh):
        return run_multiple_seeds_in_grid_shard_map(algo, config)


def single_run(
    algo: Baseline,
    config: Config,
    config_dict: dict,
):
    # Base case: Simple, single-seed, single-device run:
    initial_state = algo.initial_state
    get_test_metrics = algo.get_test_metrics
    update_step = algo.update_step

    if config.jit:
        initial_state = jax.jit(initial_state)
        get_test_metrics = jax.jit(get_test_metrics)
        update_step = jax.jit(update_step)

    test_seed = config.SEED + 123
    rng = jax.random.key(config.SEED)
    test_rng = jax.random.key(test_seed)

    wandb_run = wandb_init(
        config=config_dict | {"seed": config.SEED, "test_seed": test_seed},
    )

    # todo: Add checkpointing and resuming from a checkpoint.

    runner_state = initial_state(rng)

    # Initial evaluation:
    test_metrics = get_test_metrics(runner_state.train_state, test_rng)
    logger.debug("Initial test metrics: %s", test_metrics["returned_episode_returns"])
    wandb_run.log(add_prefix("test/", test_metrics), step=runner_state.train_state.timesteps)

    train_metrics = None
    for step in _get_pbar(
        algo.config,
        current_timestep=runner_state.train_state.timesteps,
    ):
        runner_state, train_metrics = update_step(runner_state, jnp.asarray(step))
        wandb_run.log(add_prefix("train/", train_metrics), step=runner_state.train_state.timesteps)
        if step % 10 == 0:
            test_metrics = get_test_metrics(runner_state.train_state, test_rng)
            logger.debug(
                "Test metrics at step %s: %s", step, test_metrics["returned_episode_returns"]
            )
            wandb_run.log(
                add_prefix("test/", test_metrics), step=runner_state.train_state.timesteps
            )

    test_metrics = get_test_metrics(runner_state.train_state, test_rng)
    logger.debug("Final test metrics: %s", test_metrics["returned_episode_returns"])
    wandb_run.log(add_prefix("test/", test_metrics), step=runner_state.train_state.timesteps)

    assert train_metrics is not None
    return Results(
        runner_state=runner_state, test_metrics=test_metrics, train_metrics=train_metrics
    )


def multiple_runs_vmap(
    algo: Baseline, config: Config, config_dict: dict[str, Any]
) -> list[Results]:
    """Use jax.vmap to run multiple training runs in parallel, each with a different random seed.

    This uses one GPU.
    """
    # Base case: Simple, single-seed, single-device run:
    initial_state = algo.initial_state
    get_test_metrics = algo.get_test_metrics
    update_step = algo.update_step

    # Vmap to run multiple seeds in parallel.
    initial_state = jax.vmap(initial_state, in_axes=(0,))
    get_test_metrics = jax.vmap(get_test_metrics, in_axes=(0, None))
    update_step = jax.vmap(update_step, in_axes=(0, None))

    if config.jit:
        initial_state = jax.jit(initial_state)
        get_test_metrics = jax.jit(get_test_metrics)
        update_step = jax.jit(update_step)

    seeds = config.SEED + jnp.arange(config.NUM_SEEDS)
    test_seed = config.SEED + 123

    assert jax.process_index() == 0

    wandb_runs = [
        wandb_init(config=config_dict | {"seed": seed, "test_seed": test_seed}) for seed in seeds
    ]
    rngs = jax.vmap(jax.random.key)(seeds)
    test_rng = jax.random.key(test_seed)

    runner_state = initial_state(rngs)

    # Initial evaluation:
    test_metrics = get_test_metrics(runner_state.train_state, test_rng)
    wandb_log(
        wandb_runs, add_prefix("test/", test_metrics), step=runner_state.train_state.timesteps
    )

    train_metrics = None
    for step in _get_pbar(
        algo.config,
        current_timestep=runner_state.train_state.timesteps,
        num_seeds=config.NUM_SEEDS,
    ):
        runner_state, train_metrics = update_step(runner_state, jnp.asarray(step))
        wandb_log(
            wandb_runs,
            add_prefix("train/", train_metrics),
            step=runner_state.train_state.timesteps,
        )

        if step % 10 == 0:
            test_metrics = get_test_metrics(runner_state.train_state, test_rng)
            print(f"Test metrics at step {step}: {test_metrics['returned_episode_returns']}")
            wandb_log(
                wandb_runs,
                add_prefix("test/", test_metrics),
                step=runner_state.train_state.timesteps,
            )
    assert train_metrics is not None

    test_metrics = get_test_metrics(runner_state.train_state, test_rng)
    print(f"Final metrics: {test_metrics['returned_episode_returns']}")
    wandb_log(
        wandb_runs, add_prefix("test/", test_metrics), step=runner_state.train_state.timesteps
    )
    stacked_results = Results(
        runner_state=runner_state, test_metrics=test_metrics, train_metrics=train_metrics
    )
    return [jax.tree.map(operator.itemgetter(i), stacked_results) for i in range(config.NUM_SEEDS)]


def run_multiple_seeds_in_grid(algo: Baseline, config: Config, config_dict: dict) -> list[Results]:
    """Use jax.pmap + jax.vmap to run multiple training runs in parallel on each device.

    This uses all (local?) GPUs, where each GPU runs multiple training runs in parallel.
    """
    # For simplicity, assuming for now that this is being run as the only task that controls all gpus of a node.
    assert jax.process_index() == 0 and jax.process_count() == 1

    num_devices = jax.device_count()
    seeds_per_device = config.NUM_SEEDS // jax.device_count()
    assert seeds_per_device >= 1
    logger.info(f"Running multiple seeds in a {num_devices} x {seeds_per_device} grid.")
    assert config.data_parallel_devices == 1
    # TODO: Not sure if pmap would work in a multi-node setup.
    # assert jax.local_device_count() == num_devices
    assert config.NUM_SEEDS % num_devices == 0, (
        f"Can't distribute seeds between gpus: {config.NUM_SEEDS=} is not divisible by {jax.device_count()=}"
    )
    # Base case: Simple, single-seed, single-device run:
    initial_state = algo.initial_state
    get_test_metrics = algo.get_test_metrics
    update_step = algo.update_step

    # Vmap to run multiple seeds in parallel on each device
    initial_state = jax.vmap(initial_state, in_axes=(0,))
    get_test_metrics = jax.vmap(get_test_metrics, in_axes=(0, None))
    update_step = jax.vmap(update_step, in_axes=(0, None))

    # Pmap to run on multiple devices
    initial_state = jax.pmap(initial_state, in_axes=(0,))
    get_test_metrics = jax.pmap(get_test_metrics, in_axes=(0, None))
    update_step = jax.pmap(update_step, in_axes=(0, None))

    if not config.jit:
        logger.warning(f"Ignoring {config.jit=} because jax.pmap already jits the functions.")

    seeds = (config.SEED + jnp.arange(config.NUM_SEEDS)).reshape((num_devices, seeds_per_device))
    # Use the same test seed for the evaluation across all runs.
    test_seed = config.SEED + 123
    logger.info(f"Seeds in each device: {seeds}")

    wandb_runs_grid = [
        [
            wandb_init(i=i, j=j, config=config_dict | {"seed": seed, "test_seed": test_seed})
            for j, seed in enumerate(device_seeds)
        ]
        for i, device_seeds in enumerate(seeds)
    ]
    rngs = jax.vmap(jax.vmap(jax.random.key))(seeds)
    test_rng = jax.random.key(test_seed)

    runner_state = initial_state(rngs)
    assert isinstance(runner_state, RunnerState)
    assert isinstance(runner_state.train_state.timesteps, jax.Array)
    current_timestep = runner_state.train_state.timesteps.flatten()[0].item()
    test_metrics = get_test_metrics(runner_state.train_state, test_rng)
    logger.debug("Initial test metrics: %s", test_metrics["returned_episode_returns"])
    wandb_log(
        wandb_runs_grid,
        jax.device_get(add_prefix("test/", test_metrics)),
        step=runner_state.train_state.timesteps,
    )
    # Log at least every after each 5 % of the total number of updates
    # note, here `data_parallel_devices` is actually assumed to be 1.
    steps_per_iter = algo.config.NUM_ENVS * algo.config.NUM_STEPS * config.data_parallel_devices

    num_iterations = (int(algo.config.TOTAL_TIMESTEPS) - current_timestep) // steps_per_iter
    logger.info(f"Total number of iterations left to do: {num_iterations}")

    log_interval = min(math.ceil(0.01 * num_iterations), 100)
    test_interval = min(math.ceil(0.05 * num_iterations), 1000)
    logger.info(
        f"Will log train metrics every {log_interval} iterations ({log_interval * steps_per_iter} env steps)."
    )
    logger.info(
        f"Will evaluate and log test metrics every {test_interval} iterations ({test_interval * steps_per_iter} env steps)."
    )

    train_metrics = None
    for step in _get_pbar(
        algo.config,
        current_timestep=runner_state.train_state.timesteps,
        num_seeds=config.NUM_SEEDS,
    ):
        start = time.time()
        runner_state, train_metrics = update_step(runner_state, jnp.asarray(step))
        runner_state = jax.block_until_ready(runner_state)
        assert isinstance(runner_state, RunnerState)
        dt = time.time() - start
        wandb_log(
            wandb_runs_grid,
            {"train/steps_per_second": steps_per_iter / dt},
            step=runner_state.train_state.timesteps,
            unstack=False,
        )
        assert isinstance(runner_state, RunnerState)  # jax.pmap doesn't preserve types :(

        if step % log_interval == 0:
            wandb_log(
                wandb_runs_grid,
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
                wandb_runs_grid,
                {"test/steps_per_second": test_steps / dt},
                step=runner_state.train_state.timesteps,
                unstack=False,
            )
            logger.info("Test metrics at step %s: %s", test_metrics["returned_episode_returns"])
            wandb_log(
                wandb_runs_grid,
                jax.device_get(add_prefix("test/", test_metrics)),
                step=runner_state.train_state.timesteps,
            )

    assert train_metrics is not None

    test_metrics = get_test_metrics(runner_state.train_state, test_rng)
    logger.info("Final test metrics: %s", test_metrics["returned_episode_returns"])

    wandb_log(
        wandb_runs_grid, add_prefix("test/", test_metrics), step=runner_state.train_state.timesteps
    )

    stacked_results = Results(
        runner_state=runner_state, test_metrics=test_metrics, train_metrics=train_metrics
    )
    return [
        jax.tree.map(operator.itemgetter((i, j)), stacked_results)
        for i in range(num_devices)
        for j in range(seeds_per_device)
    ]


def wandb_init[**P, OutT](
    _fn: Callable[P, OutT] = wandb.init,
    /,
    i: int | None = None,
    j: int | None = None,
    extra_config: dict[str, Any] | None = None,
    *args: P.args,
    **kwargs: P.kwargs,
):
    kwargs = dict(copy.deepcopy(kwargs))
    config: dict[str, Any] = kwargs.pop("config", {})
    if "SLURM_JOB_ID" in os.environ:
        name = kwargs.get("name", os.environ["SLURM_JOB_ID"])
        name_with_suffixes = (
            name + (f"_{i}" if i is not None else "") + (f"_{j}" if j is not None else "")
        )
        kwargs["name"] = name_with_suffixes
        kwargs["group"] = os.environ["SLURM_JOB_ID"]
        config.update({k: v for k, v in os.environ.items() if k.startswith("SLURM")})
    config.update(extra_config or {})
    kwargs["reinit"] = "create_new"
    return _fn(**kwargs, config=config | (extra_config or {}))


def run_multiple_seeds_in_grid_shard_map(algo: Baseline, config: Config) -> list[Results]:
    """Use jax.shard_map (+ jax.vmap?) to run multiple training runs in parallel on each device.

    This uses all GPUs, where each GPU runs multiple training runs in parallel.
    """
    raise NotImplementedError("TODO")


RunSequence = Sequence[Run] | Sequence["RunSequence"]


def wandb_log(
    wandb_run: Run | RunSequence,
    metrics: Any,
    step: int | jax.Array,
    unstack: bool = True,
):
    """Log metrics to wandb.

    Doesn't work under jax.jit (intentionally so).
    """
    # TODO: Do we have to at least unpack things the same way (run same jax ops) in all processes to avoid potential deadlocks?
    if jax.process_index() != 0:
        return
    if isinstance(step, jax.Array):
        # Assume it's the same timestep for all runs, otherwise things might be tricky.
        step = step.item() if step.ndim == 0 else step.flatten()[0].item()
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


def add_prefix[T](prefix: str, d: Mapping[str, T]) -> dict[str, T]:
    """Add a prefix to all keys in a dictionary."""
    return {f"{prefix}{k}": v for k, v in d.items()}


def single_data_parallel_run_shard_map(algo: Baseline, config: Config, config_dict: dict):
    mesh = jax.make_mesh((jax.device_count(),), ("batch",), axis_types=(AxisType.Explicit,))
    logger.info(f"Running a single seed across a mesh devices of size {mesh.shape}.")
    gen = jax.sharding.use_mesh(mesh)
    gen.__enter__()
    # divide the number of environments per device and re-wrap the environments.
    # TODO: Alternative would be to assume that the algo.config.NUM_ENVS is intended to be the number of
    # environment on each device, and then we would need to multiply stuff when logging things to wandb.
    # This also makes sense to do.
    # original_algo_config = algo.config

    # algo = algo.adapt_for_data_parallelism(data_parallel_devices=mesh.size)

    def initial_state(rng: jax.Array) -> RunnerState:
        env_rngs = jax.vmap(jax.random.fold_in, in_axes=(None, 0))(rng, jnp.arange(mesh.size))
        # todo: Do we have to do this when we use check_rep=False to get the return sharding types
        # annotated properly?
        env_rngs = jax.device_put(env_rngs, jax.NamedSharding(mesh, PartitionSpec("batch")))
        # reshard doesn't seem to like working with RNG keys.
        # env_rngs = reshard(env_rngs, jax.NamedSharding(mesh, PartitionSpec("batch", None)))
        return shard_map(
            jax.vmap(algo.initial_state, in_axes=(None, 0)),
            mesh=mesh,
            in_specs=(PartitionSpec(), PartitionSpec("batch")),
            out_specs=RunnerState(
                train_state=PartitionSpec(),  # type: ignore
                memory_transitions=PartitionSpec("batch"),  # type: ignore
                expl_state=PartitionSpec("batch"),  # type: ignore
                rng=PartitionSpec("batch"),  # type: ignore
            ),
            check_rep=False,
        )(rng, env_rngs)

    def get_test_metrics(train_state: CustomTrainState, rng: jax.Array) -> dict[str, jax.Array]:
        test_rngs = jax.vmap(jax.random.fold_in, in_axes=(None, 0))(rng, jnp.arange(mesh.size))
        test_rngs = jax.device_put(test_rngs, jax.NamedSharding(mesh, PartitionSpec("batch")))
        # TODO: Need to make sure that the train state is replicated across devices.
        # train_state = flax.jax_utils.replicate(train_state, devices=mesh.devices)

        # todo: maybe this is only necessary because we use check_rep=False, otherwise the return
        # types don't seem to have the correct sharding.
        test_metrics = shard_map(
            lambda train_state, test_rng: jax.lax.pmean(
                jax.vmap(algo.get_test_metrics, in_axes=(0, 0))(train_state, test_rng),
                axis_name="batch",
            ),
            mesh=mesh,
            # TODO: Wrong: The train-state should be the same across devices!
            in_specs=(PartitionSpec(), PartitionSpec("batch")),
            out_specs=PartitionSpec(),
            check_rep=False,
        )(train_state, test_rngs)
        return test_metrics

    def update_step(
        runner_state: RunnerState, step: jax.Array
    ) -> tuple[RunnerState, dict[str, jax.Array]]:
        def _vmapped_update_step(runner_states, _step):
            runner_state, dp_train_metrics = jax.vmap(algo.update_step, in_axes=(0, None))(
                runner_states, _step
            )
            train_metrics = jax.lax.pmean(dp_train_metrics, axis_name="batch")
            return runner_state, train_metrics

        runner_state, train_metrics = shard_map(
            _vmapped_update_step,
            mesh=mesh,
            in_specs=(
                RunnerState(
                    train_state=PartitionSpec(),  # type: ignore
                    memory_transitions=PartitionSpec("batch"),  # type: ignore
                    expl_state=PartitionSpec("batch"),  # type: ignore
                    rng=PartitionSpec("batch"),  # type: ignore
                ),
                PartitionSpec(),
            ),
            out_specs=(
                RunnerState(
                    train_state=PartitionSpec(),  # type: ignore
                    memory_transitions=PartitionSpec("batch"),  # type: ignore
                    expl_state=PartitionSpec("batch"),  # type: ignore
                    rng=PartitionSpec("batch"),  # type: ignore
                ),
                PartitionSpec(),
            ),
            check_rep=False,
        )(runner_state, step)
        # train_metrics = jax.lax.pmean(dp_train_metrics, axis_name="batch")
        # todo: Need to double-check that the `runner_state.train_state` is identical across devices,
        # only because we pmean the grads and batch_stats in learn_phase
        return runner_state, train_metrics

    if config.jit:
        initial_state = jax.jit(initial_state)
        get_test_metrics = jax.jit(get_test_metrics)
        update_step = jax.jit(update_step)

    seed = config.SEED
    test_seed = seed + 123

    rng = jax.random.key(seed)
    test_rng = jax.random.key(test_seed)

    runner_state: RunnerState = initial_state(rng)
    jax.debug.visualize_array_sharding(runner_state.rng)
    rich.pretty.pprint(jax.tree.map(jax.typeof, runner_state))

    # todo: this has to log the config before data parallelism.
    scaled_algo_config = algo.config.get_global_config_for_logging(data_parallel_devices=mesh.size)
    wandb_run = wandb_init(
        config=(
            config_dict
            | {
                "seed": config.SEED,
                "test_seed": test_seed,
                "algo": config_dict["algo"]
                | {
                    "NUM_ENVS": scaled_algo_config.NUM_ENVS,
                    "TEST_NUM_ENVS": scaled_algo_config.TEST_NUM_ENVS,
                },
            }
        )
    )
    # *NOT* the same as before, since we *don't* divide up the environments between devices.
    steps_per_iter = scaled_algo_config.NUM_ENVS * scaled_algo_config.NUM_STEPS

    runner_state = initial_state(jax.random.key(config.SEED))
    test_metrics = get_test_metrics(runner_state.train_state, test_rng)
    logger.info("Initial test metrics: %s", test_metrics["returned_episode_returns"])
    wandb_log(
        wandb_run,
        jax.device_get(add_prefix("test/", test_metrics)),
        step=runner_state.train_state.timesteps,
    )
    assert isinstance(runner_state.train_state.timesteps, jax.Array)
    current_timestep = runner_state.train_state.timesteps
    current_timestep = (
        current_timestep.item()
        if current_timestep.ndim == 0
        else current_timestep.flatten()[0].item()
    )
    steps_per_iter = algo.config.NUM_ENVS * algo.config.NUM_STEPS * config.data_parallel_devices

    num_iterations = (int(algo.config.TOTAL_TIMESTEPS) - current_timestep) // steps_per_iter
    logger.info(f"Total number of iterations left to do: {num_iterations}")

    log_interval = min(math.ceil(0.01 * num_iterations), 100)
    test_interval = min(math.ceil(0.05 * num_iterations), 1000)
    logger.info(
        f"Will log train metrics every {log_interval} iterations ({log_interval * steps_per_iter} env steps)."
    )
    logger.info(
        f"Will evaluate and log test metrics every {test_interval} iterations ({test_interval * steps_per_iter} env steps)."
    )

    train_metrics = None
    for step in _get_pbar(scaled_algo_config, current_timestep=runner_state.train_state.timesteps):
        start = time.time()
        runner_state, train_metrics = update_step(runner_state, jnp.asarray(step))
        assert isinstance(runner_state, RunnerState)
        runner_state = jax.block_until_ready(runner_state)
        dt = time.time() - start
        wandb_log(
            wandb_run,
            {"train/steps_per_second": steps_per_iter / dt},
            step=runner_state.train_state.timesteps,
            unstack=False,
        )
        if step % log_interval == 0:
            wandb_log(
                wandb_run,
                jax.device_get(add_prefix("train/", train_metrics)),
                step=runner_state.train_state.timesteps,
            )
        if step % test_interval == 0:
            test_metrics = get_test_metrics(runner_state.train_state, test_rng)
            logger.debug(
                "Test metrics at step %s: %s",
                runner_state.train_state.timesteps,
                test_metrics["returned_episode_returns"],
            )

            wandb_log(
                wandb_run,
                jax.device_get(add_prefix("test/", test_metrics)),
                step=runner_state.train_state.timesteps,
            )
    assert train_metrics is not None

    test_metrics = get_test_metrics(runner_state.train_state, test_rng)
    logger.info("Final test metrics: %s", test_metrics["returned_episode_returns"])
    wandb_log(
        wandb_run,
        jax.device_get(add_prefix("test/", test_metrics)),
        step=runner_state.train_state.timesteps,
    )

    gen.__exit__(None, None, None)
    return Results(
        runner_state=runner_state, test_metrics=test_metrics, train_metrics=train_metrics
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


def _get_pbar(
    algo_config: AlgoConfig,
    *,
    current_timestep: int | jax.Array,
    data_parallel_devices: int = 1,
    num_seeds: int = 1,
):
    """Common code for getting a progress bar.

    Doesn't work under jit (intentionally so).
    """
    env_steps_per_update = algo_config.NUM_ENVS * algo_config.NUM_STEPS * data_parallel_devices
    total_updates = int(algo_config.TOTAL_TIMESTEPS // env_steps_per_update)
    # Assume that the timestep is the same in all runs.
    if isinstance(current_timestep, jax.Array):
        current_timestep = current_timestep.flatten()[0].item()
        assert isinstance(current_timestep, int)
    # todo: Is this right? Or should we add one if we're resuming?
    current_update = current_timestep // env_steps_per_update

    return tqdm.tqdm(
        range(current_update, total_updates),
        initial=current_update,
        total=total_updates,
        disable=not (jax.process_index() == 0 and sys.stdout.isatty()),
        unit_scale=env_steps_per_update,
        unit="Environment steps",
        desc="Training..." if num_seeds == 1 else f"Training ({num_seeds} seeds in parallel)",
    )


def _wandb_init(
    dist_env: SlurmDistributedEnv | None,
    config: Config,
    algo_config: AlgoConfig,
    hydra_config: HydraConf,
    mesh: Mesh | AbstractMesh | None = None,
    data_parallel_devices: int = 1,
):
    effective_num_envs = algo_config.NUM_ENVS
    effective_num_envs *= data_parallel_devices

    if jax.host_id() != 0:  # todo: only log on the first node?
        return
    # steps per environment in each update
    effective_batch_size = effective_num_envs * algo_config.NUM_STEPS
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

    tags = [f"jax_{jax.__version__}"]
    if hydra_config.job.config_name:
        tags.append(hydra_config.job.config_name)

    return wandb.init(
        entity=config.ENTITY if config.ENTITY else None,
        project=config.PROJECT if config.PROJECT else None,
        # dir=save_dir,  # todo: not sure this is actually good to use.
        mode=config.WANDB_MODE,  # if "http_proxy" not in os.environ else "offline"),
        resume="allow",  # TODO: Try the new "create_new" option.
        tags=tags,
        name=name,
        id=id,
        group=group,
        # mode=config["WANDB_MODE"],
        # todo: use a flattened config with '.' as separator.
        config=dict(
            dist_env=dataclasses.asdict(dist_env) if dist_env else None,
            effective_num_envs=effective_num_envs,
            effective_batch_size=effective_batch_size,
        ),
        settings=wandb.Settings(code_dir="."),
        save_code=True,
    )


def time_fn[**P, OutT](fn: Callable[P, OutT], desc: str = ""):
    desc = desc or fn.__name__

    @functools.wraps(fn)
    def _wrapped(*args: P.args, **kwargs: P.kwargs) -> OutT:
        t0 = time.time()
        out = fn(*args, **kwargs)
        return out
        out = jax.block_until_ready(out)
        logger.debug(f"`{desc}` took {time.time() - t0} seconds to run.")
        return out

    return _wrapped


if __name__ == "__main__":
    main()
