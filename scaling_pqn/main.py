import dataclasses
import functools
import logging
import operator
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path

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
from jax.sharding import AbstractMesh, Mesh, PartitionSpec
from omegaconf import OmegaConf

from scaling_pqn.baseline import AlgoConfig, Baseline, Results, RunnerState
from scaling_pqn.config import Config
from scaling_pqn.slurm_env import SlurmDistributedEnv
from scaling_pqn.utils import get_mesh_axis_size

logger = logging.getLogger(__name__)

# So that we can see how much memory we actually are using in wandb.
# TODO: Check the performance impact of this, and maybe only set this to False when using wandb.
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

SLURM_ENV = SlurmDistributedEnv.current()

omegaconf.OmegaConf.register_new_resolver("min", min, replace=True)
omegaconf.OmegaConf.register_new_resolver("not", lambda v: not bool(v), replace=True)
omegaconf.OmegaConf.register_new_resolver("max", max, replace=True)
omegaconf.OmegaConf.register_new_resolver("bool", bool, replace=True)

# todo: Creates a .vscode folder with a settings.json file in it, even though there is a .vscode folder just one level up!
# todo: There's also a bug with the modification of the .gitignore file. Appends weirdly to it.
auto_schema_plugin.config = auto_schema_plugin.AutoSchemaPluginConfig(
    add_headers=True,  # temporary workaround for the bad vscode settings.json file location bug.
    schemas_dir=Path(__file__).parent / "configs" / ".schemas",
    # quiet=False,
    verbose=True,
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
        task_gpus = list(range(SLURM_ENV.gpus_per_task))
        jax.distributed.initialize(local_device_ids=task_gpus)
    else:
        setup_logging(0, 1, log_level)
        task_gpus = None
    _config_dict = OmegaConf.to_container(dict_config, resolve=True)
    assert isinstance(_config_dict, dict)

    config: Config = hydra_zen.instantiate(_config_dict)
    algo = config.instantiate_algo()

    if jax.process_index() == 0:
        if SLURM_ENV:
            print("Distributed env:")
            rich.print(rich.syntax.Syntax(yaml.dump(dataclasses.asdict(SLURM_ENV)), lexer="yaml"))
        print("Config:")
        rich.print(rich.syntax.Syntax(yaml.dump(_config_dict), lexer="yaml"))

    _start = time.time()
    results = time_fn(main_loop)(algo, config)
    time_taken = time.time() - _start
    n_steps_done = results["runner_state"].train_state.timesteps
    logger.info(
        f"{n_steps_done} env steps were done ({n_steps_done / time_taken} steps/s overall, including time to JIT.)"
    )

    jax.distributed.shutdown()
    # todo: return a metric for HPO plugins to work with? What about when using vmap?
    return results


def main_loop(algo: Baseline, config: Config) -> Results:
    print("Starting.")
    logger.info(f"Config: {config}")
    logger.info(f"Algo: {algo}")
    logger.info(f"{jax.devices()=}, {jax.local_devices()=}")

    _start = time.time()

    # TODO: Test 512 envs x 2 gpus VS 1024 envs x 1gpu: make sure that it gives the same results.
    data_parallel_devices = config.data_parallel_devices

    if (
        config.NUM_SEEDS == 1
        and (n_devices := jax.device_count()) > 1
        and data_parallel_devices == 1
    ):
        logging.warning(
            f"NUM_SEEDS is set to 1, and there are {n_devices} devices available. "
            f"Turning on data parallelism. Consider setting NUM_SEEDS>1 to make the "
            f"most out of each GPU, or set `data_parallel_devices` to some value to "
            f"silence this warning."
        )
        data_parallel_devices = n_devices

    env_steps_per_update_step = algo.config.NUM_ENVS * algo.config.NUM_STEPS
    env_steps_per_update_step *= data_parallel_devices
    total_iterations = int(algo.config.TOTAL_TIMESTEPS) // env_steps_per_update_step

    # Could potentially enable doing a 2 seeds X 2 gpus per seed or similar.
    mesh = jax.make_mesh(
        (jax.device_count() // data_parallel_devices, data_parallel_devices), ("seed", "batch")
    )

    # TODO: Look into `flax.jax_utils.replicate` and how it is used in the Stoix repo
    # https://github.com/EdanToledo/Stoix/blob/main/stoix/systems/q_learning/ff_qr_dqn.py
    # TODO: Add profiling hooks following https://docs.jax.dev/en/latest/profiling.html
    # todo: support loading the initial state from a checkpoint.
    # TODO: When loading the state from a checkpoint, make sure
    # that the rngs are different within a single run's data parallel devices.

    logger.info("Starting to create the training functions.")

    seeds = config.SEED + jnp.arange(config.NUM_SEEDS)
    rngs = jax.vmap(jax.random.key)(seeds)
    env_seeds = jax.vmap(jax.random.split, in_axes=(0, None))(rngs, data_parallel_devices)

    # wandb_init(SLURM_ENV, config, hydra_config=HydraConfig.get(), mesh=mesh)

    # IDEA: Shard-map the initial_state function differently maybe, with a different mesh, so that only one device
    # in each seed is used to get the initial state, and have it broadcasted to the other devices?
    runner_state_partitioning = RunnerState(
        train_state=PartitionSpec("seed"),  # type: ignore
        memory_transitions=PartitionSpec("seed", "batch"),  # type: ignore
        expl_state=PartitionSpec("seed", "batch"),  # type: ignore
        rng=PartitionSpec("seed", "batch"),  # type: ignore
    )
    initial_state_fn = shard_map(
        # Outer Vmap to get a function that can take the ([NUM_SEEDS], [NUM_SEEDS, data_parallel_devices]) inputs.
        # input of shape ([NUM_SEEDS], [NUM_SEEDS, data_parallel_devices])
        jax.vmap(
            # inner Vmap over only the env_seed (to get the initial state for an rng and multiple env seeds)
            # input of shape ([], [data_parallel_devices])
            jax.vmap(
                algo.adapt_for_data_parallelism(data_parallel_devices).initial_state,
                in_axes=(None, 0),
                axis_name="b",
            ),
            in_axes=(0, 0),
            axis_name="s",
        ),
        # initial_state_fn,
        mesh=mesh,
        in_specs=(PartitionSpec("seed"), PartitionSpec("seed", "batch")),
        # todo: break down this "out_spec" because the train-state portion should be identical.
        out_specs=runner_state_partitioning,
        # todo: Scan carry input and output got mismatched replication types [None, None, None, None, None, None, None] and [{'batch', 'seed'}, None, None, None, None, None, None]. in get_test_metrics.
        check_rep=False,
    )
    # Exception: Scan carry input and output got mismatched replication types [None, None, None, None, None, None, None] and [{'batch', 'seed'}, None, None, None, None, None, None]
    # in update_step where we do test_metrics = runner_state.test_metrics
    step_fn = shard_map(
        jax.vmap(
            jax.vmap(
                algo.adapt_for_data_parallelism(data_parallel_devices).update_step,
                in_axes=(0, None),
            ),
            in_axes=(0, None),
        ),
        mesh=mesh,
        in_specs=(
            runner_state_partitioning,
            PartitionSpec(),
        ),
        out_specs=(
            runner_state_partitioning,
            PartitionSpec(),
        ),
        check_rep=False,
    )
    # Get a distributed testing function.
    test_fn = shard_map(
        lambda train_states, rngs: jax.lax.pmean(
            jax.vmap(
                jax.vmap(
                    algo.adapt_for_data_parallelism(data_parallel_devices).get_test_metrics,
                    in_axes=(None, 0),
                    axis_name="b",
                ),
                in_axes=(0, 0),
                axis_name="d",
            )(train_states, rngs),
            axis_name="batch",
        ),
        mesh=mesh,
        in_specs=(PartitionSpec("seed"), PartitionSpec("seed", "batch")),
        out_specs=(PartitionSpec("seed")),
    )

    print("Env seeds distribution across devices:")
    jax.debug.visualize_array_sharding(
        jax.device_put(env_seeds, jax.NamedSharding(mesh, PartitionSpec("seed", "batch")))
    )

    if config.jit:
        initial_state_fn = jax.jit(initial_state_fn).lower(rngs, env_seeds).compile()
        step_fn = jax.jit(step_fn)
        test_fn = jax.jit(test_fn)

    # TODO: Have to double-check that each worker is gathering different data.
    runner_state: RunnerState = time_fn(initial_state_fn, desc="Computing initial state")(
        rngs, env_seeds
    )

    current_update = runner_state.train_state.timesteps // env_steps_per_update_step
    assert isinstance(current_update, jax.Array)
    # NOTE: current_update is array of ints with all the same value.
    # todo: Is this right? Should we add one if we're resuming?
    current_update = int(current_update.flatten()[0].item())
    total_iterations = int(algo.config.TOTAL_TIMESTEPS) // env_steps_per_update_step
    # todo: configure this properly.
    test_interval = 10

    train_metrics = None
    test_metrics = time_fn(test_fn, desc="Initial evaluation")(runner_state.train_state, env_seeds)

    if jax.process_index() == 0:
        runs = [
            wandb.init(
                project="jax_distributed_debug",
                name=f"debug_{i}",
                # **config.wandb
                reinit="create_new",
                config={"seed": seed},
            )
            for i, seed in enumerate(seeds)
        ]
    else:
        runs = []

    for step in tqdm.tqdm(
        range(current_update, total_iterations),
        initial=current_update,
        total=total_iterations,
        disable=not (jax.process_index() == 0 and sys.stdout.isatty()),
        unit_scale=env_steps_per_update_step,
        unit="Environment steps",
        desc="Training...",
    ):
        runner_state, train_metrics = time_fn(step_fn, desc=f"update_step #{step}")(
            runner_state, step
        )
        assert isinstance(runner_state.train_state.timesteps, jax.Array)
        timestep = runner_state.train_state.timesteps.flatten()[0].item()
        for i, run in enumerate(runs):
            train_metrics_i = jax.tree.map(operator.itemgetter(i), train_metrics)
            run.log({f"train/{k}": v for k, v in train_metrics_i.items()}, step=timestep)

        if step % test_interval == 0:
            test_rngs = rngs
            test_metrics = time_fn(test_fn, desc=f"Evaluation at step #{step}")(
                runner_state.train_state, test_rngs
            )
            for i, run in enumerate(runs):
                test_metrics_i = jax.tree.map(operator.itemgetter(i), test_metrics)
                run.log({f"test/{k}": v for k, v in test_metrics_i.items()}, step=timestep)

    test_seeds = seeds + 123
    test_rngs = jax.vmap(jax.random.key)(test_seeds)
    test_env_rngs = jax.vmap(jax.random.split, in_axes=(0, None))(test_rngs, data_parallel_devices)
    test_metrics = time_fn(test_fn, "Final evaluation")(runner_state.train_state, test_env_rngs)
    test_metrics = jax.lax.pmean(test_metrics, axis_name="batch")

    for i, run in enumerate(runs):
        test_metrics_i = jax.tree.map(operator.itemgetter(i), test_metrics)
        rich.pretty.pprint(test_metrics_i)
        run.log(
            {f"test/{k}": v for k, v in test_metrics_i.items()},
            step=runner_state.train_state.timesteps,
        )
    # runner_state, metrics = scan_with_progress(
    #     iteration,
    #     init=runner_state,
    #     xs=jnp.arange(current_update, algo.config.NUM_UPDATES),
    #     length=algo.config.NUM_UPDATES - current_update,
    #     # progress bar args:
    #     initial=current_update,
    #     total=algo.config.NUM_UPDATES,
    #     disable=not (jax.process_index() == 0 and sys.stdout.isatty()),
    #     unit_scale=env_steps_per_update_step,
    #     unit="Environment steps",
    #     desc="Training...",
    # )

    # at least some training should happen, right? (when reloading maybe that's not true?)
    assert train_metrics is not None

    return Results(
        runner_state=runner_state,
        test_metrics=test_metrics,
        train_metrics=train_metrics,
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


def wandb_init(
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
        out = jax.block_until_ready(out)
        logger.debug(f"`{desc}` took {time.time() - t0} seconds to run.")
        return out

    return _wrapped


if __name__ == "__main__":
    main()
