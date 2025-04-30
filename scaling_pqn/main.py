import dataclasses
import functools
import logging
import os
import time
from collections.abc import Callable, Mapping
from pathlib import Path

import hydra
import hydra_zen
import jax
import jax.experimental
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

from scaling_pqn.baseline import AlgoConfig, Baseline, CustomTrainState, Results, RunnerState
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

    # TODO: Test 512 envs x 2 gpus VS 1024 envs x 1gpu: make sure that it gives the same results.
    data_parallel_devices = jax.device_count()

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

    logger.info("Starting to create the training functions.")
    if config.NUM_SEEDS == 1:
        if jax.device_count() > 1:
            return data_parallel_run(algo, config)
        return simple_run(algo, config)
    raise NotImplementedError("TODO")


def simple_run(
    algo: Baseline,
    config: Config,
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

    wandb_run = wandb.init(
        reinit="create_new", config={"seed": config.SEED, "test_seed": test_seed}
    )
    steps_per_update = algo.config.NUM_ENVS * algo.config.NUM_STEPS

    runner_state = initial_state(rng)
    test_metrics = get_test_metrics(runner_state.train_state, test_rng)
    wandb_run.log(add_prefix("test/", test_metrics), step=runner_state.train_state.timesteps)
    train_metrics = None
    for step in tqdm.tqdm(
        range(0, algo.config.TOTAL_TIMESTEPS // steps_per_update),
        unit_scale=steps_per_update,
    ):
        runner_state, train_metrics = update_step(runner_state, jnp.asarray(step))
        wandb_run.log(add_prefix("train/", train_metrics), step=runner_state.train_state.timesteps)
        if step % 10 == 0:
            test_metrics = get_test_metrics(runner_state.train_state, test_rng)
            wandb_run.log(
                add_prefix("test/", test_metrics), step=runner_state.train_state.timesteps
            )
    assert train_metrics is not None
    return Results(
        runner_state=runner_state, test_metrics=test_metrics, train_metrics=train_metrics
    )


def add_prefix[T](prefix: str, d: Mapping[str, T]) -> dict[str, T]:
    """Add a prefix to all keys in a dictionary."""
    return {f"{prefix}{k}": v for k, v in d.items()}


def data_parallel_run(algo: Baseline, config: Config):
    mesh = jax.make_mesh((jax.device_count(),), ("batch",))
    # divide the number of environments per device and re-wrap the environments.
    algo = algo.adapt_for_data_parallelism(data_parallel_devices=mesh.size)

    def initial_state(rng: jax.Array) -> RunnerState:
        env_rngs = jax.vmap(jax.random.fold_in, in_axes=(None, 0))(rng, jnp.arange(mesh.size))
        return shard_map(
            jax.vmap(algo.initial_state, in_axes=(None, 0)),
            mesh=mesh,
            in_specs=(PartitionSpec(), PartitionSpec("batch")),
            out_specs=PartitionSpec("batch"),
            check_rep=False,
        )(rng, env_rngs)

    def get_test_metrics(train_state: CustomTrainState, rng: jax.Array) -> dict[str, jax.Array]:
        test_rngs = jax.vmap(jax.random.fold_in, in_axes=(None, 0))(rng, jnp.arange(mesh.size))
        test_metrics = shard_map(
            algo.get_test_metrics,
            mesh=mesh,
            in_specs=(PartitionSpec(), PartitionSpec("batch")),
            out_specs=PartitionSpec("batch"),
            check_rep=False,
        )(train_state, test_rngs)
        return jax.lax.pmean(test_metrics, axis_name="batch")

    def update_step(
        runner_state: RunnerState, step: jax.Array
    ) -> tuple[RunnerState, dict[str, jax.Array]]:
        runner_state, dp_train_metrics = shard_map(
            algo.update_step,
            mesh=mesh,
            in_specs=(PartitionSpec("batch"), PartitionSpec()),
            out_specs=(PartitionSpec("batch"), PartitionSpec("batch")),
            check_rep=False,
        )(runner_state, step)
        train_metrics = jax.lax.pmean(dp_train_metrics, axis_name="batch")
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
    rich.pretty.pprint(jax.tree.map(jax.typeof, runner_state))

    wandb_run = wandb.init(
        reinit="create_new",
        config={"seed": config.SEED, "test_seed": test_seed},
    )
    # Same as before, since we divide up the environments between devices.
    steps_per_update = algo.config.NUM_ENVS * algo.config.NUM_STEPS

    runner_state = initial_state(jax.random.key(config.SEED))
    test_metrics = get_test_metrics(runner_state.train_state, test_rng)
    wandb_run.log(add_prefix("test/", test_metrics), step=runner_state.train_state.timesteps)
    train_metrics = None
    for step in tqdm.tqdm(
        range(0, algo.config.TOTAL_TIMESTEPS // steps_per_update),
        unit_scale=steps_per_update,
    ):
        runner_state, train_metrics = update_step(runner_state, jnp.asarray(step))
        wandb_run.log(add_prefix("train/", train_metrics), step=runner_state.train_state.timesteps)
        if step % 10 == 0:
            test_metrics = get_test_metrics(runner_state.train_state, test_rng)
            wandb_run.log(
                add_prefix("test/", test_metrics), step=runner_state.train_state.timesteps
            )
    assert train_metrics is not None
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
        return out
        out = jax.block_until_ready(out)
        logger.debug(f"`{desc}` took {time.time() - t0} seconds to run.")
        return out

    return _wrapped


if __name__ == "__main__":
    main()
