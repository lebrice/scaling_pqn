import dataclasses
import logging
import sys
import time
from pathlib import Path

import hydra
import hydra_zen
import jax
import jax.experimental
import jax.numpy as jnp
import omegaconf
import rich
import rich.logging
import rich.syntax
import tqdm
import wandb
import yaml
from gymnax.environments.environment import Environment, EnvParams, EnvState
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

SLURM_ENV = SlurmDistributedEnv.current()

# todo: Creates a .vscode folder with a settings.json file in it, even though there is a .vscode folder just one level up!
# todo: There's also a bug with the modification of the .gitignore file. Appends weirdly to it.
auto_schema_plugin.config = auto_schema_plugin.AutoSchemaPluginConfig(
    add_headers=True,  # temporary workaround for the bad vscode settings.json file location bug.
    schemas_dir=Path(__file__).parent / "configs" / ".schemas",
    quiet=False,
    verbose=True,
    # repo_root=Path(__file__).parent.parent, # todo: Add this or a param to control the vscode settings.json file location.
)


@hydra.main(version_base=None, config_path="./configs", config_name="config")
def main(dict_config: omegaconf.DictConfig):
    # save_path = Path(config["SAVE_PATH"])
    log_level = dict_config.get("LOG_LEVEL", 2)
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

    train_env, train_env_params, test_env, test_env_params = make_envs(config)
    # todo: Do we instantiate the network separately and pass it to the algo?
    network = hydra_zen.instantiate(config.network)
    assert False, (train_env, train_env_params, test_env, test_env_params, network)

    print(config.algo)

    algo = hydra_zen.instantiate(
        config.algo,
        env=train_env,
        env_params=train_env_params,
        test_env=test_env,
        test_env_params=test_env_params,
    )
    assert False, algo
    # todo: move other options out of the `algo.config` config group.
    assert isinstance(algo, Baseline)
    if jax.process_index() == 0:
        if SLURM_ENV:
            print("Distributed env:")
            rich.print(rich.syntax.Syntax(yaml.dump(dataclasses.asdict(SLURM_ENV)), lexer="yaml"))
        print("Config:")
        rich.print(rich.syntax.Syntax(yaml.dump(_config_dict), lexer="yaml"))

    results = main_loop(algo, config)
    jax.distributed.shutdown()
    # todo: return a metric for HPO plugins to work with? What about when using vmap?
    return results


def make_envs[TrainEnvParams: EnvParams, TestEnvParams: EnvParams](
    config: Config,
) -> tuple[
    Environment[EnvState, TrainEnvParams],
    TrainEnvParams,
    Environment[EnvState, TestEnvParams],
    TestEnvParams,
]:
    train_env = hydra_zen.instantiate(config.train_env)
    test_env = hydra_zen.instantiate(config.test_env)
    # train_wrappers = instantiate_values
    # test_wrappers = env_config.pop("test_wrappers", {})

    # for _wrapper_key, wrapper_config in sorted(config.common_wrappers.items()):
    #     common_wrapper_fn = hydra_zen.instantiate(wrapper_config)
    #     logger.info(
    #         f"Applying wrapper (key={_wrapper_key}) {common_wrapper_fn} to both train and test envs."
    #     )
    #     train_env = common_wrapper_fn(train_env)
    #     test_env = common_wrapper_fn(test_env)

    for wrapper_index_key, wrapper_config in config.train_wrappers.items():
        wrapper_partial = hydra.utils.instantiate(wrapper_config)
        assert callable(wrapper_partial), wrapper_partial
        logger.info(f"Applying wrapper (key={wrapper_index_key}) {wrapper_partial} to Train env.")
        train_env = wrapper_partial(train_env)

    for wrapper_index_key, wrapper_config in config.test_wrappers.items():
        wrapper_partial = hydra.utils.instantiate(wrapper_config)
        assert callable(wrapper_partial), wrapper_partial
        logger.info(f"Applying wrapper (key={wrapper_index_key}) {wrapper_partial} to test env.")
        test_env = wrapper_partial(test_env)

    # Would be nice to also change those, actually.
    train_env_params = train_env.default_params
    test_env_params = test_env.default_params
    return train_env, train_env_params, test_env, test_env_params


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

    # Could potentially enable doing a 2seeds X 2 gpus per seed (rectangular setup).
    mesh = jax.make_mesh(
        (jax.device_count() // data_parallel_devices, data_parallel_devices), ("seed", "batch")
    )
    # set it globally, if we're actually using shard_map.
    # set_mesh(mesh)

    # TODO: Look into `flax.jax_utils.replicate` and how it is used in the Stoix repo
    # https://github.com/EdanToledo/Stoix/blob/main/stoix/systems/q_learning/ff_qr_dqn.py

    logger.info("starting to create and JIT the train_fn.")
    # t0 = time.time()

    # TODO: Add profiling hooks following https://docs.jax.dev/en/latest/profiling.html

    # todo: support loading the initial state from a checkpoint.
    # TODO: When loading the state from a checkpoint, make sure
    # that the rngs are different within a single run's data parallel devices.

    # todo: wandb.init with multiple runs.
    # from scaling_pqn.wandb_logging import Runs, Run

    # rng = jax.random.key(config.SEED)
    # rngs = jax.random.split(rng, config.NUM_SEEDS)
    seeds = config.SEED + jnp.arange(config.NUM_SEEDS)
    rngs = jax.vmap(jax.random.key)(seeds)
    env_seeds = jax.vmap(jax.random.split, in_axes=(0, None))(rngs, data_parallel_devices)

    # wandb_init(SLURM_ENV, config, hydra_config=HydraConfig.get(), mesh=mesh)

    initial_state_fn = shard_map(
        # Outer Vmap to get a function that can take the ([NUM_SEEDS], [NUM_SEEDS, data_parallel_devices]) inputs.
        # input of shape ([NUM_SEEDS], [NUM_SEEDS, data_parallel_devices])
        jax.vmap(
            # inner Vmap over only the env_seed (to get the initial state for an rng and multiple env seeds)
            # input of shape ([], [data_parallel_devices])
            jax.vmap(algo.initial_state, in_axes=(None, 0)),
            in_axes=(0, 0),
        ),
        # initial_state_fn,
        mesh=mesh,
        in_specs=(PartitionSpec("seed"), PartitionSpec("seed", "batch")),
        out_specs=PartitionSpec("seed", "batch"),
        # todo: Scan carry input and output got mismatched replication types [None, None, None, None, None, None, None] and [{'batch', 'seed'}, None, None, None, None, None, None]. in get_test_metrics.
        check_rep=False,
    )
    # Exception: Scan carry input and output got mismatched replication types [None, None, None, None, None, None, None] and [{'batch', 'seed'}, None, None, None, None, None, None]
    # in update_step where we do test_metrics = runner_state.test_metrics
    step_fn = shard_map(
        jax.vmap(jax.vmap(algo.update_step, in_axes=(0, None)), in_axes=(0, None)),
        mesh=mesh,
        in_specs=(PartitionSpec("seed", "batch"), PartitionSpec()),
        out_specs=(PartitionSpec("seed", "batch"), PartitionSpec()),
        check_rep=False,
    )
    if config.get("jit", False):
        _start = time.time()
        initial_state_fn = jax.jit(initial_state_fn).lower(rngs, env_seeds).compile()
        step_fn = jax.jit(step_fn)
        logger.info(f"Took {time.time() - _start} to JIT the training functions.")

    logger.info("Creating initial state.")
    t0 = time.time()
    # TODO: Have to double-check that each worker is gathering different data.
    runner_state: RunnerState = initial_state_fn(rngs, env_seeds)
    runner_state = jax.block_until_ready(runner_state)
    print(f"Computing initial state took {time.time() - t0} seconds.")
    # jax.debug.visualize_array_sharding(runner_state.rng)

    # todo: Is this right? Should we add one if we're resuming?
    current_update = runner_state.train_state.timesteps // env_steps_per_update_step
    assert isinstance(current_update, jax.Array)
    # NOTE: current_update is array of ints with all the same value.
    current_update = int(current_update.flatten()[0].item())

    # todo: should we shard_map here instead of around `train`?
    # Perhaps we'd get the progress bar and wandb logging to work then, no?
    metrics = None
    total_iterations = int(algo.config.TOTAL_TIMESTEPS) // env_steps_per_update_step
    for step in tqdm.tqdm(
        range(current_update, total_iterations),
        initial=current_update,
        total=total_iterations,
        disable=not (jax.process_index() == 0 and sys.stdout.isatty()),
        unit_scale=env_steps_per_update_step,
        unit="Environment steps",
        desc="Training...",
    ):
        t0 = time.time()
        runner_state, metrics = step_fn(runner_state, step)
        metrics = jax.block_until_ready(metrics)
        time_taken = time.time() - t0
        print(f"Step {step} took {time_taken} seconds.")
        if jax.process_index() == 0:
            print(f"Metrics: {metrics['returned_episode_returns']}")
        # todo: Only log from the first GPU in each data-parallel group.
        # wandb.log(metrics, step=step)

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
    assert metrics is not None

    time_taken = time.time() - _start
    logger.info(f"Took {time_taken} seconds to complete.")
    n_steps_done = runner_state.train_state.timesteps
    logger.info(
        f"{n_steps_done} env steps were done ({n_steps_done / time_taken} steps/s overall, including time to JIT.)"
    )
    return Results(
        runner_state=runner_state,
        train_metrics=metrics,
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

    tags = [
        algo_config["ENV_NAME"].upper(),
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
        mode=algo_config.WANDB_MODE,  # if "http_proxy" not in os.environ else "offline"),
        resume="allow",  # TODO: Try the new "create_new" option.
        tags=tags,
        name=name,
        id=id,
        group=group,
        # mode=config["WANDB_MODE"],
        # todo: use a flattened config with '.' as separator.
        config=dict(
            **{
                k: v
                for k, v in algo_config.items()
                if k not in ["ENTITY", "PROJECT", "WANDB_MODE"]
            },
            dist_env=dataclasses.asdict(dist_env) if dist_env else None,
            effective_num_envs=effective_num_envs,
            effective_batch_size=effective_batch_size,
        ),
        settings=wandb.Settings(code_dir="."),
        save_code=True,
    )


if __name__ == "__main__":
    main()
