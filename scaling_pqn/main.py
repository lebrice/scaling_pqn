import dataclasses
import logging
import os
import sys
import time
from pathlib import Path

import hydra
import jax
import jax.experimental
import omegaconf
import rich
import rich.logging
import rich.syntax
import tqdm
import yaml
from gymnax.environments.environment import (  # noqa
    Environment,
    EnvParams,
    EnvState,
    TEnvParams,
    TEnvState,
)
from hydra.conf import HydraConf
from jax.experimental.shard_map import shard_map
from jax.sharding import (
    AbstractMesh,
    Mesh,
    PartitionSpec,
    set_mesh,  # noqa  # noqa
)
from omegaconf import OmegaConf

import wandb
from scaling_pqn.baseline import Baseline, Results, RunnerState
from scaling_pqn.config import Config
from scaling_pqn.slurm_env import SlurmDistributedEnv
from scaling_pqn.utils import get_mesh_axis_size

logger = logging.getLogger(__name__)

SLURM_ENV = SlurmDistributedEnv.current()


@hydra.main(version_base=None, config_path="./configs", config_name="config")
def main(dict_config: omegaconf.DictConfig):
    # save_path = Path(config["SAVE_PATH"])
    log_level = dict_config.get("LOG_LEVEL", 2)
    if SLURM_ENV and SLURM_ENV.num_tasks > 1:
        setup_logging(SLURM_ENV.global_rank, SLURM_ENV.num_tasks, log_level)
        task_gpus = list(range(SLURM_ENV.gpus_per_task))
        jax.distributed.initialize(local_device_ids=task_gpus)
    else:
        setup_logging(0, 1, log_level)
        task_gpus = None

    _config_dict = OmegaConf.to_container(dict_config, resolve=True)
    assert isinstance(_config_dict, dict)

    _config = hydra.utils.instantiate(_config_dict)
    algo = _config["algo"]()
    # todo: move other options out of the `algo.config` config group.
    assert isinstance(algo, Baseline)
    config = algo.config

    if jax.process_index() == 0:
        if SLURM_ENV:
            print("Distributed env:")
            rich.print(rich.syntax.Syntax(yaml.dump(dataclasses.asdict(SLURM_ENV)), lexer="yaml"))
        print("Config:")
        rich.print(rich.syntax.Syntax(yaml.dump(_config_dict), lexer="yaml"))

    return main_loop(algo, config)


def main_loop(algo: Baseline, config: Config) -> Results:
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
    logger.info(f"Algo: {algo}")
    logger.info(f"Config: {config}")
    logger.info(f"{jax.devices()=}, {jax.local_devices()=}")

    rng = jax.random.key(config.SEED)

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
    # set it globally, if we're actually using shard_map.
    # set_mesh(mesh)

    # TODO: Look into `flax.jax_utils.replicate` and how it is used in the Stoix repo
    # https://github.com/EdanToledo/Stoix/blob/main/stoix/systems/q_learning/ff_qr_dqn.py

    logger.info("starting to create and JIT the train_fn.")
    # t0 = time.time()

    # TODO: Add profiling hooks following https://docs.jax.dev/en/latest/profiling.html

    # todo: support loading the initial state from a checkpoint.
    # todo: wandb.init with multiple runs.
    # from scaling_pqn.wandb_logging import Runs, Run

    # wandb_init(SLURM_ENV, config, hydra_config=HydraConfig.get(), mesh=mesh)

    initial_state_fn = algo.initial_state
    step_fn = algo.update_step

    from jax.sharding import PartitionSpec as P, AxisType, set_mesh, get_abstract_mesh  # noqa
    from jax.experimental.shard import reshard, auto_axes, explicit_axes  # noqa

    env_seeds = jax.random.split(rng, data_parallel_devices)

    # todo: Should we always vmap? Or only with num_seeds > 1 ?
    if config.NUM_SEEDS >= 1:
        # todo: only vmap the train function if we're running multiple seeds to make it
        # possible to use a progress bar.
        rng = jax.random.split(rng, config.NUM_SEEDS)

        env_seeds = jax.vmap(jax.random.split, in_axes=(0, None))(rng, data_parallel_devices)
        # env_seeds = jax.random.split(jax.random.key(123), data_parallel_devices)

        initial_state_fn = jax.vmap(initial_state_fn, in_axes=(0, 0), axis_name="seed")
        # initial_state_fn = jax.vmap(initial_state_fn, in_axes=(None, 0), axis_name="batch")

        step_fn = jax.vmap(step_fn, axis_name="seed")
        jax.debug.visualize_array_sharding(
            jax.device_put(rng, jax.NamedSharding(mesh, PartitionSpec("seed")))
        )

    if data_parallel_devices > 1:
        initial_state_fn = shard_map(
            initial_state_fn,
            mesh=mesh,
            in_specs=(PartitionSpec("seed"), PartitionSpec("seed", "batch")),
            out_specs=PartitionSpec("seed"),
            check_rep=False,
        )
        # todo: Should actually have a 2d initial state (seed, batch) instead of just (seed), no?
        step_fn = shard_map(
            step_fn,
            mesh=mesh,
            in_specs=(PartitionSpec("seed"), PartitionSpec()),
            out_specs=(PartitionSpec("seed"), PartitionSpec()),
            check_rep=False,
        )
    if config.get("jit", False):
        _start = time.time()
        initial_state_fn = jax.jit(initial_state_fn).lower(rng, env_seeds).compile()
        step_fn = jax.jit(step_fn)
        logger.info(f"Took {time.time() - _start} to JIT the training functions.")

    logger.info("Creating initial state.")
    # TODO: Have to double-check that each worker is gathering different data.
    runner_state: RunnerState = initial_state_fn(rng, env_seeds)
    jax.debug.visualize_array_sharding(runner_state.rng)

    env_steps_per_update_step = algo.config.NUM_ENVS * algo.config.NUM_STEPS
    if data_parallel_devices > 1:
        # Use psum to get the total value (could also just multiply by the value, but eh)
        env_steps_per_update_step *= data_parallel_devices

    # todo: Is this right? Should we add one if we're resuming?
    current_update = runner_state.train_state.timesteps // env_steps_per_update_step
    assert isinstance(current_update, jax.Array)
    current_update = int(current_update[0])
    # todo: should we shard_map here instead of around `train`?
    # Perhaps we'd get the progress bar and wandb logging to work then, no?

    for step in tqdm.tqdm(
        range(current_update, algo.config.NUM_UPDATES),
        initial=current_update,
        total=algo.config.NUM_UPDATES,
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
        wandb.log(metrics, step=step)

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

    results = {"runner_state": runner_state, "metrics": metrics}

    # train_fn = shard_map(
    #     train_fn,
    #     mesh=mesh,
    #     in_specs=PartitionSpec("seed"),
    #     out_specs=PartitionSpec("seed"),
    #     check_rep=False,
    # )
    # jax.debug.visualize_array_sharding(
    #     jax.device_put(rng, jax.NamedSharding(mesh, PartitionSpec("seed")))
    # )

    # Create a different RNG for each run

    # train_fn = jax.jit(train_fn).lower(rng).compile()
    # logger.info(f"Took {time.time() - t0} to JIT the train_fn.")

    # results: Results = train_fn(rng)
    # results = jax.block_until_ready(results)

    time_taken = time.time() - _start
    logger.info(f"Took {time_taken} seconds to complete.")
    n_steps_done = results["runner_state"].train_state.timesteps
    logger.info(
        f"{n_steps_done} env steps were done ({n_steps_done / time_taken} steps/s overall, including time to JIT.)"
    )

    # logger.info(jax.tree.map(jnp.shape, outs["metrics"]))
    # logger.info(outs["metrics"])

    print(
        *[
            f"{k}: {v}"
            for k, v in results["train_metrics"].items()
            if not k.startswith("Achievements")
        ],
        sep="\n",
    )

    # mean_metrics = jax.lax.pmean(outs["metrics"], ("x", "y"))
    # print(jax.tree.map(jnp.shape, mean_metrics))

    jax.distributed.shutdown()
    return results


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
    hydra_config: HydraConf,
    mesh: Mesh | AbstractMesh | None = None,
    data_parallel_devices: int = 1,
):
    effective_num_envs = config.NUM_ENVS
    effective_num_envs *= data_parallel_devices

    if jax.host_id() != 0:  # todo: only log on the first node?
        return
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


if __name__ == "__main__":
    main()
