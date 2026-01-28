import contextlib
import dataclasses
import datetime
import functools
import logging
import math
import os
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import einops
import hydra
import hydra_zen
import jax
import jax.experimental
import jax.experimental.multihost_utils
import jax.experimental.shard_map
import jax.numpy as jnp
import numpy as np
import omegaconf
import parallel_wandb
import rich
import rich.logging
import rich.pretty
import rich.syntax
import tqdm
import tqdm.rich
import wandb
import yaml
from gymnax.environments.environment import Environment, EnvState, TEnvParams, TEnvState
from hydra_plugins.auto_schema import auto_schema_plugin
from jax.sharding import AxisType, PartitionSpec
from matplotlib import pyplot as plt
from omegaconf import OmegaConf
from wandb.sdk.wandb_run import Run

from scaling_pqn.baseline import (
    Baseline,
    CustomTrainState,
    Results,
    RunnerState,
)
from scaling_pqn.config import Config
from scaling_pqn.craftax_wrappers import LogEnvState
from scaling_pqn.jax_demo import single_run
from scaling_pqn.slurm_env import SlurmDistributedEnv
from scaling_pqn.utils import add_prefix, first_val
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
    # save_path = Path(config["save_path"])
    log_level = int(dict_config["log_level"])
    if SLURM_ENV and SLURM_ENV.num_tasks > 1:
        setup_logging(SLURM_ENV.global_rank, SLURM_ENV.num_tasks, log_level)
        # If we didn't use srun and used more than one task per node
        # (e.g. one task per GPU, we would probably use this):
        # task_gpus = list(
        #     range(
        #         dist_env.local_rank * dist_env.gpus_per_task,
        #         (dist_env.local_rank + 1) * dist_env.gpus_per_task,
        #     )
        # )
        # With `srun`, it seems like all tasks see the GPU as having id=0, but the distributed init
        # doesn't quite work in Jax unless this is passed.
        # TODO: Double-check this, actually clarify in which settings this is needed or not.
        _task_gpus = list(range(SLURM_ENV.gpus_per_task))
        if "SLURM_TRES_PER_TASK" not in os.environ:
            # let Jax figure it out.
            # NOTE Seems fine to use with these flags:
            # `--ntasks=2 --gpus-per-task=l40s:1 --mem-per-cpu=4G --cpus-per-task=4`
            jax.distributed.initialize()
        else:
            # Perhaps it's only when using --gpus-per-task=4 or with --ntasks-per-node that this becomes useful?
            jax.distributed.initialize(local_device_ids=_task_gpus)

    setup_logging(jax.process_index(), jax.process_count(), log_level)
    logger.info(f"{jax.devices()=}, {jax.local_devices()=}")

    # This is the config dict that is passed to wandb.init.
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
        (_n_devices := jax.device_count()) > 1
        and config.num_seeds == 1
        and data_parallel_devices <= 1
    ):
        raise ValueError(
            f"num_seeds is set to 1, and there are {_n_devices} devices available. "
            f"Turning on data parallelism with {_n_devices} devices.\n"
            f"Please consider either:\n"
            f"  1) setting num_seeds to a multiple of {_n_devices} so that each device\n"
            f"     is used for at least one run, OR:\n"
            f"  2) setting `data_parallel_devices` to {_n_devices} to use all devices\n"
            f"     for a single data-parallel training run."
        )
        # Alternatively, we could also automatically split up the envs on each GPU for data parallelism:
        algo_config = config_dict["algo"]
        num_envs: int = algo_config["num_envs"]
        test_num_envs: int = algo_config["test_num_envs"]
        assert num_envs % _n_devices == 0
        assert test_num_envs % _n_devices == 0
        config = dataclasses.replace(
            config,
            data_parallel_devices=_n_devices,
            algo=hydra_zen.instantiate(
                algo_config
                | dict(
                    num_envs=num_envs // _n_devices,
                    test_num_envs=test_num_envs // _n_devices,
                ),
            ),
        )

    assert config.num_seeds >= 1
    assert 1 <= config.data_parallel_devices <= jax.device_count(), config.data_parallel_devices
    assert jax.device_count() % config.data_parallel_devices == 0

    n_groups = jax.device_count() // config.data_parallel_devices
    if config.num_seeds % n_groups != 0:
        raise RuntimeError(
            f"Unable to spread {config.num_seeds} seeds across {n_groups} data-parallel run groups!\n"
            f"There are {_n_devices} devices available, and each run uses {config.data_parallel_devices} devices.\n"
            f"num_seeds={config.num_seeds} needs to be divisible by {n_groups}."
        )

    algo: Baseline = config.instantiate_algo()
    assert config.num_seeds == 1 and config.data_parallel_devices == 1, (
        "Focusing on a single run for now."
    )
    seeds = [config.seed]
    test_seeds = [config.seed + 123]
    wandb_runs = parallel_wandb.wandb_init(
        {"config": {"seed": seeds, "test_seeds": test_seeds}},
        config=config_dict
        | {
            "algo": (
                config_dict["algo"]
                | {  # Log the effective number of environments with data-parallelism turned on.
                    "num_envs": algo.config.num_envs * config.data_parallel_devices,
                    "test_num_envs": algo.config.test_num_envs * config.data_parallel_devices,
                }
            ),
        },
        mode=config.wandb_mode,
    )

    run_fn = functools.partial(
        main_loop_jittable,
        # rng=rngs,
        # test_rng=test_rngs,
        # env_rngs=env_rngs,
        wandb_run=tuple(wandb_runs),
        algo=algo,
        config=config,
        # mesh=mesh,
    )
    run_fn = jax.jit(run_fn)
    rngs = jax.random.key(config.seed)
    test_rngs = jax.random.key(config.seed + 123)
    env_rngs = jax.random.key(123)

    runner_state = time_fn(jax.jit(algo.initial_state))(rngs, env_rngs)

    results = run_fn(runner_state, test_rngs, env_rngs, jnp.arange(config.num_seeds))
    return results

    if config.num_seeds == 1:
        if config.data_parallel_devices == 1:
            return [single_run(algo, config, config_dict)]

        # return [single_data_parallel_run_shard_map(algo, config, config_dict)]
    # # Multiple seeds to run.
    # if config.data_parallel_devices == 1:
    #     if jax.device_count() == 1:
    #         return run_multiple_seeds_vmap(algo, config, config_dict=config_dict)

    #     # Each run fits within one device.
    #     return run_multiple_seeds_in_grid(algo, config, config_dict=config_dict)
    # BUG: Weird, getting OOM errors (and 'donated buffers could not be reused') when
    # using this general function in the simple, 1-seed, 1-device case and 1024 envs!
    return run_multiple_seeds_in_grid_shard_map(algo, config, config_dict=config_dict)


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
        f"Can't distribute {config.num_seeds=} runs with {config.data_parallel_devices=} devices each: "
        f"{jax.device_count()=} is not divisible by {config.data_parallel_devices}!"
    )
    # Need to run some kind of N x M grid of runs. Probably doable with shard_map.
    mesh = jax.make_mesh(
        (jax.device_count() // config.data_parallel_devices, config.data_parallel_devices),
        ("seed", "batch"),
        axis_types=(
            AxisType.Explicit,
            AxisType.Explicit,
        ),  # todo: not 100% what the actual impact this has.
    )
    # jax.sharding.set_mesh(mesh)
    # jax.sharding.use_mesh(mesh).__enter__()

    logger.info(f"Running {config.num_seeds} seeds across a device mesh of size {mesh.shape}.")
    # divide the number of environments per device and re-wrap the environments? OR,
    # assume that the algo.config.num_envs is intended to be the number of environment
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

    runner_state_shardings = jax.tree.map(
        lambda v: jax.NamedSharding(mesh, v), runner_state_partitionspec
    )
    # TODO: If `config.seed` is already a list, use it directly instead?
    seeds = config.seed + jnp.arange(config.num_seeds)
    # TODO: Vary the test rng as well?
    test_seeds = seeds + 123
    rngs = jax.vmap(jax.random.key)(seeds)
    test_rngs = jax.vmap(jax.random.key)(test_seeds)

    # note: could be done differently: here the env rng is independent of `rng`.
    env_rngs = jax.vmap(jax.random.key)(jnp.arange(config.data_parallel_devices))

    wandb_runs = parallel_wandb.wandb_init(
        {"config": {"seed": seeds, "test_seeds": test_seeds}},
        config=config_dict
        | {
            "algo": (
                config_dict["algo"]
                | {  # Log the effective number of environments with data-parallelism turned on.
                    "num_envs": algo.config.num_envs * config.data_parallel_devices,
                    "test_num_envs": algo.config.test_num_envs * config.data_parallel_devices,
                }
            ),
        },
        mode=config.wandb_mode,
    )

    run_fn = functools.partial(
        main_loop_jittable,
        # rng=rngs,
        # test_rng=test_rngs,
        # env_rngs=env_rngs,
        wandb_run=tuple(wandb_runs),
        algo=algo,
        config=config,
        # mesh=mesh,
    )

    run_fn = jax.vmap(run_fn, in_axes=(None, None, 0, None), axis_name="batch")
    run_fn = jax.vmap(run_fn, in_axes=(0, 0, None, 0), axis_name="seed")

    # Shard-map:
    # results = jax.jit(
    #     jax.experimental.shard_map.shard_map(
    #         run_fn,
    #         mesh=mesh,
    #         in_specs=(
    #             PartitionSpec("seed"),
    #             PartitionSpec("seed"),
    #             PartitionSpec("batch"),
    #         ),
    #         out_specs=PartitionSpec(),
    #     )
    # )(rngs, test_rngs, env_rngs)

    def _sharding(*spec: str | None) -> jax.NamedSharding:
        return jax.NamedSharding(mesh, PartitionSpec(*spec))

    # Jit only:
    results = jax.jit(
        run_fn,
        in_shardings=(_sharding("seed"), _sharding("seed"), _sharding("batch"), _sharding()),
        out_shardings=_sharding(),
    )(rngs, test_rngs, env_rngs, jnp.arange(config.num_seeds))
    return results


def main_loop_jittable(
    runner_state: RunnerState,
    test_rng: jax.Array,
    run_index: jax.Array,
    algo: Baseline,
    config: Config,
    wandb_run: Run | NestedSequence[Run],
    # mesh: jax.sharding.Mesh,
) -> Results:
    # todo: Add a log_dir argument, or use the wandb_run.dir ?
    base_log_dir = Path(
        f"logs/{os.environ.get('SLURM_JOB_ID', datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))}"
    )

    def get_log_dir(grid_pos: tuple[int, ...]) -> Path:
        # Also works fine with empty grid_pos: gives the base log dir.
        suffix = "_".join(map(str, grid_pos))
        return base_log_dir / suffix

    logger.debug(
        "Initial runner state: %s", rich.pretty.pretty_repr(jax.tree.map(jax.typeof, runner_state))
    )

    # TODO: Fix this when resuming.
    # current_timestep = int(first_val(runner_state.train_state.timesteps))
    current_timestep = 0

    # Log at least every after each 5 % of the total number of updates
    # note, here `data_parallel_devices` is actually assumed to be 1.
    steps_per_iter = algo.config.num_envs * algo.config.num_steps * config.data_parallel_devices
    current_iteration = current_timestep // steps_per_iter  # todo: +1 when resuming?
    total_iterations = int(algo.config.total_timesteps) // steps_per_iter
    remaining_iterations = (int(algo.config.total_timesteps) - current_timestep) // steps_per_iter
    logger.info(f"Total number of iterations left to do: {remaining_iterations}")

    # TODO: Use CLU perhaps in this (normal, non-jitted) loop?
    if config.log_interval == 0:
        # Turn off logging entirely
        log_interval = remaining_iterations
    else:
        assert 0 <= config.log_interval < 1
        log_interval = math.ceil(config.log_interval * remaining_iterations)
        logger.info(
            f"Will log train metrics every {log_interval} iterations ({log_interval * steps_per_iter} env steps)."
        )
    if config.test_interval == 0:
        # Turn off logging entirely
        test_interval = remaining_iterations
    else:
        assert 0 <= config.test_interval < 1
        test_interval = math.ceil(config.test_interval * remaining_iterations)
        logger.info(
            f"Will evaluate and log test metrics every {test_interval} iterations ({test_interval * steps_per_iter} env steps)."
        )

    test_metrics = algo.get_test_metrics(runner_state.train_state, test_rng)
    test_metrics = add_prefix("test/", test_metrics)
    logger.debug(
        "test metrics shape: %s", rich.pretty.pretty_repr(jax.tree.map(jax.typeof, test_metrics))
    )

    jax.debug.print("Initial test metrics: {}", test_metrics["test/returned_episode_returns"])
    # todo: check if using check_rep=False within `replicate` is actually Ok. Are the values *actually* replicated correctly?
    # wandb_log(wandb_run, test_metrics, step=current_timestep)

    # TODO: Re-enable. Causes trouble atm.
    # make_and_log_gif(runner_state)

    # todo: Would be nicer to use a rich progress bar, but the env steps per second aren't
    # displayed properly.
    # tqdm.rich.tqdm_rich
    # todo: Actually try to convert the wandb.log calls into jax callbacks (again), might enable
    # more overlap between training and logging
    # import rich.progress
    # import tqdm.rich
    pbar = tqdm.tqdm(
        range(current_iteration, total_iterations),
        initial=current_iteration,
        total=total_iterations,
        disable=not (jax.process_index() == 0 and sys.stdout.isatty()),
        unit_scale=steps_per_iter,
        unit="Environment steps",
        desc=(
            "Training..."
            if config.num_seeds == 1
            else f"Training ({config.num_seeds} seeds in parallel)"
        ),
    )

    def _update_pbar():
        pbar.update()

    def update_pbar():
        jax.experimental.io_callback(_update_pbar, ())

    def _evaluate(train_state: CustomTrainState, _prev_metrics: jax.Array):
        current_timestep = train_state.timesteps
        test_metrics = add_prefix("test/", algo.get_test_metrics(train_state, rng=test_rng))
        parallel_wandb.wandb_log(
            wandb_run, test_metrics, step=current_timestep, run_index=run_index
        )
        return test_metrics

    (runner_state, final_test_metrics), (all_train_metrics, all_test_metrics) = jax.lax.scan(
        functools.partial(iteration, run_index=run_index),
        init=(runner_state, test_metrics),
        xs=jnp.arange(current_iteration, total_iterations),
        length=(total_iterations - current_iteration),
    )
    # todo: slice to get only the "new" test metrics with `jnp.arange(iters) % test_interval == 0`
    # test_metrics = get_test_metrics(runner_state.train_state, test_rng)
    jax.debug.print("Final test metrics: {}", final_test_metrics["test/returned_episode_returns"])
    jax.experimental.io_callback(lambda: pbar.close(), ())
    return Results(
        runner_state=runner_state, test_metrics=all_test_metrics, train_metrics=all_train_metrics
    )


def iteration(
    runner_state_and_test_metrics: tuple[RunnerState, dict[str, jax.Array]],
    iteration: jax.Array,
    run_index: jax.Array | None = None,
    *,
    algo: Baseline,
    config: Config,
    wandb_run: Run | NestedSequence[Run],
    test_interval: int,
    _evaluate: Callable[[CustomTrainState, jax.Array], dict[str, jax.Array]],
    log_interval: int,
    update_pbar: Callable[[], None],
):
    runner_state, previous_test_metrics = runner_state_and_test_metrics
    runner_state, train_metrics = algo.update_step(runner_state, iteration)

    # Evaluate and log new test metrics, or keep old ones.
    test_metrics = jax.lax.cond(
        iteration % test_interval == 0,
        _evaluate,
        lambda _train_state, prev_metrics: prev_metrics,
        runner_state.train_state,
        previous_test_metrics,
    )

    jax.lax.cond(
        iteration % log_interval == 0,
        lambda train_metrics, current_timestep: parallel_wandb.wandb_log(
            wandb_run, train_metrics, step=current_timestep, run_index=run_index
        ),
        lambda train_metrics, _current_timestep: None,
        train_metrics,
        runner_state.train_state.timesteps,
    )

    jax.debug.print(
        "Test returns at iter {}: {}", iteration, test_metrics["test/returned_episode_returns"]
    )

    update_pbar()

    return (runner_state, test_metrics), (train_metrics, test_metrics)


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
    if "Craftax" in env.name:
        return  # FIXME: Fix errors with rendering craftax envs.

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
        # TODO: Might not be necessary to call the animation functions on every worker?
        with contextlib.redirect_stderr(None):  # silence "missing ffmpeg, using imageio" warning
            vis.animate(save_fname=str(gif_path))
        plt.close(vis.fig)
        if jax.process_index() == 0:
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
        # BUG: can't convert jax.PRNGKey to numpy array. (only on Craftax apparently).
        env_states=env_states,
        rewards=jax.experimental.multihost_utils.process_allgather(rewards),
    )


def setup_logging(local_rank: int, num_processes: int, verbose: int):
    # Widen the log width when running in an sbatch script.
    if not sys.stdout.isatty():
        console = rich.console.Console(width=140)
    else:
        console = None
    logging.basicConfig(
        level=logging.WARNING,
        # Add the [{local_rank}/{num_processes}] prefix to log messages
        format=(
            (f"[{local_rank + 1}/{num_processes}] " if num_processes > 1 else "") + "%(message)s"
        ),
        handlers=[
            rich.logging.RichHandler(
                console=console, show_time=console is not None, rich_tracebacks=True, markup=True
            )
        ],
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


def rearrange[T](v: T, pattern: str, **kwargs) -> T:
    """einops.rearrange applicable to pytrees (as well as tensors)."""
    return jax.tree.map(functools.partial(einops.rearrange, pattern=pattern, **kwargs), v)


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
