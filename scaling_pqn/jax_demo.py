import dataclasses
import operator
import warnings
from pathlib import Path
from typing import Any

import chex
import hydra
import hydra_zen
import jax
import jax.experimental
import jax.experimental.multihost_utils
import jax.numpy as jnp
import omegaconf
import rich
import rich.logging
import rich.pretty
import rich.syntax
import yaml
from gymnax.environments.environment import Environment, EnvState, TEnvParams, TEnvState
from hydra_plugins.auto_schema import auto_schema_plugin
from jax.experimental.shard_map import shard_map
from jax.sharding import AxisType, PartitionSpec
from omegaconf import OmegaConf

from scaling_pqn.baseline import (
    Baseline,
    CustomTrainState,
    Results,
    RunnerState,
    Transition,
)
from scaling_pqn.config import Config
from scaling_pqn.main import (
    SLURM_ENV,
    logger,
    main_loop,
    run_multiple_seeds_in_grid_shard_map,
    setup_logging,
    time_fn,
)
from scaling_pqn.utils import vmap_positionals
from scaling_pqn.wandb_logging import wandb_init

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
        and data_parallel_devices <= 1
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
        # assert False, config.algo
        algo_config = config_dict["algo"]
        num_envs: int = algo_config["NUM_ENVS"]
        test_num_envs: int = algo_config["TEST_NUM_ENVS"]
        assert num_envs % _n_devices == 0
        assert test_num_envs % _n_devices == 0
        config = dataclasses.replace(
            config,
            data_parallel_devices=_n_devices,
            algo=hydra_zen.instantiate(
                algo_config
                | dict(
                    NUM_ENVS=algo_config["NUM_ENVS"] // _n_devices,
                    TEST_NUM_ENVS=algo_config["TEST_NUM_ENVS"] // _n_devices,
                ),
            ),
        )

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


if __name__ == "__main__":
    main()
