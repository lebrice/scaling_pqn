import functools
import operator
from collections.abc import Callable

import jax
import jax.experimental
import jax.experimental.shard
import jax.experimental.shard_map
import jax.numpy as jnp
import numpy as np
import wandb
from jax.sharding import AxisType, PartitionSpec

from scaling_pqn.slurm_env import SlurmDistributedEnv

# def update_step(
#     network_weights: dict[str, jax.Array], input: jax.Array
# ) -> tuple[dict[str, jax.Array], dict[str, jax.Array]]:
#     # This is a dummy function to simulate a network update.
#     # In a real scenario, this would involve more complex operations.
#     # return network_weights, step_index + 1
#     step_metrics = {"accuracy": input + 1}
#     return network_weights, step_metrics


# def main():
#     initial_weights = {"W": jnp.ones((2, 3)), "b": jnp.zeros((2, 3))}
#     dataset = jnp.ones((2, 3))
#     final_weights, all_step_metrics = jax.lax.scan(
#         update_step,
#         init=initial_weights,
#         xs=dataset,
#     )


def initial_state(
    actor_rng: jax.Array,
    env_rng: jax.Array,
):
    assert actor_rng.shape == env_rng.shape, (
        actor_rng.shape,
        env_rng.shape,
    )

    actor = 100 * jax.random.randint(actor_rng, (), minval=0, maxval=10)
    env = actor + jax.random.randint(env_rng, (), 0, 20)
    return (actor, env)


def step(actor_and_env: tuple[jax.Array, jax.Array], input: jax.Array):
    actor, env = actor_and_env
    assert actor.size == env.size == input.size == 1, (actor.shape, env.shape, input.shape)
    new_actor = actor + input
    new_env = env - input
    assert new_actor.shape == actor.shape
    assert new_env.shape == env.shape
    return (new_actor, new_env), (actor + env).mean()


def update_step(
    actor_and_env: tuple[jax.Array, jax.Array],
    step_index: int | jax.Array,
):
    actor, env = actor_and_env
    # if actor.shape == (1,):
    #     actor = actor[0]
    # assert actor.shape == env.shape == (), (actor.shape, env.shape)
    (new_actor, new_env), inner_outs = jax.lax.scan(
        step, init=(actor, env), xs=jnp.arange(5), length=5
    )
    print(f"{jax.typeof(inner_outs)=}")
    out = jax.lax.pmean(inner_outs, axis_name="batch")
    print(f"{jax.typeof(out)=}")

    assert new_actor.shape == actor.shape
    assert new_env.shape == env.shape
    return (new_actor, new_env), out.mean()


SLURM_ENV = SlurmDistributedEnv.current()


def distributed_debug():
    if SLURM_ENV:
        jax.distributed.initialize()
    base_seed = 42
    num_seeds = 4

    data_parallel_devices = min(jax.device_count(), 2)

    initial_state_fn = initial_state
    seeds = base_seed + np.arange(num_seeds)

    mesh = jax.make_mesh(
        (jax.device_count() // data_parallel_devices, data_parallel_devices),
        axis_names=("seed", "batch"),
        axis_types=(AxisType.Explicit, AxisType.Explicit),
    )
    jax.sharding.set_mesh(mesh)
    actor_rngs = jax.vmap(jax.random.key)(seeds)
    env_rngs = jax.vmap(jax.random.split, in_axes=(0, None))(actor_rngs, data_parallel_devices)
    print(f"{actor_rngs.shape=}")
    print(f"{env_rngs.shape=}")

    initial_state_fn = jax.experimental.shard_map.shard_map(
        # The initial_state function takes a single seed for model and env.
        # Here we create a function that *could* take in everything at full shape.
        jax.vmap(
            jax.vmap(initial_state, in_axes=(None, 0), axis_name="b"),
            in_axes=(0, 0),
            axis_name="d",
        ),
        mesh=mesh,
        in_specs=(PartitionSpec("seed"), PartitionSpec("seed", "batch")),
        out_specs=(PartitionSpec("seed"), PartitionSpec("seed", "batch")),  # noqa
        check_rep=True,
    )

    actors, envs = initial_state_fn(actor_rngs, env_rngs)
    print(f"{jax.typeof(actors)=}")
    print(f"{jax.typeof(envs)=}")

    def _dist_update_step(
        fn: Callable,
    ):
        def _fn(*args, **kwargs):
            actor_and_envs, outs = fn(*args, **kwargs)
            return actor_and_envs, jax.lax.pmean(outs, axis_name="batch")

        return _fn
        # # actor_and_envs = jax.tree_map(lambda x: x[0], actor_and_envs)
        # actors_and_envs, outs = update_step(actor_and_envs, step)
        # return actors_and_envs, jax.lax.pmean(outs, axis_name="batch")

    update_step_fn = jax.experimental.shard_map.shard_map(
        jax.vmap(
            jax.vmap(update_step, in_axes=((None, 0), None), axis_name="b"),
            in_axes=((0, 0), None),
            axis_name="d",
        ),
        mesh=mesh,
        in_specs=((PartitionSpec("seed"), PartitionSpec("seed", "batch")), PartitionSpec()),
        out_specs=(
            (PartitionSpec("seed"), PartitionSpec("seed", "batch")),
            PartitionSpec("seed"),
        ),
        check_rep=True,
    )

    if jax.process_index() == 0:
        runs = [
            wandb.init(
                project="jax_distributed_debug",
                name=f"debug_{i}",
                reinit="create_new",
                config={"seed": seed},
                # mode="disabled",
            )
            for i, seed in enumerate(seeds)
        ]
    else:
        runs = []

    outs = jnp.zeros(1)
    for step_index in range(3):
        print(f"step {step_index}")
        print(f"Step {step_index} before: {jax.typeof(actors)=}")
        print(f"Step {step_index} before: {jax.typeof(envs)=}")
        print(f"Step {step_index} before: {jax.typeof(outs)=}")
        assert actors.size == num_seeds
        assert envs.size == num_seeds * data_parallel_devices

        actors = actors.reshape((num_seeds,))
        assert envs.shape == (num_seeds, data_parallel_devices), envs.shape
        actors_before = actors
        envs_before = envs
        (actors, envs), outs = update_step_fn((actors, envs), step_index)
        print(f"Step {step_index} after: {jax.typeof(actors)=}")
        print(f"Step {step_index} after: {jax.typeof(envs)=}")
        print(f"Step {step_index} after: {jax.typeof(outs)=}")
        assert isinstance(actors, jax.Array)
        assert actors.shape == (num_seeds, 1)
        actors = actors.squeeze(-1)
        assert jax.typeof(actors) == jax.typeof(actors_before), (
            jax.typeof(actors),
            jax.typeof(actors_before),
        )
        assert jax.typeof(envs) == jax.typeof(envs_before), (
            jax.typeof(envs),
            jax.typeof(envs_before),
        )
        # todo: why are the shapes of actors_and_envs different than the inputs?
        assert actors.size == num_seeds
        assert envs.size == num_seeds * data_parallel_devices
        # average_outs = outs.squeeze(-1)
        average_outs = jax.lax.pmean(outs, axis_name="batch")

        for i, run in enumerate(runs):
            # Get the actor, envs, and average output for each seed
            actor, envs = jax.tree.map(operator.itemgetter(i), (actors, envs))
            average_out = average_outs[i]
            print(f"Seed#{i}: {actor=}, {envs=}, {average_out=}")
            run.log({"actor": actor, "envs": envs, "out": average_outs}, step=step_index)

    if SLURM_ENV:
        jax.distributed.shutdown()


@jax.jit
def some_fn_with_large_intermediates(x, rng):
    return x, x + jax.random.normal(rng, (10000, 10000))


@functools.partial(jax.jit, static_argnames=["return_intermediates"])
def some_outer_fn(x: jax.Array, return_intermediates: bool):
    rng = jax.random.PRNGKey(0)
    x, intermediates = some_fn_with_large_intermediates(x, rng)
    if return_intermediates:
        return x, intermediates
    else:
        return x


def main():
    x = jnp.asarray([1.0])
    fn_with_intermediates = some_outer_fn.lower(x, return_intermediates=True).compile()
    fn_without_intermediates = some_outer_fn.lower(x, return_intermediates=False).compile()
    from jaxlib.xla_extension import CompiledMemoryStats

    def _show(v: CompiledMemoryStats):
        attrs = [
            "generated_code_size_in_bytes",
            "argument_size_in_bytes",
            "output_size_in_bytes",
            "alias_size_in_bytes",
            "temp_size_in_bytes",
            "host_generated_code_size_in_bytes",
            "host_argument_size_in_bytes",
            "host_output_size_in_bytes",
            "host_alias_size_in_bytes",
            "host_temp_size_in_bytes",
            "serialized_hlo_proto",
        ]
        return {attr: getattr(v, attr) for attr in attrs}

    print("With intermediates:")
    print(f"- {_show(fn_with_intermediates.memory_analysis())}")
    print(f"- {fn_with_intermediates.cost_analysis()=}")
    print("Without intermediates:")
    print(f"- {_show(fn_without_intermediates.memory_analysis())}")
    print(f"- {fn_without_intermediates.cost_analysis()=}")


if __name__ == "__main__":
    main()
