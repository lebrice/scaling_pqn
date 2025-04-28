import jax
import jax.experimental
import jax.experimental.shard
import jax.experimental.shard_map
import jax.numpy as jnp
import wandb
from jax.sharding import AxisType, PartitionSpec, set_mesh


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


def step(
    actor: jax.Array,
    env: jax.Array,
):
    # if actor.shape == (1,):
    #     actor = actor[0]
    assert actor.shape == env.shape == (), (actor.shape, env.shape)
    return 100 * actor + env


def main():
    initial_state_fn = initial_state

    # base_rng = jax.random.key(42)

    # actor_rng, env_rng = jax.random.split(base_rng, 2)
    # print(f"Base: {initial_state_fn(actor_rng, env_rng)=}")
    # actor_rng = jax.random.key(123)
    # env_rng = jax.random.key(456)

    # print(
    #     f"Vmapped across actor rng: {jax.vmap(initial_state_fn, in_axes=(0, None))(jax.random.split(actor_rng, 3), env_rng)=}"
    # )
    # print(
    #     f"Vmapped across env rng: {jax.vmap(initial_state_fn, in_axes=(0, None))(jax.random.split(actor_rng, 3), env_rng)=}"
    # )
    # print(
    #     f"Vmapped across both: {jax.vmap(initial_state_fn, in_axes=(0, 0))(jax.random.split(actor_rng, 3), jax.random.split(env_rng, 3))=}"
    # )
    # print(
    #     f"Vmap of Vmap: {
    #         jax.vmap(
    #             jax.vmap(initial_state_fn, in_axes=(None, 0), axis_name='batch'),
    #             in_axes=(0, None),
    #             axis_name='seeds',
    #         )(jax.random.split(actor_rng, 3), jax.random.split(env_rng, 3))
    #     =}"
    # )
    base_seed = 42
    num_seeds = 1
    seeds = base_seed + jnp.arange(num_seeds)
    data_parallel_devices = jax.device_count()

    mesh = jax.make_mesh(
        (num_seeds, data_parallel_devices),
        axis_names=("seed", "batch"),
        axis_types=(AxisType.Explicit, AxisType.Explicit),
    )
    set_mesh(mesh)

    # note: seems to behave differently with jax.random.PRNGKey vs jax.random.key because of its shape?
    actor_rngs = jax.vmap(jax.random.key)(jnp.arange(num_seeds))
    env_rngs = jax.vmap(
        lambda a_i: jax.vmap(lambda b_i: jax.random.fold_in(a_i, b_i))(
            jnp.arange(data_parallel_devices)
        )
    )(actor_rngs)

    # actor_rngs = jnp.arange(4)
    # env_rngs = jax.vmap(jax.random.split, in_axes=(0, None))(actor_rngs, data_parallel_devices)
    print(f"{actor_rngs.shape=}")
    print(f"{env_rngs.shape=}")

    # actor_rngs = reshard(actor_rngs, PartitionSpec("seed"))
    # env_rngs = reshard(env_rngs, PartitionSpec("seed", "batch"))
    print(f"{jax.typeof(actor_rngs)=}")
    print(f"{jax.typeof(env_rngs)=}")

    initial_state_fn = jax.experimental.shard_map.shard_map(
        # The initial_state function takes a single seed for model and env.
        # Here we create a function that *could* take in everything at full shape.
        jax.vmap(jax.vmap(initial_state, in_axes=(None, 0)), in_axes=(0, 0)),
        mesh=mesh,
        in_specs=(PartitionSpec("seed"), PartitionSpec("seed", "batch")),
        out_specs=(PartitionSpec("seed"), PartitionSpec("seed", "batch")),  # noqa
    )

    actors, envs = initial_state_fn(actor_rngs, env_rngs)
    print(f"{jax.typeof(actors)=}")
    print(f"{jax.typeof(envs)=}")
    # a = jnp.arange(num_seeds)
    # b = jax.vmap(lambda a_i: (a_i + 1) * jnp.arange(0, 40, 10))(a)
    # print(f"{a=}")
    # print(f"{b=}")
    # set_mesh(mesh)

    # a = reshard(a, PartitionSpec("seed"))
    # jax.debug.visualize_array_sharding(a)

    _runs = [
        wandb.init(project="multiple_run", name="parent", reinit="create_new")
        for i, seed in enumerate(seeds)
    ]

    # b = reshard(b, PartitionSpec("seed", "batch"))
    # jax.debug.visualize_array_sharding(b)

    step_fn = jax.experimental.shard_map.shard_map(
        jax.vmap(jax.vmap(step, in_axes=(None, 0)), in_axes=(0, 0)),
        mesh=mesh,
        in_specs=(PartitionSpec("seed"), PartitionSpec("seed", "batch")),
        out_specs=(PartitionSpec("seed", "batch")),  # noqa
    )
    out = step_fn(actors, envs)
    print(f"{jax.typeof(out)=}")
    jax.debug.visualize_array_sharding(out)


if __name__ == "__main__":
    main()
