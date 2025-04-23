import jax
import jax.experimental
import jax.experimental.shard
import jax.experimental.shard_map
from gymnax.environments.environment import (  # noqa
    Environment,
    EnvParams,
    EnvState,
    TEnvParams,
    TEnvState,
)
from jax.sharding import (
    PartitionSpec,
    set_mesh,  # noqa  # noqa
)


def initial_state(
    actor_rng: jax.Array,
    env_rng: jax.Array,
):
    return 100 * jax.random.uniform(actor_rng) + 5 * jax.random.uniform(env_rng)


def main():
    initial_state_fn = initial_state

    base_rng = jax.random.key(42)

    actor_rng, env_rng = jax.random.split(base_rng, 2)
    # actor_rng = jax.random.key(123)
    # env_rng = jax.random.key(456)

    print(f"Base: {initial_state_fn(actor_rng, env_rng)=}")
    print(
        f"Vmapped across actor rng: {jax.vmap(initial_state_fn, in_axes=(0, None))(jax.random.split(actor_rng, 3), env_rng)=}"
    )
    print(
        f"Vmapped across env rng: {jax.vmap(initial_state_fn, in_axes=(0, None))(jax.random.split(actor_rng, 3), env_rng)=}"
    )
    print(
        f"Vmapped across both: {jax.vmap(initial_state_fn, in_axes=(0, 0))(jax.random.split(actor_rng, 3), jax.random.split(env_rng, 3))=}"
    )
    print(
        f"Vmap of Vmap: {
            jax.vmap(
                jax.vmap(initial_state_fn, in_axes=(None, 0), axis_name='batch'),
                in_axes=(0, None),
                axis_name='seeds',
            )(jax.random.split(actor_rng, 3), jax.random.split(env_rng, 3))
        =}"
    )

    # NUM_SEEDS = 1

    mesh = jax.make_mesh((jax.device_count(),), axis_names=("batch"))
    initial_state_fn = jax.experimental.shard_map.shard_map(
        jax.vmap(initial_state_fn, in_axes=(0, 0)),
        mesh=mesh,
        in_specs=(PartitionSpec(), PartitionSpec("batch")),
        out_specs=(PartitionSpec("batch")),  # noqa
    )

    # initial_state_fn = jax.vmap(initial_state_fn)
    actor_rngs = jax.device_put(actor_rng, jax.NamedSharding(mesh, PartitionSpec()))
    print(jax.typeof(actor_rngs))
    env_rngs = jax.random.split(env_rng, jax.device_count())

    # base_rngs = jax.random.split(base_rng, NUM_SEEDS)

    # actor_rngs = base_rngs
    # env_rngs = jax.vmap(jax.random.split, in_axes=(0, None))(base_rngs, jax.device_count())

    print(
        f"Shard-mapped: {
            initial_state_fn(
                actor_rngs,
                env_rngs,
            )
        }="
    )


if __name__ == "__main__":
    main()
