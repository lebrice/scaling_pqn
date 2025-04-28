import operator
import jax
import jax.experimental
import jax.experimental.shard
import jax.experimental.shard_map
import jax.numpy as jnp
import numpy as np
from scaling_pqn.slurm_env import SlurmDistributedEnv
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


def step(actor_and_env: tuple[jax.Array, jax.Array], input: jax.Array):
    actor, env = actor_and_env
    new_actor = actor + input
    new_env = env - input
    return (new_actor, new_env), (actor + env)


def update_step(
    actor_and_env: tuple[jax.Array, jax.Array],
    step_index: int | jax.Array,
):
    actor, env = actor_and_env
    # if actor.shape == (1,):
    #     actor = actor[0]
    assert actor.shape == env.shape == (), (actor.shape, env.shape)
    (actor, env), inner_outs = jax.lax.scan(step, init=(actor, env), xs=jnp.arange(5), length=5)
    out = 100 * jax.lax.pmean(inner_outs, axis_name="batch")
    return (actor, env), out


SLURM_ENV = SlurmDistributedEnv.current()


def main():
    if SLURM_ENV:
        jax.distributed.initialize()
    base_seed = 42
    num_seeds = 1

    data_parallel_devices = min(jax.device_count(), 2)

    initial_state_fn = initial_state
    seeds = base_seed + np.arange(num_seeds)

    runs: list = [
        wandb.init(
            project="jax_distributed_debug",
            name=f"debug_{i}",
            reinit="create_new",
            config={"seed": seed},
        )
        for i, seed in enumerate(seeds)
    ]

    mesh = jax.make_mesh(
        (num_seeds, data_parallel_devices),
        axis_names=("seed", "batch"),
        axis_types=(AxisType.Explicit, AxisType.Explicit),
    )
    actor_rngs = jax.vmap(jax.random.key)(seeds)
    env_rngs = jax.vmap(jax.vmap(jax.random.fold_in, in_axes=(None, 0)), in_axes=(0, 0))(
        actor_rngs, jnp.arange(data_parallel_devices)
    )
    print(f"{actor_rngs.shape=}")
    print(f"{env_rngs.shape=}")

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

    step_fn = jax.experimental.shard_map.shard_map(
        jax.vmap(jax.vmap(update_step, in_axes=(None, 0)), in_axes=(0, 0)),
        mesh=mesh,
        in_specs=((PartitionSpec("seed"), PartitionSpec("seed", "batch")), PartitionSpec()),
        out_specs=(
            (PartitionSpec("seed", "batch"), PartitionSpec("seed", "batch")),
            PartitionSpec("seed", "batch"),
        ),
    )

    actors_and_envs = (actors, envs)
    for step_index in range(10):
        print(f"step {step_index}")
        actors_and_envs, outs = update_step(actors_and_envs, step_index)
        print(f"{jax.typeof(outs)=}")
        for i, run in enumerate(runs):
            (actor, env), out = jax.tree.map(operator.itemgetter(i), (actors_and_envs, outs))
            run.log({"actor": actor, "env": env, "out": out}, step=step_index)

    if SLURM_ENV:
        jax.distributed.shutdown()


if __name__ == "__main__":
    main()
