import jax
import jax.numpy as jnp
import numpy
import pytest

from scaling_pqn.utils import vmap_positionals


def some_fn(x: jax.Array, a: int) -> jax.Array:
    return x + a


def test_cant_vmap_only_positional_arguments():
    # Would be nice to only vmap along the positional arguments, but whatever.
    x = jnp.arange(3)
    with pytest.raises(
        ValueError,
        match=(
            r"vmap was requested to map its argument along axis 0, "
            r"which implies that its rank should be at least 1, "
            r"but is only 0 \(its shape is \(\)\)"
        ),
    ):
        jax.vmap(some_fn, in_axes=(0,))(x, a=1)


def test_vmap_positionals():
    x = jnp.arange(3)
    numpy.testing.assert_array_equal(vmap_positionals(some_fn, in_axes=(0,))(x, a=1), x + 1)


def test_vmap_positionals_jit():
    def some_fn_with_static_kwarg(x: jax.Array, a: int) -> jax.Array:
        if a % 2 == 0:
            return x + a
        return x - a

    fn = jax.jit(some_fn_with_static_kwarg, static_argnames="a")
    x = jnp.arange(3)
    y = jnp.asarray([-1, 0, 1])
    numpy.testing.assert_array_equal(vmap_positionals(fn, in_axes=(0,))(x, a=1), y)
