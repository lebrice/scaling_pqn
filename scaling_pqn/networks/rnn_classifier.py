from collections.abc import Sequence
from typing import Literal

import flax.linen as nn
import jax
import jax.numpy as jnp

from scaling_pqn.networks.layers import BatchRenorm
from scaling_pqn.networks.rnn import ScannedRNN

# todo: double-check, what's the max reward at any given step?
CRAFTAX_MAX_RETURN = 226


def hl_gauss_transform(
    min_value: float,
    max_value: float,
    num_bins: int,
    sigma: float,
):
    """Histogram loss transform for a normal distribution."""
    support = jnp.linspace(min_value, max_value, num_bins + 1, dtype=jnp.float32)

    def transform_to_probs(target: jax.Array) -> jax.Array:
        cdf_evals = jax.scipy.special.erf((support - target) / (jnp.sqrt(2) * sigma))
        z = cdf_evals[-1] - cdf_evals[0]
        bin_probs = cdf_evals[1:] - cdf_evals[:-1]
        return bin_probs / z

    def transform_from_probs(probs: jax.Array) -> jax.Array:
        centers = (support[:-1] + support[1:]) / 2
        return jnp.sum(probs * centers)

    return transform_to_probs, transform_from_probs


class RNNClassifierQNetwork(nn.Module):
    """RNN Q-network that uses the cross-entropy loss instead of MSE."""

    min_value: float
    max_value: float
    num_bins: int  # number of bins for the histogram loss transform
    sigma: float  # width of the gaussian in the histogram loss transform

    action_dim: int
    hidden_size: int = 512
    num_layers: int = 4
    num_rnn_layers: int = 1
    norm_input: bool = False
    norm_type: Literal["layer_norm", "batch_norm"] | None = "layer_norm"
    dueling: bool = False
    add_last_action: bool = False

    @nn.compact
    def __call__(
        self,
        hidden: Sequence[tuple[jax.Array, jax.Array]],
        x: jax.Array,
        done: jax.Array,
        last_action: jax.Array,
        train: bool = False,
    ):
        # unused.
        to_probs, from_probs = hl_gauss_transform(
            min_value=self.min_value,
            max_value=self.max_value,
            num_bins=self.num_bins,
            sigma=self.sigma,
        )

        if self.norm_type == "layer_norm":
            normalize = lambda x: nn.LayerNorm()(x)  # noqa
        elif self.norm_type == "batch_norm":
            normalize = lambda x: BatchRenorm(use_running_average=not train)(x)  # noqa
        else:
            normalize = lambda x: x  # noqa

        if self.norm_input:
            x = BatchRenorm(use_running_average=not train)(x)
        else:
            # dummy normalize input in any case for global compatibility
            x_dummy = BatchRenorm(use_running_average=not train)(x)  # noqa (actually changes something?)

        for _layer_index in range(self.num_layers):
            x = nn.Dense(self.hidden_size)(x)
            x = normalize(x)
            x = nn.relu(x)

        # add last action to the input of the rnn
        if self.add_last_action:
            last_action = jax.nn.one_hot(last_action, self.action_dim)
            x = jnp.concatenate([x, last_action], axis=-1)

        new_hidden: list[tuple[jax.Array, jax.Array]] = []
        # NOTE: shouldn't this be some sort of scan?
        for i in range(self.num_rnn_layers):
            rnn_in = (x, done)
            hidden_aux, x = ScannedRNN()(hidden[i], rnn_in)
            new_hidden.append(hidden_aux)

        q_vals = nn.DenseGeneral((self.action_dim, self.num_bins))(x)

        return new_hidden, q_vals

    def initialize_carry(self, *batch_size: int):
        return [
            ScannedRNN.initialize_carry(self.hidden_size, *batch_size)
            for _ in range(self.num_rnn_layers)
        ]
