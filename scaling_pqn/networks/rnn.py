"""Seems to be taken from https://github.com/MichaelTMatthews/Craftax_Baselines/blob/main/ppo_rnn.py#L40"""

from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any, Literal

import chex
import flax.linen as nn
import gymnax
import gymnax.environments.spaces
import jax
import jax.numpy as jnp
import numpy as np
from flax.training.train_state import TrainState
from gymnax import EnvParams, EnvState
from gymnax.environments.environment import Environment

from scaling_pqn.craftax_wrappers import BatchEnvWrapper
from scaling_pqn.networks.layers import BatchRenorm
from scaling_pqn.utils import get_mesh_axis_size, register_dataclass


class TrainStateWithBatchStats(TrainState):
    batch_stats: Any


@register_dataclass
@dataclass(frozen=True, kw_only=True)
class RnnNetworkOutput:
    action: jax.Array
    hidden: list[tuple[jax.Array, jax.Array]]
    q_values: jax.Array


class ScannedRNN(nn.Module):
    dtype: jnp.dtype = jnp.bfloat16

    @partial(
        nn.scan,
        variable_broadcast="params",
        in_axes=0,
        out_axes=0,
        split_rngs={"params": False},
    )
    @nn.compact
    def __call__(self, carry: tuple[jax.Array, jax.Array], x: tuple[jax.Array, jax.Array]):
        """Applies the module."""
        rnn_state = carry
        ins, resets = x
        hidden_size = rnn_state[0].shape[-1]

        init_rnn_state = self.initialize_carry(hidden_size, *resets.shape, dtype=self.dtype)
        resets_mask = resets[:, np.newaxis]
        rnn_state = jax.tree.map(
            lambda init, old: jnp.where(resets_mask, init, old),
            init_rnn_state,
            rnn_state,
        )

        new_rnn_state, y = nn.OptimizedLSTMCell(hidden_size, dtype=self.dtype)(rnn_state, ins)
        return new_rnn_state, y

    @staticmethod
    def initialize_carry(hidden_size, *batch_size, dtype: jnp.dtype | None = None):
        # Use a dummy key since the default state init fn is just zeros.
        # TODO: Don't use a dummy key, and instead vmap on this function to initialize the carry for multiple envs.
        return nn.OptimizedLSTMCell(hidden_size, parent=None, dtype=dtype).initialize_carry(
            jax.random.PRNGKey(0), (*batch_size, hidden_size)
        )


def get_action_dims[TEnvParams: EnvParams](
    env: Environment[EnvState, TEnvParams], env_params: TEnvParams
) -> int:
    return env.action_space(env_params).n


@register_dataclass
class RNNQNetwork(nn.Module):
    action_dim: int
    hidden_size: int = 512
    num_layers: int = 4
    num_rnn_layers: int = 1
    norm_input: bool = False
    norm_type: Literal["layer_norm", "batch_norm"] | None = "layer_norm"
    dueling: bool = False
    add_last_action: bool = False
    dtype: jnp.dtype = jnp.bfloat16

    @nn.compact
    def __call__(
        self,
        hidden: Sequence[tuple[jax.Array, jax.Array]],
        x: jax.Array,
        done: jax.Array,
        last_action: jax.Array,
        train: bool = False,
    ):
        # FIXME:
        axis_name = "batch" if get_mesh_axis_size("batch") else None
        # axis_name = "batch"
        if self.norm_type == "layer_norm":
            normalize = lambda x: nn.LayerNorm(dtype=self.dtype, axis_name=axis_name)(x)  # noqa
        elif self.norm_type == "batch_norm":
            normalize = lambda x: BatchRenorm(  # noqa
                dtype=self.dtype, use_running_average=not train, axis_name=axis_name
            )(x)
        else:
            normalize = lambda x: x  # noqa

        if self.norm_input:
            x = BatchRenorm(dtype=self.dtype, use_running_average=not train, axis_name=axis_name)(
                x
            )
        else:
            # dummy normalize input in any case for global compatibility
            x_dummy = BatchRenorm(  # noqa
                dtype=self.dtype, use_running_average=not train, axis_name=axis_name
            )(x)  # noqa (actually changes something?)

        for _layer_index in range(self.num_layers):
            x = nn.Dense(self.hidden_size, dtype=self.dtype)(x)
            x = normalize(x)
            x = nn.relu(x)

        # add last action to the input of the rnn
        if self.add_last_action:
            last_action = jax.nn.one_hot(last_action, self.action_dim)
            x = jnp.concatenate([x, last_action], axis=-1)

        new_hidden: list[tuple[jax.Array, jax.Array]] = []
        # NOTE: shouldn't this be some sort of scan?
        # TODO: I don't actually understand the network architecture.

        for i in range(self.num_rnn_layers):
            rnn_in = (x, done)
            # Shard_map issue:
            # Exception: Scan carry input and output got mismatched replication types [None, None] and [{'batch'}, {'batch'}].
            hidden_aux, x = ScannedRNN(dtype=self.dtype)(hidden[i], rnn_in)
            new_hidden.append(hidden_aux)

        q_vals = nn.Dense(self.action_dim, dtype=self.dtype)(x)

        return new_hidden, q_vals

    def get_action(
        self,
        obs: jax.Array,
        done: jax.Array,
        last_action: jax.Array,
        last_network_output: RnnNetworkOutput,
        train_state: TrainStateWithBatchStats,
        train: bool = False,
    ):
        _obs = obs[np.newaxis]  # (1 (dummy time), num_envs, obs_size)
        _done = done[np.newaxis]  # (1 (dummy time), num_envs)
        _last_action = last_action[np.newaxis]  # (1 (dummy time), num_envs)
        hs = last_network_output.hidden
        # (num_envs, hidden_size), (1, num_envs, num_actions)
        new_hs, q_vals = self.apply(
            {
                "params": train_state.params,
                "batch_stats": train_state.batch_stats,
            },
            hs,
            _obs,
            _done,
            _last_action,
            train=train,
        )
        assert isinstance(q_vals, jax.Array)
        q_vals = q_vals.squeeze(axis=0)  # (num_envs, num_actions) remove the time dim
        action = q_vals.argmax(axis=-1)

        network_output = RnnNetworkOutput(
            action=action,
            hidden=new_hs,
            q_values=q_vals,
        )
        return action, network_output

    def initialize_carry(self, *batch_size: int):
        return [
            ScannedRNN.initialize_carry(self.hidden_size, *batch_size, dtype=self.dtype)
            for _ in range(self.num_rnn_layers)
        ]

    def initialize_carry_2(
        self,
        rng: chex.PRNGKey,
        env: BatchEnvWrapper,
        env_params: EnvParams,
    ):
        """Initialize the "carry" (dataclass) used when stepping through the env with scan."""
        # could eventually need a network seed for this init (in addition to the env seed?)
        num_envs = env.num_envs

        action_space = env.action_space(env_params)
        assert isinstance(action_space, gymnax.environments.spaces.Discrete), action_space
        assert action_space.shape == (num_envs,)
        action_space.dtype = jnp.int32  # to avoid UserWarning.
        action = action_space.sample(rng)

        return RnnNetworkOutput(
            hidden=[
                nn.OptimizedLSTMCell(
                    self.hidden_size, parent=None, dtype=self.dtype
                ).initialize_carry(rng, input_shape=(num_envs, self.hidden_size))
                for _layer_index in range(self.num_rnn_layers)
            ],
            action=jnp.zeros_like(action),
            q_values=jnp.zeros_like(
                action, shape=(*action.shape, action_space.n), dtype=self.dtype
            ),
        )
