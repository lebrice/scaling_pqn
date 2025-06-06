import einops
from gymnax import EnvParams
import gymnax
import gymnax.environments.spaces
import jax
import flax.linen as nn
import jax.numpy as jnp

from scaling_pqn.atari_wrappers import JaxLogEnvPoolWrapper
from scaling_pqn.networks.network import NetworkOutput, QNetworkOutput
from flax.training.train_state import TrainState

from scaling_pqn.networks.rnn import TrainStateWithBatchStats


class CnnNetworkOutput(QNetworkOutput):
    q_values: jax.Array
    action: jax.Array


class CNN(nn.Module):
    norm_type: str = "layer_norm"

    @nn.compact
    def __call__(self, x: jnp.ndarray, train: bool):
        if self.norm_type == "layer_norm":
            normalize = lambda x: nn.LayerNorm()(x)
        elif self.norm_type == "batch_norm":
            normalize = lambda x: nn.BatchNorm(use_running_average=not train)(x)
        else:
            normalize = lambda x: x
        x = nn.Conv(
            32,
            kernel_size=(8, 8),
            strides=(4, 4),
            padding="VALID",
            kernel_init=nn.initializers.he_normal(),
        )(x)
        x = normalize(x)
        x = nn.relu(x)
        x = nn.Conv(
            64,
            kernel_size=(4, 4),
            strides=(2, 2),
            padding="VALID",
            kernel_init=nn.initializers.he_normal(),
        )(x)
        x = normalize(x)
        x = nn.relu(x)
        x = nn.Conv(
            64,
            kernel_size=(3, 3),
            strides=(1, 1),
            padding="VALID",
            kernel_init=nn.initializers.he_normal(),
        )(x)
        x = normalize(x)
        x = nn.relu(x)
        x = x.reshape((x.shape[0], -1))
        x = nn.Dense(512, kernel_init=nn.initializers.he_normal())(x)
        x = normalize(x)
        x = nn.relu(x)
        return x


class CnnQNetwork(nn.Module):
    action_dim: int
    norm_type: str = "layer_norm"
    norm_input: bool = False

    @nn.compact
    def __call__(self, x: jax.Array, train: bool):
        # x = jnp.transpose(x, (0, 2, 3, 1))
        assert isinstance(x, jax.Array), x
        x = einops.rearrange(x, "... c h w -> ... h w c")
        if self.norm_input:
            x = nn.BatchNorm(use_running_average=not train)(x)
        else:
            # dummy normalize input for global compatibility
            x_dummy = nn.BatchNorm(use_running_average=not train)(x)
            x = x / 255.0
        x = CNN(norm_type=self.norm_type)(x, train)
        x = nn.Dense(self.action_dim)(x)
        return x

    def get_action(
        self,
        obs: jax.Array,
        done: jax.Array,
        last_network_output: NetworkOutput,
        train_state: TrainStateWithBatchStats,
        train: bool = False,
    ):
        q_vals = self.apply(
            {
                "params": train_state.params,
                "batch_stats": train_state.batch_stats,
            },
            obs,
            train=train,
        )
        assert isinstance(q_vals, jax.Array)
        action = jnp.argmax(q_vals, axis=-1)
        return action, CnnNetworkOutput(q_values=q_vals, action=action)

    def initialize_carry_2(
        self,
        rng: jax.Array,
        env: JaxLogEnvPoolWrapper,
        env_params: EnvParams,
    ):
        """Initialize the "carry" (dataclass) used when stepping through the env with scan."""
        # could eventually need a network seed for this init (in addition to the env seed?)
        num_envs = env.num_envs
        action_space = env.action_space(env_params)
        assert isinstance(action_space, gymnax.environments.spaces.Discrete)
        return CnnNetworkOutput(
            q_values=jnp.zeros((num_envs, action_space.n), dtype=jnp.float32),
            action=jnp.zeros((num_envs,), dtype=jnp.int32),
        )
