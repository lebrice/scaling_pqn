from ast import TypeVar
from typing import Protocol

import flax
import flax.struct
import hydra_zen.typing
import jax
from gymnax import EnvState
from gymnax.environments.environment import Environment, EnvParams
from jaxtyping import PyTree

type HydraConfigFor[T] = hydra_zen.typing.Builds[type[T]]
type HydraPartialConfigFor[T] = hydra_zen.typing.PartialBuilds[type[T]]

type NetworkOutput = flax.struct.PyTreeNode
Obs = TypeVar("Obs", bound=PyTree[jax.Array], covariant=True)


class Network[NetworkOutput, Obs: jax.Array, Action: jax.Array](Protocol):
    def __call__[TEnvState: EnvState](
        self,
        env: Environment[TEnvState, EnvParams],
        env_state: TEnvState,
        obs: Obs,
        previous_h: NetworkOutput,
    ) -> tuple[Action, NetworkOutput]:
        """Given the environment state and the network output, return the next network output."""
        raise NotImplementedError
