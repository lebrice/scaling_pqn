from typing import Protocol, TypeAlias, TypeVar

import flax
import flax.struct
import hydra_zen.typing
import jax
from flax.training.train_state import TrainState
from jaxtyping import PyTree

T = TypeVar("T")

HydraConfigFor: TypeAlias = hydra_zen.typing.Builds[type[T]]
HydraPartialConfigFor: TypeAlias = hydra_zen.typing.PartialBuilds[type[T]]

Obs = TypeVar("Obs", bound=PyTree[jax.Array], covariant=True)

NetworkOutput = flax.struct.PyTreeNode

NetworkOutputT = TypeVar("NetworkOutputT")


class QNetworkOutput(NetworkOutput):
    q_values: jax.Array
    action: jax.Array


class Network(Protocol[NetworkOutputT]):
    def get_action(
        self,
        obs: jax.Array,
        done: jax.Array,
        last_network_output: NetworkOutputT,
        train_state: TrainState,
        train: bool = False,
    ) -> tuple[jax.Array, NetworkOutputT]:
        raise NotImplementedError()
