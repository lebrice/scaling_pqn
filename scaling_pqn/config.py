import dataclasses
from ast import TypeVar
from collections.abc import Callable
from typing import Literal, Protocol

import flax
import flax.struct
import hydra_zen.typing
import jax
from gymnax import EnvState
from gymnax.environments.environment import Environment, EnvParams
from jaxtyping import PyTree
from xtils.jitpp import Static

from scaling_pqn.baseline import AlgoConfig
from scaling_pqn.utils import MappingMixin, register_dataclass

# todo: maybe use pydantic?
# from pydantic import dataclasses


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


# TODO: this doesn't actually have to be registered or have static annotation, every field will be static.
@register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class Config(MappingMixin):
    algo: AlgoConfig

    data_parallel_devices: Static[int] = 1
    """How many devices to use for data parallelism within a single run.

    Each device gets different env_seed in initial_state.
    """

    SEED: Static[int]
    NUM_SEEDS: Static[int]

    SAVE_PATH: Static[str]

    WANDB_MODE: Static[Literal["disabled", "online", "offline"]]
    PROJECT: Static[str]
    ENTITY: Static[str]
    LOG_LEVEL: Static[int] = 2

    jit: Static[bool] = False
    """Whether to use JIT compilation for the initial_state and step functions.

    Jitting can take as much as 10 minutes sometimes, so for quick debugging, set this to False.
    """

    train_env: HydraConfigFor[Environment]
    train_wrappers: dict[str, Callable[[Environment], Environment]]

    test_env: HydraConfigFor[Environment]
    test_wrappers: dict[str, hydra_zen.typing.PartialBuilds[Callable[[Environment], Environment]]]

    # todo: Refine this type a bit to have a generic Network with known methods to get action + network output for given env state
    # and previous network output, etc.
    network: HydraPartialConfigFor[Network]

    # ALG_NAME: Static[str]
    # WANDB_LOG_ALL_SEEDS: Static[bool]
