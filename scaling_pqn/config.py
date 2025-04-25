import dataclasses
import functools
from ast import TypeVar
from typing import Literal

import flax
import flax.struct
import hydra_zen.typing
import jax
from gymnax import EnvState
from gymnax.environments.environment import Environment, EnvParams
from jaxtyping import PyTree
from xtils.jitpp import Static

from scaling_pqn.baseline import Baseline
from scaling_pqn.craftax_wrappers import Wrapper
from scaling_pqn.utils import MappingMixin, register_dataclass

# todo: maybe use pydantic?
# from pydantic import dataclasses


type HydraConfigFor[T] = hydra_zen.typing.Builds[type[T]]
type HydraPartialConfigFor[T] = hydra_zen.typing.PartialBuilds[type[T]]

type NetworkOutput = flax.struct.PyTreeNode
Obs = TypeVar("Obs", bound=PyTree[jax.Array], covariant=True)


# TODO: this doesn't actually have to be registered or have static annotation, every field will be static.
@register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class Config(MappingMixin):
    train_env: Environment[EnvState, EnvParams]
    train_env_params: EnvParams | None = None
    train_wrappers: dict[str, functools.partial[Wrapper]]

    test_env: Environment[EnvState, EnvParams]
    test_env_params: EnvParams | None = None
    test_wrappers: dict[str, functools.partial[Wrapper]]

    algo: functools.partial[Baseline]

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


# cs = ConfigStore.instance()
# cs.store("base_config", Config)
