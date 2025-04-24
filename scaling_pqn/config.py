import dataclasses
from typing import Literal

from xtils.jitpp import Static

from scaling_pqn.baseline import AlgoConfig
from scaling_pqn.utils import MappingMixin, register_dataclass

# todo: maybe use pydantic?
# from pydantic import dataclasses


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

    # ALG_NAME: Static[str]
    # WANDB_LOG_ALL_SEEDS: Static[bool]
