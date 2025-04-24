import dataclasses

from hydra_zen.typing import PartialBuilds
from xtils.jitpp import Static

from scaling_pqn.baseline import Baseline
from scaling_pqn.utils import MappingMixin, register_dataclass


@register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class Config(MappingMixin):
    algo: PartialBuilds[type[Baseline]]

    SEED: Static[int]
    NUM_SEEDS: Static[int]
    ENTITY: Static[str]

    SAVE_PATH: Static[str]
    PROJECT: Static[str]

    # ALG_NAME: Static[str]
    # WANDB_LOG_ALL_SEEDS: Static[bool]
