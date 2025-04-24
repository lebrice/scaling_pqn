import dataclasses
import typing
from typing import Literal

from hydra_zen.typing import PartialBuilds
from xtils.jitpp import Static

from scaling_pqn.utils import MappingMixin, register_dataclass

if typing.TYPE_CHECKING:
    from scaling_pqn.baseline import Baseline


@register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class Config(MappingMixin):
    algo: PartialBuilds[type["Baseline"]]

    SEED: Static[int]
    NUM_SEEDS: Static[int]
    ENTITY: Static[str]

    SAVE_PATH: Static[str]
    PROJECT: Static[str]

    # ALG_NAME: Static[str]
    # WANDB_LOG_ALL_SEEDS: Static[bool]


@register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class AlgoConfig(MappingMixin):
    TOTAL_TIMESTEPS: Static[int]
    NUM_STEPS: Static[int]
    NUM_ENVS: Static[int]
    TOTAL_TIMESTEPS_DECAY: Static[int]
    NUM_MINIBATCHES: Static[int]
    NUM_EPOCHS: Static[int]
    # todo: should it be outside the algo config?
    ENV_NAME: Static[str]

    EPS_START: float
    EPS_FINISH: float
    EPS_DECAY: Static[float]
    EPS_TEST: float
    LR: float
    NORM_TYPE: Static[Literal["layer_norm", "batch_norm"] | None]
    NORM_INPUT: bool
    TEST_NUM_ENVS: Static[int]
    TEST_INTERVAL: float
    MAX_GRAD_NORM: float
    LAMBDA: float
    GAMMA: float
    WANDB_MODE: Static[Literal["disabled", "online", "offline"]]

    # Fields specificic to this file (compared to pqn_gymnax)
    USE_OPTIMISTIC_RESETS: Static[bool]
    MEMORY_WINDOW: Static[int]

    OPTIMISTIC_RESET_RATIO: int
    TEST_NUM_STEPS: int

    REW_SCALE: float = 1.0
    # network options:
    HIDDEN_SIZE: int = 128
    NUM_LAYERS: int = 2
    NUM_RNN_LAYERS: int = 1
    NORM_INPUT: bool = False
    ADD_LAST_ACTION: bool = False

    LR_LINEAR_DECAY: Static[bool] = False
    LOG_ACHIEVEMENTS: Static[bool] = False
    TEST_DURING_TRAINING: Static[bool] = False

    def __post_init__(self):
        assert (self.NUM_STEPS * self.NUM_ENVS) % self.NUM_MINIBATCHES == 0, (
            "NUM_MINIBATCHES must divide NUM_STEPS*NUM_ENVS"
        )

    @property
    def NUM_UPDATES(self) -> int:
        # NOTE: slightly different from the original that does a // b // c
        return int(self.TOTAL_TIMESTEPS // (self.NUM_ENVS * self.NUM_STEPS))

    @property
    def NUM_UPDATES_DECAY(self) -> int:
        return int(self.TOTAL_TIMESTEPS_DECAY // (self.NUM_ENVS * self.NUM_STEPS))
