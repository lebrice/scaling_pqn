import dataclasses
from pathlib import Path
from typing import Any, Literal, overload

from xtils.jitpp import Static

from scaling_pqn.utils import register_dataclass


@register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class Config:
    SEED: Static[int]
    NUM_SEEDS: Static[int]
    TOTAL_TIMESTEPS: Static[int]
    NUM_STEPS: Static[int]
    NUM_ENVS: Static[int]
    TOTAL_TIMESTEPS_DECAY: Static[int]
    NUM_MINIBATCHES: Static[int]
    NUM_EPOCHS: Static[int]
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
    ENTITY: Static[str]
    PROJECT: Static[str]
    WANDB_MODE: Static[Literal["disabled", "online", "offline"]]
    ALG_NAME: Static[str]
    SAVE_PATH: Static[str]
    WANDB_LOG_ALL_SEEDS: Static[bool]

    # Fields specificic to this file (compared to pqn_gymnax)
    USE_OPTIMISTIC_RESETS: Static[bool]
    MEMORY_WINDOW: Static[int]

    # todo: move these out of here.
    OPTIMISTIC_RESET_RATIO: int
    TEST_NUM_STEPS: int

    REW_SCALE: float = 1.0
    # network options:
    HIDDEN_SIZE: int = 128
    NUM_LAYERS: int = 2
    NUM_RNN_LAYERS: int = 1
    NORM_INPUT: bool = False
    ADD_LAST_ACTION: int = False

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

    @overload
    def get[T](self, key: str) -> Any: ...

    @overload
    def get[T](self, key: str, default: T) -> T: ...
    def get[T](
        self, key: str, default: T | dataclasses._MISSING_TYPE = dataclasses.MISSING
    ) -> T | Any:
        if default is dataclasses.MISSING:
            return getattr(self, key)
        return getattr(self, key, default)

    def __getitem__(self, key: str):
        return getattr(self, key)

    def keys(self):
        return dataclasses.asdict(self).keys()

    def values(self):
        return dataclasses.asdict(self).values()

    def items(self):
        return dataclasses.asdict(self).items()


baseline = Config(
    # experiment params
    NUM_SEEDS=1,
    SEED=0,
    # if  hyperparameters tuning
    # wandb params
    WANDB_MODE="disabled",  # set to online to activate wandb
    ENTITY="",
    PROJECT="",
    WANDB_LOG_ALL_SEEDS=False,  # will log all the vmapped seeds separetely
    # where to save the params (if None, will not save)
    SAVE_PATH=Path("logs/baseline").resolve(),
    ALG_NAME="pqn_rnn",
    TOTAL_TIMESTEPS=int(1e9),
    TOTAL_TIMESTEPS_DECAY=int(
        1e9
    ),  # will be used for decay functions, in case you want to test for less timesteps and keep decays same
    NUM_ENVS=1024,  # parallel environments
    MEMORY_WINDOW=0,  # steps of previous episode added in the rnn training horizon
    NUM_STEPS=128,  # steps per environment in each update
    EPS_START=1.0,
    EPS_FINISH=0.005,
    EPS_DECAY=0.1,  # ratio of total updates
    NUM_MINIBATCHES=4,  # minibatches per epoch
    NUM_EPOCHS=4,  # minibatches per epoch
    # Network-related options:
    NORM_INPUT=True,
    NORM_TYPE="batch_norm",  # layer_norm or batch_norm
    HIDDEN_SIZE=512,
    NUM_LAYERS=1,
    NUM_RNN_LAYERS=1,
    ADD_LAST_ACTION=True,  # adds last action to the input of the rnn
    LR=0.0003,
    MAX_GRAD_NORM=0.5,
    LR_LINEAR_DECAY=True,
    REW_SCALE=1.0,
    GAMMA=0.99,
    LAMBDA=0.5,
    # env specific
    ENV_NAME="Craftax-Symbolic-v1",
    USE_OPTIMISTIC_RESETS=True,
    OPTIMISTIC_RESET_RATIO=16,
    LOG_ACHIEVEMENTS=False,
    # evaluation
    TEST_DURING_TRAINING=True,
    TEST_INTERVAL=0.01,  # in terms of total updates
    TEST_NUM_ENVS=512,
    TEST_NUM_STEPS=10000,
    EPS_TEST=0.00,  # 0 for greedy policy
)


def get_config():
    return Config(
        # experiment params
        NUM_SEEDS=1,
        SEED=0,
        # if  hyperparameters tuning
        HYP_TUNE=False,
        # wandb params
        WANDB_MODE="disabled",  # set to online to activate wandb
        ENTITY="",
        PROJECT="",
        WANDB_LOG_ALL_SEEDS=False,  # will log all the vmapped seeds separetely
        # where to save the params (if None, will not save)
        SAVE_PATH="./models",
        ALG_NAME="pqn_rnn",
        TOTAL_TIMESTEPS=int(1e9),
        TOTAL_TIMESTEPS_DECAY=int(
            1e9
        ),  # will be used for decay functions, in case you want to test for less timesteps and keep decays same
        NUM_ENVS=1024,  # parallel environments
        MEMORY_WINDOW=0,  # steps of previous episode added in the rnn training horizon
        NUM_STEPS=128,  # steps per environment in each update
        EPS_START=1.0,
        EPS_FINISH=0.005,
        EPS_DECAY=0.1,  # ratio of total updates
        NUM_MINIBATCHES=4,  # minibatches per epoch
        NUM_EPOCHS=4,  # minibatches per epoch
        NORM_INPUT=True,
        NORM_TYPE="batch_norm",  # layer_norm or batch_norm
        HIDDEN_SIZE=512,
        NUM_LAYERS=1,
        NUM_RNN_LAYERS=1,
        ADD_LAST_ACTION=True,  # adds last action to the input of the rnn
        LR=0.0003,
        MAX_GRAD_NORM=0.5,
        LR_LINEAR_DECAY=True,
        REW_SCALE=1.0,
        GAMMA=0.99,
        LAMBDA=0.5,
        # env specific
        ENV_NAME="Craftax-Symbolic-v1",
        USE_OPTIMISTIC_RESETS=True,
        OPTIMISTIC_RESET_RATIO=16,
        LOG_ACHIEVEMENTS=False,
        # evaluation
        TEST_DURING_TRAINING=True,
        TEST_INTERVAL=0.01,  # in terms of total updates
        TEST_NUM_ENVS=512,
        TEST_NUM_STEPS=10000,
        EPS_TEST=0.00,  # 0 for greedy policy
    )
