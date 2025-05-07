import dataclasses
import functools
from typing import Literal

import hydra_zen.typing
from gymnax import EnvState
from gymnax.environments.environment import Environment, EnvParams
from typing_extensions import TypeVar
from xtils.jitpp import Static

from scaling_pqn.baseline import Baseline
from scaling_pqn.craftax_wrappers import FixUserWarning
from scaling_pqn.utils import MappingMixin, register_dataclass

# todo: maybe use pydantic?
# from pydantic import dataclasses


type HydraConfigFor[T] = hydra_zen.typing.Builds[type[T]]
type HydraPartialConfigFor[T] = hydra_zen.typing.PartialBuilds[type[T]]

Algo = TypeVar("Algo", bound=Baseline, default=Baseline)


# TODO: this doesn't actually have to be registered or have static annotation, every field will be static.
@register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class Config[Algo: Baseline](MappingMixin):
    algo: functools.partial[Algo]

    env: Environment[EnvState, EnvParams]
    env_params: EnvParams | None = None

    test_env: Environment[EnvState, EnvParams]
    test_env_params: EnvParams | None = None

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

    log_level: Static[int] = 2

    jit: Static[bool] = False
    """Whether to use JIT compilation for the initial_state and step functions.

    Jitting can take as much as 10 minutes sometimes, so for quick debugging, set this to False.
    """

    def instantiate_algo(self, **kwargs) -> Algo:
        """Instantiate the algo from the config."""
        algo = self.algo(
            env=FixUserWarning(self.env),
            env_params=self.env_params or self.env.default_params,
            test_env=FixUserWarning(self.test_env),
            test_env_params=self.test_env_params or self.test_env.default_params,
            **kwargs,
        )
        assert isinstance(algo, Baseline)
        return algo


# cs = ConfigStore.instance()
# cs.store("base_config", Config)
