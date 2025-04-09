import shlex

import hydra
import jax
import numpy as np
import pytest
import rich
from hydra import compose, initialize
from tensor_regression import TensorRegressionFixture
from tensor_regression.stats import get_simple_attributes

from scaling_pqn.baseline import make_train
from scaling_pqn.config import Config

jax.config.update("jax_compilation_cache_dir", "/tmp/jax_cache")
jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
jax.config.update(
    "jax_persistent_cache_enable_xla_caches", "xla_gpu_per_fusion_autotune_cache_dir"
)

# 1. initialize will add config_path the config search path within the context
# 2. The module with your configs should be importable.
#    it needs to have a __init__.py (can be empty).
# 3. THe config path is relative to the file calling initialize (this file)\


@pytest.fixture
def overrides(request: pytest.FixtureRequest):
    # The 'param' attribute on the request fixture is only set when using parametrize with indirect=True.
    default_overrides = ["WANDB_MODE=disabled"]
    overrides_list_or_str: str | list[str] = getattr(request, "param", default_overrides)
    if isinstance(overrides_list_or_str, str):
        return shlex.split(overrides_list_or_str)
    return overrides_list_or_str


def test_config_doesnt_have_unexpected_keys(overrides: list[str]):
    # We want > 1 update for testing.
    with initialize(version_base=None, config_path="./configs"):
        # config is relative to a module
        cfg = compose(config_name="baseline.yaml", overrides=overrides)
        # Try to instantiate this dataclass from the dict contents. If it works, then great.
        config = hydra.utils.instantiate(cfg)
        assert isinstance(config, Config)


@pytest.fixture
def config_name(request: pytest.FixtureRequest):
    # The 'param' attribute on the request fixture is only set when using parametrize with indirect=True.
    default_config_name = "baseline"
    config_name_param = getattr(request, "param", default_config_name)
    assert isinstance(config_name_param, str)
    return config_name_param


@pytest.fixture
def config(config_name: str, overrides: list[str]):
    # We want > 1 update for testing.
    with initialize(version_base=None, config_path="./configs"):
        # config is relative to a module
        cfg = compose(config_name=config_name, overrides=overrides)
        config = hydra.utils.instantiate(cfg)
        assert isinstance(config, Config)
        yield config


# This just says, "use the same function to get the simple attributes for both numpy arrays and jax arrays".
get_simple_attributes.register(jax.Array, get_simple_attributes.dispatch(np.ndarray))


@pytest.mark.parametrize(
    "overrides",
    [
        "NUM_ENVS=10 NUM_STEPS=100 NUM_MINIBATCHES=2 TOTAL_TIMESTEPS=1_000",
        # "NUM_ENVS=128 NUM_STEPS=100 TOTAL_TIMESTEPS=10_000",
    ],
    indirect=True,
)
@pytest.mark.parametrize("seed", [23])
def test_result_doesnt_change(
    config: Config, seed: int, tensor_regression: TensorRegressionFixture
):
    rich.print(config)
    train_fn = make_train(config)
    result = train_fn(jax.random.key(seed))
    rich.print(result)
    flattened_result = dict(
        (".".join(map(str, key)), v) for key, v in jax.tree.flatten_with_path(result)[0]
    )

    tensor_regression.check(flattened_result)
