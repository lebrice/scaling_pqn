import logging
import shlex
from pathlib import Path
from typing import Any

import hydra
import jax
import numpy as np
import omegaconf
import pytest
from hydra import compose, initialize
from tensor_regression.stats import get_simple_attributes

from scaling_pqn.baseline import Baseline
from scaling_pqn.config import Config

logger = logging.getLogger(__name__)


@pytest.fixture
def original_datadir(original_datadir: Path):
    repo_package_dir = Path(__file__).parent
    rel_path = original_datadir.relative_to(repo_package_dir)
    return repo_package_dir.parent / ".regression_files" / rel_path


# todo: unsure if we should use this or not.
@pytest.fixture(autouse=True)
def setup_jax_compilation_cache():
    jax.config.update("jax_compilation_cache_dir", "/tmp/jax_cache")
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
    jax.config.update(
        "jax_persistent_cache_enable_xla_caches", "xla_gpu_per_fusion_autotune_cache_dir"
    )


# This just says, "use the same function to get the simple attributes for both numpy arrays and jax arrays".
get_simple_attributes.register(jax.Array, get_simple_attributes.dispatch(np.ndarray))


def flatten_dict(d: dict[str, Any]):
    return dict((".".join(map(str, key)), v) for key, v in jax.tree.flatten_with_path(d)[0])


@pytest.fixture
def algo_config(request: pytest.FixtureRequest):
    # The 'param' attribute on the request fixture is only set when using parametrize with indirect=True.
    default_algo_config = "baseline"
    algo_config_param = getattr(request, "param", default_algo_config)
    assert isinstance(algo_config_param, str)
    return algo_config_param


@pytest.fixture
def overrides(
    request: pytest.FixtureRequest,
    algo_config: str,
):
    # The 'param' attribute on the request fixture is only set when using parametrize with indirect=True.
    default_overrides = [f"algo={algo_config}"] if algo_config else []
    default_overrides += ["wandb_mode=disabled"]
    overrides_list_or_str: str | list[str] = getattr(request, "param", default_overrides)
    if isinstance(overrides_list_or_str, str):
        return shlex.split(overrides_list_or_str)
    return overrides_list_or_str


@pytest.fixture
def config_name(request: pytest.FixtureRequest):
    # The 'param' attribute on the request fixture is only set when using parametrize with indirect=True.
    default_config_name = "config"
    config_name_param = getattr(request, "param", default_config_name)
    assert isinstance(config_name_param, str)
    return config_name_param


@pytest.fixture
def config_dict(config_name: str, overrides: list[str]):
    # We want > 1 update for testing.
    with initialize(version_base=None, config_path="./configs"):
        # config is relative to a module
        logger.info(f"Creating config with overrides: {overrides}")
        config_dict = compose(config_name=config_name, overrides=overrides)

        config_dict = omegaconf.OmegaConf.to_container(config_dict, resolve=True)
        assert isinstance(config_dict, dict)
        yield config_dict


@pytest.fixture
def config(config_dict: dict[str, Any]):
    config = hydra.utils.instantiate(config_dict)
    assert isinstance(config, Config)
    return config


@pytest.fixture
def algo(config: Config):
    algo = config.instantiate_algo()
    assert isinstance(algo, Baseline)
    return algo


# @pytest.fixture
# def algo_config(algo: Baseline):
#     return algo.config
