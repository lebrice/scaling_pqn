import time
from typing import Any
from unittest.mock import Mock

import jax.numpy as jnp
import pytest

from scaling_pqn.conftest import config_name, overrides
from scaling_pqn.main import run, wandb_log

# todo: Could perhaps get the overrides to test with from a new pytest command-line option?
# For example pytest -x -v scaling_pqn/main_test.py --config_name config --overrides "algo=baseline NUM_ENVS=10"
# Then what would be the benefit of doing it through pytest vs just running the script?
# We just auto-set a lower number of steps / envs, turn off wandb logging, etc?
# Run tests for checkpointing, or other such things?


@pytest.mark.slow
@pytest.mark.parametrize(config_name.__name__, ["config"], indirect=True)
# @pytest.mark.parametrize(algo_config.__name__, ["fake_baseline"], indirect=True)
@pytest.mark.parametrize(
    overrides.__name__,
    [
        "data_parallel_devices=1 NUM_SEEDS=1 algo=gymnax env=cartpole algo.TOTAL_TIMESTEPS=10_000 algo.NUM_ENVS=100 algo.NUM_STEPS=10"
    ],
    indirect=True,
)
def test_main_loop(config_dict: dict[str, Any]):
    t0 = time.time()
    results = run(config_dict)
    print(results)
    t1 = time.time()
    print(f"Time taken: {t1 - t0:.2f} seconds")


def test_wandb_log():
    fake_run = Mock()
    wandb_log(fake_run, {"a": 1}, step=1, unstack=False)
    fake_run.log.assert_called_once_with({"a": 1}, step=1)

    fake_runs = [Mock(), Mock()]
    wandb_log(fake_runs, {"a": jnp.asarray([1, 2])}, step=1)
    fake_runs[0].log.assert_called_once_with({"a": 1}, step=1)
    fake_runs[1].log.assert_called_once_with({"a": 2}, step=1)

    fake_runs = [Mock(), Mock()]
    wandb_log(fake_runs, {"a": jnp.arange(2)}, step=jnp.asarray(1))
    fake_runs[0].log.assert_called_once_with({"a": 0}, step=1)
    fake_runs[1].log.assert_called_once_with({"a": 1}, step=1)

    fake_runs = [[Mock(), Mock(), Mock()], [Mock(), Mock(), Mock()]]
    wandb_log(fake_runs, {"a": jnp.arange(6).reshape(2, 3)}, step=jnp.asarray([1, 1]))
    fake_runs[0][0].log.assert_called_once_with({"a": 0}, step=1)
    fake_runs[0][1].log.assert_called_once_with({"a": 1}, step=1)
    fake_runs[0][2].log.assert_called_once_with({"a": 2}, step=1)
    fake_runs[1][0].log.assert_called_once_with({"a": 3}, step=1)
    fake_runs[1][1].log.assert_called_once_with({"a": 4}, step=1)
    fake_runs[1][2].log.assert_called_once_with({"a": 5}, step=1)
