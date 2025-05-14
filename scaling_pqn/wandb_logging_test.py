from unittest.mock import Mock

import jax.numpy as jnp

from scaling_pqn.wandb_logging import wandb_log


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
