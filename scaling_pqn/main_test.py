import time
from typing import Any

import omegaconf
import pytest

from scaling_pqn.conftest import overrides
from scaling_pqn.main import main

# todo: Could perhaps get the overrides to test with from a new pytest command-line option?
# For example pytest -x -v scaling_pqn/main_test.py --config_name config --overrides "algo=baseline num_envs=10"
# Then what would be the benefit of doing it through pytest vs just running the script?
# We just auto-set a lower number of steps / envs, turn off wandb logging, etc?
# Run tests for checkpointing, or other such things?


@pytest.mark.slow
# @pytest.mark.parametrize(config_name.__name__, ["config"], indirect=True)
# @pytest.mark.parametrize(algo_config.__name__, ["gymnax"], indirect=True)
@pytest.mark.parametrize(
    overrides.__name__,
    [
        (
            "seed=123 num_seeds=1 data_parallel_devices=2 "
            "algo=gymnax env=cartpole "
            "algo.total_timesteps=1_000 algo.num_minibatches=2 "
            "algo.num_envs=10 algo.test_num_envs=10 "
            "algo.num_steps=500 algo.test_num_steps=500 "
        ),
        # "data_parallel_devices=1 num_seeds=2 algo=gymnax env=cartpole algo.total_timesteps=1_000 algo.num_envs=10 algo.num_steps=10 algo.num_minibatches=2",
    ],
    indirect=True,
)
def test_main_loop(config_dict: dict[str, Any]):
    t0 = time.time()
    results = main(omegaconf.DictConfig(config_dict))
    print(results)
    t1 = time.time()
    print(f"Time taken: {t1 - t0:.2f} seconds")
