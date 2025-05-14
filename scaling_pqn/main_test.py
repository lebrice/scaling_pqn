import time
from typing import Any

import omegaconf
import pytest

from scaling_pqn.conftest import overrides
from scaling_pqn.main import main

# todo: Could perhaps get the overrides to test with from a new pytest command-line option?
# For example pytest -x -v scaling_pqn/main_test.py --config_name config --overrides "algo=baseline NUM_ENVS=10"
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
            "SEED=123 NUM_SEEDS=1 data_parallel_devices=2 "
            "algo=gymnax env=cartpole "
            "algo.TOTAL_TIMESTEPS=1_000 algo.NUM_MINIBATCHES=2 "
            "algo.NUM_ENVS=10 algo.TEST_NUM_ENVS=10 "
            "algo.NUM_STEPS=500 algo.TEST_NUM_STEPS=500 "
        ),
        # "data_parallel_devices=1 NUM_SEEDS=2 algo=gymnax env=cartpole algo.TOTAL_TIMESTEPS=1_000 algo.NUM_ENVS=10 algo.NUM_STEPS=10 algo.NUM_MINIBATCHES=2",
    ],
    indirect=True,
)
def test_main_loop(config_dict: dict[str, Any]):
    t0 = time.time()
    results = main(omegaconf.DictConfig(config_dict))
    print(results)
    t1 = time.time()
    print(f"Time taken: {t1 - t0:.2f} seconds")
