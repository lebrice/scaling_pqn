import time

import pytest

from scaling_pqn.baseline_test import FakeBaseline
from scaling_pqn.conftest import algo_config, config_name, overrides
from scaling_pqn.main import main_loop

# todo: Could perhaps get the overrides to test with from a new pytest command-line option?
# For example pytest -x -v scaling_pqn/main_test.py --config_name config --overrides "algo=baseline NUM_ENVS=10"
# Then what would be the benefit of doing it through pytest vs just running the script?
# We just auto-set a lower number of steps / envs, turn off wandb logging, etc?
# Run tests for checkpointing, or other such things?


@pytest.mark.parametrize(config_name.__name__, ["config"], indirect=True)
@pytest.mark.parametrize(algo_config.__name__, ["fake_baseline"], indirect=True)
@pytest.mark.parametrize(
    overrides.__name__, ["algo.config.TOTAL_TIMESTEPS=1_000_000"], indirect=True
)
def test_main_loop(algo: FakeBaseline):
    t0 = time.time()
    results = main_loop(algo, config=algo.config)
    print(results)
    t1 = time.time()
    print(f"Time taken: {t1 - t0:.2f} seconds")
