import time

import hydra
import jax
import pytest
import rich
from hydra import compose, initialize
from tensor_regression import TensorRegressionFixture

from scaling_pqn.baseline import make_train
from scaling_pqn.config import Config
from scaling_pqn.conftest import config_name, flatten_dict, overrides


@pytest.mark.parametrize(config_name.__name__, ["baseline"], indirect=True)
@pytest.mark.parametrize(
    overrides.__name__,
    [
        "NUM_ENVS=10 NUM_STEPS=10 NUM_MINIBATCHES=2 TOTAL_TIMESTEPS=100",
        # "NUM_ENVS=128 NUM_STEPS=100 TOTAL_TIMESTEPS=10_000",
    ],
    indirect=True,
)
class TestBaseline:
    def test_config_doesnt_have_unexpected_keys(self, config_name: str, overrides: list[str]):
        # We want > 1 update for testing.
        with initialize(version_base=None, config_path="./configs"):
            # config is relative to a module
            cfg = compose(config_name=config_name, overrides=overrides)
            # Try to instantiate this dataclass from the dict contents. If it works, then great.
            config = hydra.utils.instantiate(cfg)
            assert isinstance(config, Config)

    @pytest.mark.parametrize("seed", [23])
    @pytest.mark.parametrize("jit", [True, False], ids=["jit", "no_jit"])
    def test_result_is_reproducible(
        self, config: Config, seed: int, tensor_regression: TensorRegressionFixture, jit: bool
    ):
        rich.print(config)
        train_fn = make_train(config)
        rng = jax.random.key(seed)
        if jit:
            t0 = time.time()
            train_fn = jax.jit(train_fn).lower(rng).compile()
            time_to_jit = time.time() - t0
            print(f"Took {time_to_jit} seconds to Jit the training fn.")

        result = train_fn(rng)
        flat_results = flatten_dict(result)
        # note: The `get_simple_attributes` function tries to call `min` on the rngkey arrays which raises an error,
        # so we remove them here before running the regression test.
        _flat_results_rngkeys = {k: v for k, v in flat_results.items() if k.endswith("rng")}
        flat_results_no_rngkeys = {k: v for k, v in flat_results.items() if not k.endswith("rng")}
        tensor_regression.check(flat_results_no_rngkeys)
