import dataclasses
import functools
import time

import chex
import hydra
import hydra_zen
import jax
import jax.numpy as jnp
import pytest
import rich
from hydra import compose, initialize
from jax import Array
from omegaconf import DictConfig
from tensor_regression import TensorRegressionFixture

from scaling_pqn.baseline import AlgoConfig, Baseline, CustomTrainState, Metrics, RunnerState
from scaling_pqn.conftest import algo_config, config_name, flatten_dict, overrides
from scaling_pqn.utils import get_mesh_axis_size, register_dataclass


@register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class FakeBaseline(Baseline):
    """Fake algorithms for testing purposes."""

    def initial_state(self, rng: Array, env_seed: chex.PRNGKey | None = None):
        jax.debug.print("Fake initial_state with rng {} and env_seed {}", rng, env_seed)
        return super().initial_state(rng, env_seed)

    def get_test_metrics(self, train_state: CustomTrainState, rng: Array):
        rng_a, rng_b = jax.random.split(rng, 2)
        jax.debug.print("Fake get_test_metrics at timestep {}", train_state.timesteps)

        return {
            "returned_episode": jnp.ones(1),
            "returned_episode_lengths": jax.random.randint(
                rng_a,
                shape=(self.config.TEST_NUM_ENVS,),
                minval=1,
                maxval=self.config.TEST_NUM_STEPS,
            ).mean(),
            "returned_episode_returns": jax.random.uniform(
                rng_b, shape=(self.config.TEST_NUM_ENVS,)
            ).mean(),
        }

    def update_step(
        self, runner_state: RunnerState, _unused_update_index: Array
    ) -> tuple[RunnerState, Metrics]:
        steps_per_iter = (
            self.config.NUM_ENVS * self.config.NUM_STEPS * (get_mesh_axis_size("batch") or 1)
        )
        runner_state = dataclasses.replace(
            runner_state,
            train_state=dataclasses.replace(
                runner_state.train_state,
                params=jax.tree.map(lambda v: v + 1, runner_state.train_state.params),
                timesteps=runner_state.train_state.timesteps + steps_per_iter,
                step=runner_state.train_state.step + 1,
            ),
        )
        metrics = runner_state.test_metrics
        jax.debug.print("Fake update step {}", _unused_update_index)
        return runner_state, metrics


# todo: really weird to have the config point to the algo and the algo to the config.
@register_dataclass
@hydra_zen.hydrated_dataclass(target=FakeBaseline.from_config, frozen=True, kw_only=True)
class FakeBaselineConfig(AlgoConfig): ...


@pytest.mark.parametrize(config_name.__name__, ["config"], indirect=True)
@pytest.mark.parametrize(algo_config.__name__, ["fake_baseline", "baseline"], indirect=True)
@pytest.mark.parametrize(
    overrides.__name__,
    [
        "algo.config.NUM_ENVS=10 algo.config.NUM_STEPS=10 algo.config.NUM_MINIBATCHES=2 algo.config.TOTAL_TIMESTEPS=100",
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
            assert isinstance(config, dict | DictConfig)
            assert isinstance(config["algo"], functools.partial)
            algo = config["algo"]()
            assert isinstance(algo, Baseline)
            assert isinstance(algo.config, AlgoConfig)

    @pytest.mark.parametrize("seed", [23])
    @pytest.mark.parametrize("jit", [True, False], ids=["jit", "no_jit"])
    def test_result_is_reproducible(
        self,
        algo: Baseline,
        algo_config: str,
        seed: int,
        tensor_regression: TensorRegressionFixture,
        jit: bool,
    ):
        rich.print(algo.config)
        assert False, (algo_config, type(algo))
        train_fn = algo.train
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
