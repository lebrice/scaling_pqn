"""
This script uses BatchRenorm for more effective batch normalization in long training runs.
"""

import copy
import dataclasses
import os
import sys
import time
from functools import partial
from typing import Any, NamedTuple, TypedDict

import chex
import hydra
import jax
import jax.numpy as jnp
import numpy as np
import optax
import rich
import rich.pretty
from craftax.craftax_env import make_craftax_env_from_name
from craftax_wrappers import BatchEnvWrapper, LogWrapper, OptimisticResetVecEnvWrapper
from flax.training.train_state import TrainState
from flax.traverse_util import flatten_dict, unflatten_dict
from gymnax import EnvParams, EnvState
from hydra.core.config_store import ConfigStore
from omegaconf import OmegaConf
from safetensors.flax import load_file, save_file
from xtils.jitpp import Static

import wandb
from scaling_pqn.config import Config
from scaling_pqn.networks.rnn import RNNQNetwork
from scaling_pqn.utils import register_dataclass, scan_with_progress

cs = ConfigStore.instance()
# cs.store("base_config", Config)


@register_dataclass
@dataclasses.dataclass(frozen=True)
class Transition:
    last_hs: list[tuple[jax.Array, jax.Array]]
    obs: jax.Array
    action: jax.Array
    reward: jax.Array
    done: chex.Array
    last_done: chex.Array
    last_action: jax.Array
    q_vals: jax.Array


class CustomTrainState(TrainState):
    batch_stats: Any
    timesteps: int = 0
    n_updates: int = 0
    grad_steps: int = 0


class ExplorationState(NamedTuple):
    hs: list[tuple[jax.Array, jax.Array]]
    obs: jax.Array
    done: jax.Array
    action: jax.Array
    env_state: EnvState
    # rng: chex.PRNGKey

    @classmethod
    def init(
        cls,
        env_key: chex.PRNGKey,
        env: Static[BatchEnvWrapper | OptimisticResetVecEnvWrapper],
        env_params: Static[EnvParams],
        network: Static[RNNQNetwork],
        num_envs: Static[int],
    ):
        # rng, env_key = jax.random.split(rng)
        _initial_obs, _initial_env_state = env.reset(env_key, env_params)
        return ExplorationState(
            hs=network.initialize_carry(num_envs),
            obs=_initial_obs,
            done=jnp.zeros((num_envs), dtype=bool),
            action=jnp.zeros((num_envs), dtype=int),
            env_state=_initial_env_state,
            # rng=rng,
        )


class Metrics(TypedDict):
    td_loss: jax.Array
    qvals: jax.Array
    discount: jax.Array
    returned_episode: jax.Array
    returned_episode_lengths: jax.Array
    returned_episode_returns: jax.Array
    timestep: jax.Array


class RunnerState(NamedTuple):
    train_state: CustomTrainState
    memory_transitions: Transition  # (removed)
    expl_state: ExplorationState
    test_metrics: dict | None  # why is this in here?
    rng: chex.PRNGKey


def make_train(config: Config):
    # config["NUM_UPDATES"] = config["TOTAL_TIMESTEPS"] // config["NUM_STEPS"] // config["NUM_ENVS"]
    # config["NUM_UPDATES_DECAY"] = (
    #     config["TOTAL_TIMESTEPS_DECAY"] // config["NUM_STEPS"] // config["NUM_ENVS"]
    # )
    assert (config.NUM_STEPS * config.NUM_ENVS) % config.NUM_MINIBATCHES == 0, (
        "NUM_MINIBATCHES must divide NUM_STEPS*NUM_ENVS"
    )

    basic_env = make_craftax_env_from_name(config.ENV_NAME, not config.USE_OPTIMISTIC_RESETS)
    env_params = basic_env.default_params
    log_env = LogWrapper(basic_env)
    if config.USE_OPTIMISTIC_RESETS:
        env = OptimisticResetVecEnvWrapper(
            log_env,
            num_envs=config.NUM_ENVS,
            reset_ratio=min(config.OPTIMISTIC_RESET_RATIO, config.NUM_ENVS),
        )
        test_env = OptimisticResetVecEnvWrapper(
            log_env,
            num_envs=config.TEST_NUM_ENVS,
            reset_ratio=min(config.OPTIMISTIC_RESET_RATIO, config.TEST_NUM_ENVS),
        )
    else:
        env = BatchEnvWrapper(log_env, num_envs=config.NUM_ENVS)
        test_env = BatchEnvWrapper(log_env, num_envs=config.TEST_NUM_ENVS)

    # epsilon-greedy exploration
    return lambda rng: train(
        rng,
        env=env,
        env_params=env_params,
        test_env=test_env,
        config=config,
    )


# @jit
def train(
    rng: chex.PRNGKey,
    env: Static[OptimisticResetVecEnvWrapper | BatchEnvWrapper],
    env_params: Static[EnvParams],
    test_env: Static[OptimisticResetVecEnvWrapper | BatchEnvWrapper],
    config: Config,
):
    assert (config["NUM_STEPS"] * config["NUM_ENVS"]) % config["NUM_MINIBATCHES"] == 0, (
        "NUM_MINIBATCHES must divide NUM_STEPS*NUM_ENVS"
    )

    original_rng = rng[0] if rng.shape != () else rng
    eps_scheduler = optax.linear_schedule(
        config.EPS_START,
        config.EPS_FINISH,
        # (config["EPS_DECAY"]) * config["NUM_UPDATES_DECAY"],
        int(config.EPS_DECAY * config.NUM_UPDATES_DECAY),
    )

    lr_scheduler = optax.linear_schedule(
        init_value=config["LR"],
        end_value=1e-20,
        transition_steps=(
            config.NUM_UPDATES_DECAY * config["NUM_MINIBATCHES"] * config["NUM_EPOCHS"]
        ),
    )
    lr = lr_scheduler if config.get("LR_LINEAR_DECAY", False) else config["LR"]

    # INIT NETWORK AND OPTIMIZER
    network = RNNQNetwork(
        action_dim=env.action_space(env_params).n,
        hidden_size=config.get("HIDDEN_SIZE", 128),
        num_layers=config.get("NUM_LAYERS", 2),
        num_rnn_layers=config.get("NUM_RNN_LAYERS", 1),
        norm_type=config["NORM_TYPE"],
        norm_input=config.get("NORM_INPUT", False),
        add_last_action=config.get("ADD_LAST_ACTION", False),
    )
    # create_agent_fn = lambda rng: create_agent(
    rng, _rng = jax.random.split(rng)
    train_state = create_agent(
        rng,
        env=env,
        env_params=env_params,
        network=network,
        lr=lr,
        max_grad_norm=config.MAX_GRAD_NORM,
    )

    # TRAINING LOOP

    rng, _rng = jax.random.split(rng)
    test_metrics = get_test_metrics(
        train_state,
        _rng,
        config=config,
        network=network,
        test_env=test_env,
        env_params=env_params,
    )

    rng, _rng = jax.random.split(rng)
    # obs, env_state = env.reset(_rng, env_params)
    # init_dones = jnp.zeros((config.NUM_ENVS), dtype=bool)
    # init_action = jnp.zeros((config.NUM_ENVS), dtype=int)
    # init_hs = network.initialize_carry(config.NUM_ENVS)
    # expl_state = (init_hs, obs, init_dones, init_action, env_state)
    expl_state = ExplorationState.init(
        _rng, env=env, env_params=env_params, network=network, num_envs=config.NUM_ENVS
    )

    # step randomly to have the initial memory window
    rng, _rng = jax.random.split(rng)
    env_steps_per_loop_iteration = config["NUM_ENVS"] * config["NUM_STEPS"]

    (expl_state, rng), memory_transitions = scan_with_progress(
        lambda expl_state_and_rng, _update_index: _random_step(
            expl_state_and_rng,
            _update_index,
            train_state=train_state,
            env=env,
            env_params=env_params,
            network=network,
            config=config,
        ),
        init=(expl_state, _rng),
        xs=jnp.arange(config.MEMORY_WINDOW + config.NUM_STEPS),
        length=config.MEMORY_WINDOW + config.NUM_STEPS,
        desc="Collecting initial random transitions",
        disable=not (jax.process_index() == 0 and sys.stdout.isatty()),
        unit_scale=env_steps_per_loop_iteration,
        unit="Environment steps",
    )

    # train
    rng, _rng = jax.random.split(rng)
    runner_state = RunnerState(train_state, memory_transitions, expl_state, test_metrics, _rng)

    env_steps_per_loop_iteration = config["NUM_ENVS"] * config["NUM_STEPS"]
    # todo: this doesn't include the other devices if we're in a device mesh though.
    # if in_shard_map_context:
    #     env_steps_per_loop_iteration = jax.lax.psum(env_steps_per_loop_iteration, axis_name="batch")
    current_epoch = runner_state[0].timesteps // env_steps_per_loop_iteration

    runner_state, metrics = scan_with_progress(
        lambda _runner_state, _update_index: _update_step(
            _runner_state,
            _update_index,
            network=network,
            config=config,
            env=env,
            test_env=test_env,
            env_params=env_params,
            eps_scheduler=eps_scheduler,
            original_rng=original_rng,
        ),
        init=runner_state,
        xs=jnp.arange(current_epoch, config.NUM_UPDATES),
        length=config["NUM_UPDATES"],
        # progress bar args:
        initial=current_epoch,
        total=config["NUM_UPDATES"],
        disable=not (jax.process_index() == 0 and sys.stdout.isatty()),
        unit_scale=env_steps_per_loop_iteration,
        unit="Environment steps",
        desc="Training...",
    )

    return {"runner_state": runner_state, "metrics": metrics}


# @jit
def get_test_metrics(
    train_state: CustomTrainState,
    rng: chex.PRNGKey,
    *,
    config: Config,
    network: Static[RNNQNetwork],
    test_env: Static[OptimisticResetVecEnvWrapper | BatchEnvWrapper],
    env_params: Static[EnvParams],
):
    if not config.get("TEST_DURING_TRAINING", False):
        return None

    rng, _rng = jax.random.split(rng)
    init_obs, env_state = test_env.reset(_rng, env_params)
    init_done = jnp.zeros((config["TEST_NUM_ENVS"]), dtype=bool)
    init_action = jnp.zeros((config["TEST_NUM_ENVS"]), dtype=int)
    init_hs = network.initialize_carry(config["TEST_NUM_ENVS"])  # (n_envs, hs_size)
    step_state = (
        ExplorationState(init_hs, init_obs, init_done, init_action, env_state),
        _rng,
    )
    step_state, infos = jax.lax.scan(
        lambda expl_state_and_rng, _step_index: _greedy_env_step(
            expl_state_and_rng,
            _step_index,
            config=config,
            network=network,
            train_state=train_state,
            test_env=test_env,
            env_params=env_params,
        ),
        init=step_state,
        xs=jnp.arange(config.TEST_NUM_STEPS),
        length=config.TEST_NUM_STEPS,
    )
    # return mean of done infos
    # todo: this `returned_episode` will always have a mean of 1 where it is non-zero
    done_infos = jax.tree.map(
        lambda x: jnp.mean(x, where=infos["returned_episode"]),
        infos,
    )
    return done_infos


# todo: understand why this is a different function (does basically the same as step_env no?)
def _greedy_env_step(
    step_state: tuple[ExplorationState, chex.PRNGKey],
    _unused_step_index: jax.Array,
    config: Config,
    network: RNNQNetwork,
    train_state: CustomTrainState,
    test_env: OptimisticResetVecEnvWrapper | BatchEnvWrapper,
    env_params: EnvParams,
):
    expl_state, rng = step_state
    # hs, last_obs, last_done, last_action, env_state, rng = step_state
    hs = expl_state.hs
    last_obs = expl_state.obs
    last_done = expl_state.done
    last_action = expl_state.action
    env_state = expl_state.env_state
    rng, rng_a, rng_s = jax.random.split(rng, 3)
    _obs = last_obs[np.newaxis]  # (1 (dummy time), num_envs, obs_size)
    _done = last_done[np.newaxis]  # (1 (dummy time), num_envs)
    _last_action = last_action[np.newaxis]  # (1 (dummy time), num_envs)
    new_hs, q_vals = network.apply(
        {
            "params": train_state.params,
            "batch_stats": train_state.batch_stats,
        },
        hs,
        _obs,
        _done,
        _last_action,
        train=False,
    )  # (num_envs, hidden_size), (1, num_envs, num_actions)
    assert isinstance(q_vals, jax.Array)
    q_vals = q_vals.squeeze(axis=0)  # (num_envs, num_actions) remove the time dim

    # Simplification:
    # new_action = jax.vmap(test_env.action_space(env_params).sample)(
    #     jax.random.split(rng_a, config.TEST_NUM_ENVS)
    # )

    eps = jnp.full(config.TEST_NUM_ENVS, config.EPS_TEST)
    new_action = jax.vmap(eps_greedy_exploration)(
        jax.random.split(rng_a, config["TEST_NUM_ENVS"]), q_vals, eps
    )
    # todo: there's a bug here with which rng seed is used.
    new_obs, new_env_state, reward, new_done, info = test_env.step(
        rng_s, env_state, new_action, env_params
    )
    step_state = ExplorationState(new_hs, new_obs, new_done, new_action, new_env_state), rng
    return step_state, info


# @jit
def _random_step(
    carry: tuple[ExplorationState, chex.PRNGKey],
    _unused_step_index: jax.Array,
    *,
    train_state: CustomTrainState,
    network: Static[RNNQNetwork],
    config: Config,
    env: Static[OptimisticResetVecEnvWrapper | BatchEnvWrapper],
    env_params: Static[EnvParams],
):
    expl_state, rng = carry
    hs, last_obs, last_done, last_action, env_state = expl_state
    rng, rng_a, rng_s = jax.random.split(rng, 3)
    assert isinstance(rng, jax.Array)

    _obs = last_obs[np.newaxis]  # (1 (dummy time), num_envs, obs_size)
    _done = last_done[np.newaxis]  # (1 (dummy time), num_envs)
    _last_action = last_action[np.newaxis]  # (1 (dummy time), num_envs)
    new_hs, q_vals = network.apply(
        {
            "params": train_state.params,
            "batch_stats": train_state.batch_stats,
        },
        hs,
        _obs,
        _done,
        _last_action,
        train=False,
    )  # (num_envs, hidden_size), (1, num_envs, num_actions)
    assert isinstance(q_vals, jax.Array)
    q_vals = q_vals.squeeze(axis=0)  # (num_envs, num_actions) remove the time dim
    _rngs = jax.random.split(rng_a, config["NUM_ENVS"])

    # Simplification:
    # eps = jnp.full(config["NUM_ENVS"], 1.0)  # random actions
    # new_action = jax.vmap(eps_greedy_exploration)(_rngs, q_vals, eps)
    new_action = jax.vmap(env.action_space(env_params).sample)(_rngs)
    assert isinstance(new_action, jax.Array)

    new_obs, new_env_state, reward, new_done, info = env.step(
        rng_s, env_state, new_action, env_params
    )
    transition = Transition(
        last_hs=hs,
        obs=last_obs,
        action=new_action,
        reward=config.REW_SCALE * reward,
        done=new_done,
        last_done=last_done,
        last_action=last_action,
        q_vals=q_vals,
    )
    expl_state = ExplorationState(
        hs=new_hs,
        obs=new_obs,
        done=new_done,
        action=new_action,
        env_state=new_env_state,
    )
    return (expl_state, rng), transition


# @jit
def _update_step(
    runner_state: RunnerState,
    _unused_update_index: jax.Array,
    *,
    network: Static[RNNQNetwork],
    config: Config,
    eps_scheduler: Static[optax.Schedule],
    env: Static[OptimisticResetVecEnvWrapper | BatchEnvWrapper],
    test_env: Static[OptimisticResetVecEnvWrapper | BatchEnvWrapper],
    env_params: Static[EnvParams],
    original_rng: jax.Array,
) -> tuple[RunnerState, Metrics]:
    # train_state, memory_transitions, expl_state, test_metrics, rng = runner_state
    train_state = runner_state.train_state
    memory_transitions = runner_state.memory_transitions
    expl_state = runner_state.expl_state
    test_metrics = runner_state.test_metrics
    rng = runner_state.rng

    # SAMPLE PHASE
    # step the env
    rng, _rng = jax.random.split(rng)
    (expl_state, rng), (transitions, infos) = jax.lax.scan(
        lambda expl_state_and_rng, _unused_step_index: _step_env(
            expl_state_and_rng,
            _unused_step_index,
            train_state=train_state,
            env=env,
            env_params=env_params,
            eps_scheduler=eps_scheduler,
            config=config,
            network=network,
        ),
        init=(expl_state, _rng),
        xs=jnp.arange(config.NUM_STEPS),
        length=config.NUM_STEPS,
    )

    train_state = train_state.replace(
        timesteps=train_state.timesteps + config["NUM_STEPS"] * config["NUM_ENVS"]
    )  # update timesteps count

    # insert the transitions into the memory
    memory_transitions = jax.tree.map(
        lambda x, y: jnp.concatenate([x[config["NUM_STEPS"] :], y], axis=0),
        memory_transitions,
        transitions,
    )

    # NETWORKS UPDATE
    rng, _rng = jax.random.split(rng)
    (train_state, rng), (loss, qvals) = jax.lax.scan(
        lambda train_state_and_rng, _epoch_index: _learn_epoch(
            train_state_and_rng,
            _epoch_index,
            memory_transitions=memory_transitions,
            network=network,
            config=config,
        ),
        init=(train_state, rng),
        xs=jnp.arange(config.NUM_EPOCHS),
        length=config.NUM_EPOCHS,
    )

    train_state = train_state.replace(n_updates=train_state.n_updates + 1)
    train_metrics = {
        "env_step": train_state.timesteps,
        "update_steps": train_state.n_updates,
        "grad_steps": train_state.grad_steps,
        "td_loss": loss.mean(),
        "qvals": qvals.mean(),
    }
    done_infos = jax.tree.map(
        lambda x: jnp.mean(x, where=infos["returned_episode"]),
        infos,
    )
    train_metrics.update(done_infos)

    if config.TEST_DURING_TRAINING:
        rng, _rng = jax.random.split(rng)
        test_metrics = jax.lax.cond(
            train_state.n_updates % int(config.NUM_UPDATES * config.TEST_INTERVAL) == 0,
            lambda _: get_test_metrics(
                train_state,
                _rng,
                config=config,
                network=network,
                test_env=test_env,
                env_params=env_params,
            ),
            lambda _: test_metrics,
            operand=None,
        )
        # metrics.update({f"test_{k}": v for k, v in test_metrics.items()})

    # remove achievement metrics if not logging them
    if not config.LOG_ACHIEVEMENTS:
        train_metrics = {k: v for k, v in train_metrics.items() if "achievement" not in k.lower()}

    # report on wandb if required
    if config.WANDB_MODE != "disabled":

        def callback(metrics, original_rng):
            if config.get("WANDB_LOG_ALL_SEEDS", False):
                metrics.update({f"rng{int(original_rng)}/{k}": v for k, v in metrics.items()})
            wandb.log(metrics, step=metrics["update_steps"])

        jax.debug.callback(callback, train_metrics, original_rng)
        jax.debug.callback(
            callback, {f"test/{k}": v for k, v in test_metrics.items()}, original_rng
        )

    runner_state = RunnerState(
        train_state=train_state,
        memory_transitions=memory_transitions,
        expl_state=expl_state,
        test_metrics=test_metrics,
        rng=rng,
    )

    return runner_state, train_metrics


# @jit
def _learn_epoch(
    carry: tuple[CustomTrainState, chex.PRNGKey],
    _unused_epoch_index: jax.Array,
    *,
    memory_transitions: Transition,
    network: Static[RNNQNetwork],
    config: Config,
):
    train_state, rng = carry

    def preprocess_transition(x, rng):
        # x: (num_steps, num_envs, ...)
        x = jax.random.permutation(rng, x, axis=1)  # shuffle the transitions
        x = x.reshape(
            x.shape[0], config["NUM_MINIBATCHES"], -1, *x.shape[2:]
        )  # num_steps, minibatches, batch_size/num_minbatches,
        x = jnp.swapaxes(x, 0, 1)  # (minibatches, num_steps, batch_size/num_minbatches, ...)
        return x

    rng, _rng = jax.random.split(rng)
    minibatches = jax.tree_util.tree_map(
        lambda x: preprocess_transition(x, _rng),
        memory_transitions,
    )  # num_minibatches, num_steps+memory_window, batch_size/num_minbatches, ...

    rng, _rng = jax.random.split(rng)
    (train_state, rng), (loss, qvals) = jax.lax.scan(
        lambda train_state_and_rng, minibatch: _learn_phase(
            train_state_and_rng,
            minibatch,
            network=network,
            config=config,
        ),
        (train_state, rng),
        minibatches,
    )

    return (train_state, rng), (loss, qvals)


# @jit
def _learn_phase(
    carry: tuple[CustomTrainState, chex.PRNGKey],
    minibatch: Transition,
    *,
    network: Static[RNNQNetwork],
    config: Static[dict],
):
    # minibatch shape: num_steps, batch_size, ...
    # with batch_size = num_envs/num_minibatches

    train_state, rng = carry
    hs = jax.tree.map(
        lambda x: x[0], minibatch.last_hs
    )  # hs of oldest step (batch_size, hidden_size)
    agent_in = (
        minibatch.obs,
        minibatch.last_done,
        minibatch.last_action,
    )

    (loss, (updates, qvals)), grads = jax.value_and_grad(
        lambda params: _loss_fn(
            params,
            minibatch=minibatch,
            train_state=train_state,
            agent_in=agent_in,
            hs=hs,
            network=network,
            config=config,
        ),
        has_aux=True,
    )(train_state.params)
    train_state = train_state.apply_gradients(grads=grads)
    train_state = train_state.replace(
        grad_steps=train_state.grad_steps + 1,
        batch_stats=updates["batch_stats"],
    )
    return (train_state, rng), (loss, qvals)


# @jit
def _loss_fn(
    params: dict[str, jax.Array],
    *,
    minibatch: Transition,
    train_state: CustomTrainState,
    agent_in: tuple[jax.Array, jax.Array, jax.Array],
    hs: Any,
    network: Static[RNNQNetwork],
    config: Static[dict],
):
    (_, q_vals), updates = partial(network.apply, train=True, mutable=["batch_stats"])(
        {"params": params, "batch_stats": train_state.batch_stats},
        hs,
        *agent_in,
    )  # (num_steps, batch_size, num_actions)

    # lambda returns are computed using NUM_STEPS as the horizon, and optimizing from t=0 to NUM_STEPS-1
    target_q_vals = jax.lax.stop_gradient(q_vals)
    last_q = target_q_vals[-1].max(axis=-1)
    target = _compute_targets(
        last_q,  # q_vals at t=NUM_STEPS-1
        target_q_vals[:-1],
        minibatch.reward[:-1],
        minibatch.done[:-1],
        config=config,
    ).reshape(-1)  # (num_steps-1*batch_size,)

    chosen_action_qvals = jnp.take_along_axis(
        q_vals,
        jnp.expand_dims(minibatch.action, axis=-1),
        axis=-1,
    ).squeeze(axis=-1)  # (num_steps, num_agents, batch_size,)
    chosen_action_qvals = chosen_action_qvals[:-1].reshape(-1)  # (num_steps-1*batch_size,)

    loss = 0.5 * jnp.square(chosen_action_qvals - target).mean()

    return loss, (updates, chosen_action_qvals)


# @jit
def _compute_targets(
    last_q: jax.Array,
    q_vals: jax.Array,
    reward: jax.Array,
    done: jax.Array,
    *,
    config: Static[dict],
):
    def _get_target(lambda_returns_and_next_q, rew_q_done):
        reward, q, done = rew_q_done
        lambda_returns, next_q = lambda_returns_and_next_q
        target_bootstrap = reward + config["GAMMA"] * (1 - done) * next_q
        delta = lambda_returns - next_q
        lambda_returns = target_bootstrap + config["GAMMA"] * config["LAMBDA"] * delta
        lambda_returns = (1 - done) * lambda_returns + done * reward
        next_q = jnp.max(q, axis=-1)
        return (lambda_returns, next_q), lambda_returns

    lambda_returns = reward[-1] + config["GAMMA"] * (1 - done[-1]) * last_q
    last_q = jnp.max(q_vals[-1], axis=-1)
    _, targets = jax.lax.scan(
        _get_target,
        (lambda_returns, last_q),
        jax.tree.map(lambda x: x[:-1], (reward, q_vals, done)),
        reverse=True,
    )
    targets = jnp.concatenate([targets, lambda_returns[np.newaxis]])
    return targets


# @jit
def _step_env(
    carry: tuple[ExplorationState, chex.PRNGKey],
    _unused_step_index: jax.Array,
    *,
    train_state: CustomTrainState,
    env: Static[OptimisticResetVecEnvWrapper | BatchEnvWrapper],
    env_params: Static[EnvParams],
    network: Static[RNNQNetwork],
    config: Config,
    eps_scheduler: Static[optax.Schedule],
):
    expl_state, rng = carry
    hs = expl_state.hs
    last_obs = expl_state.obs
    last_done = expl_state.done
    last_action = expl_state.action
    env_state = expl_state.env_state
    # hs, last_obs, last_done, last_action, env_state, rng = carry
    rng, rng_a, rng_s = jax.random.split(rng, 3)

    _obs = last_obs[np.newaxis]  # (1 (dummy time), num_envs, obs_size)
    _done = last_done[np.newaxis]  # (1 (dummy time), num_envs)
    _last_action = last_action[np.newaxis]  # (1 (dummy time), num_envs)

    new_hs, q_vals = network.apply(
        {
            "params": train_state.params,
            "batch_stats": train_state.batch_stats,
        },
        hs,
        _obs,
        _done,
        _last_action,
        train=False,
    )  # (num_envs, hidden_size), (1, num_envs, num_actions)
    assert isinstance(q_vals, jax.Array)
    q_vals = q_vals.squeeze(axis=0)  # (num_envs, num_actions) remove the time dim

    _rngs = jax.random.split(rng_a, config.NUM_ENVS)
    eps = jnp.full(config.NUM_ENVS, eps_scheduler(train_state.n_updates))
    new_action = jax.vmap(eps_greedy_exploration)(_rngs, q_vals, eps)

    new_obs, new_env_state, reward, new_done, info = env.step(
        rng_s, env_state, new_action, env_params
    )

    transition = Transition(
        last_hs=hs,
        obs=last_obs,
        action=new_action,
        reward=config.REW_SCALE * reward,
        done=new_done,
        last_done=last_done,
        last_action=last_action,
        q_vals=q_vals,
    )
    expl_state = ExplorationState(
        hs=new_hs, obs=new_obs, done=new_done, action=new_action, env_state=new_env_state
    )
    assert isinstance(rng, jax.Array)
    return (expl_state, rng), (transition, info)


def eps_greedy_exploration(rng: jax.Array, q_vals: jax.Array, eps: jax.Array):
    rng_a, rng_e = jax.random.split(rng)  # a key for sampling random actions and one for picking
    greedy_actions = jnp.argmax(q_vals, axis=-1)
    chosed_actions = jnp.where(
        jax.random.uniform(rng_e, greedy_actions.shape)
        < eps,  # pick the actions that should be random
        jax.random.randint(
            rng_a, shape=greedy_actions.shape, minval=0, maxval=q_vals.shape[-1]
        ),  # sample random actions,
        greedy_actions,
    )
    return chosed_actions


# # @jit
def create_agent(
    rng: chex.PRNGKey,
    env: Static[OptimisticResetVecEnvWrapper | BatchEnvWrapper],
    env_params: EnvParams,
    network: Static[RNNQNetwork],
    lr: Static[float | optax.Schedule],
    max_grad_norm: Static[float],
):
    init_x = (
        jnp.zeros(
            (1, 1, *env.observation_space(env_params).shape)
        ),  # (time_step, batch_size, obs_size)
        jnp.zeros((1, 1)),  # (time_step, batch size)
        jnp.zeros((1, 1)),  # (time_step, batch size)
    )  # (obs, dones, last_actions)
    init_hs = network.initialize_carry(1)  # (batch_size, hidden_dim)
    network_variables = network.init(rng, init_hs, *init_x, train=False)
    tx = optax.chain(
        optax.clip_by_global_norm(max_grad_norm),
        optax.radam(learning_rate=lr),
    )

    train_state = CustomTrainState.create(
        apply_fn=network.apply,
        params=network_variables["params"],
        batch_stats=network_variables["batch_stats"],
        tx=tx,
    )
    return train_state


def single_run(config):
    config = {**config, **config.pop("alg", {})}

    alg_name = config.get("ALG_NAME", "pqn_rnn")
    env_name = config["ENV_NAME"]

    wandb.init(
        entity=config["ENTITY"],
        project=config["PROJECT"],
        tags=[
            alg_name.upper(),
            env_name.upper(),
            f"jax_{jax.__version__}",
        ],
        name=f"{config['ALG_NAME']}_{config['ENV_NAME']}",
        config=config,
        mode=config["WANDB_MODE"],
    )

    rng = jax.random.PRNGKey(config["SEED"])

    t0 = time.time()
    rngs = jax.random.split(rng, config["NUM_SEEDS"])
    train_vjit = jax.jit(jax.vmap(make_train(Config(**config)))).lower(rngs).compile()
    print(f"Took {time.time() - t0} seconds to JIT.")
    t0 = time.time()
    outs = jax.block_until_ready(train_vjit(rngs))
    print(f"Took {time.time() - t0} seconds to complete.")

    if config.get("SAVE_PATH", None) is not None:
        model_state = outs["runner_state"][0]
        save_dir = os.path.join(config["SAVE_PATH"], env_name)
        os.makedirs(save_dir, exist_ok=True)
        OmegaConf.save(
            config,
            os.path.join(save_dir, f"{alg_name}_{env_name}_seed{config['SEED']}_config.yaml"),
        )

        for i, rng in enumerate(rngs):
            params = jax.tree.map(lambda x: x[i], model_state.params)
            save_path = os.path.join(
                save_dir,
                f"{alg_name}_{env_name}_seed{config['SEED']}_vmap{i}.safetensors",
            )
            save_params(params, save_path)


def tune(default_config):
    """Hyperparameter sweep with wandb."""

    default_config = {**default_config, **default_config["alg"]}
    alg_name = default_config.get("ALG_NAME", "pqn")
    env_name = default_config["ENV_NAME"]

    def wrapped_make_train():
        wandb.init(project=default_config["PROJECT"])

        config = copy.deepcopy(default_config)
        for k, v in dict(wandb.config).items():
            config[k] = v

        print("running experiment with params:", config)

        rng = jax.random.PRNGKey(config["SEED"])
        rngs = jax.random.split(rng, config["NUM_SEEDS"])
        train_vjit = jax.jit(jax.vmap(make_train(config)))
        outs = jax.block_until_ready(train_vjit(rngs))

    sweep_config = {
        "name": f"{alg_name}_{env_name}",
        "method": "bayes",
        "metric": {
            "name": "test_returned_episode_returns",
            "goal": "maximize",
        },
        "parameters": {
            "LR": {
                "values": [
                    0.001,
                    0.0005,
                    0.0001,
                    0.00005,
                ]
            },
        },
    }

    wandb.login()
    sweep_id = wandb.sweep(
        sweep_config, entity=default_config["ENTITY"], project=default_config["PROJECT"]
    )
    wandb.agent(sweep_id, wrapped_make_train, count=1000)


def save_params(params: dict, filename: str | os.PathLike) -> None:
    flattened_dict = flatten_dict(params, sep=",")
    save_file(flattened_dict, filename)  # type: ignore


def load_params(filename: str | os.PathLike) -> dict:
    flattened_dict = load_file(filename)
    return unflatten_dict(flattened_dict, sep=",")


@hydra.main(version_base=None, config_path="./configs", config_name="baseline")
def main(config):
    config = hydra.utils.instantiate(config)
    assert isinstance(config, Config)
    # config = OmegaConf.to_container(config)
    print("Config:")
    rich.pretty.pprint(config)
    if config["HYP_TUNE"]:
        tune(config)
    else:
        single_run(config)


if __name__ == "__main__":
    main()
