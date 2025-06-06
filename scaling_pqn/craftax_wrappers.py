from __future__ import annotations

import dataclasses
import functools
import logging
import typing
from functools import partial
from typing import Any, Generic

import chex
import gymnax
import gymnax.environments.spaces
import jax
import jax.numpy as jnp
from gymnax.environments.environment import Environment, EnvParams, EnvState, TEnvParams, TEnvState
from typing_extensions import TypeVar

if typing.TYPE_CHECKING:
    # from craftax.craftax.craftax_state import EnvParams, EnvState
    from craftax.craftax.envs.craftax_symbolic_env import (  # noqa
        CraftaxSymbolicEnv,
        CraftaxSymbolicEnvNoAutoReset,
    )
else:
    CraftaxSymbolicEnv, CraftaxSymbolicEnvNoAutoReset = Any, Any


logger = logging.getLogger(__name__)
EnvType = TypeVar("EnvType", bound=Environment, default=Environment)


# TODO: make this a frozen dataclass.
class Wrapper(Environment[TEnvState, TEnvParams], Generic[TEnvState, TEnvParams, EnvType]):
    """Base class for Gymnax wrappers."""

    def __init__(self, env: EnvType):
        self.env = env

    @property
    def name(self) -> str:
        """Environment name."""
        return self.env.name

    @property
    def unwrapped(self) -> EnvType:
        return _unwrap_with_attr(self.env, "env")

    @property
    def default_params(self) -> EnvParams:
        return self.env.default_params

    @property
    def num_actions(self) -> int:
        """Number of actions possible in environment."""
        raise NotImplementedError

    def action_space(self, params: EnvParams | None = None):
        # note: the craftax envs actually ignore the value of this argument.
        space = self.env.action_space(params)
        if isinstance(space, gymnax.environments.spaces.Discrete):
            # Fixes the dtype issue that causes a jax warning every time the action space is sampled from.
            space.dtype = jnp.int32
        return space

    def observation_space(self, params: EnvParams | None = None):
        # note: the craftax envs actually ignore the value of this argument.
        space = self.env.observation_space(params or self.env.default_params)
        if isinstance(space, gymnax.environments.spaces.Discrete):
            space.dtype = jnp.int32
        return space

    def get_obs(  # type: ignore[override]
        self,
        state: TEnvState,
        params: TEnvParams | None = None,
        key: chex.PRNGKey | None = None,
    ) -> chex.Array:
        """Applies observation function to state."""
        if key is None:
            return self.env.get_obs(state, params)
        # note: type signature of base class method is misleading!
        # return self.env.get_obs(state, key, params)
        return self.env.get_obs(state, key=key, params=params)

    def is_terminal(self, state: TEnvState, params: TEnvParams) -> jnp.ndarray:
        """Check whether state transition is terminal."""
        return self.env.is_terminal(state, params)

    def discount(self, state: TEnvState, params: TEnvParams) -> jnp.ndarray:
        """Return a discount of zero if the episode has terminated."""
        return self.env.discount(state, params)

    # provide proxy access to regular attributes of wrapped object
    def __getattr__(self, name: str):
        if name.startswith("_"):
            raise AttributeError(f"'private' attribute {name} not found on wrapper {self}.")
        return getattr(self.env, name)

    @partial(jax.jit, static_argnums=(0, 2))
    def reset(self, rng, params=None):
        return self.env.reset(rng, params)

    @partial(jax.jit, static_argnums=(0, 4))
    def step(
        self,
        rng: jax.Array,
        state: EnvState,
        action: jax.Array,
        params: EnvParams | None = None,
    ) -> tuple[jax.Array, TEnvState, jax.Array, jax.Array, dict]:
        return self.env.step(rng, state, action, params)

    def step_env(
        self,
        key: chex.PRNGKey,
        state: TEnvState,
        action: int | float | chex.Array,
        params: TEnvParams,
    ) -> tuple[jax.Array, TEnvState, jax.Array, jax.Array, dict]:
        """Environment-specific step transition."""
        return self.env.step_env(key, state, action, params)

    def reset_env(self, key: chex.PRNGKey, params: TEnvParams) -> tuple[chex.Array, TEnvState]:
        """Environment-specific reset."""
        return self.env.reset_env(key, params)


def unwrap_env_state(env_state: LogEnvState | EnvState) -> EnvState:
    return _unwrap_with_attr(env_state, "env_state")


def unwrap_env_params(env_state: EnvParams) -> EnvParams:
    return _unwrap_with_attr(env_state, "env_params")


def _unwrap_with_attr(obj_wrapper: Any, attribute: str) -> Any:
    while hasattr(obj_wrapper, attribute):
        obj_wrapper = getattr(obj_wrapper, attribute)
    return obj_wrapper


SpaceType = TypeVar("SpaceType", bound=gymnax.environments.spaces.Space)


@functools.singledispatch
def _batch_space(space: SpaceType, num_envs: int) -> SpaceType:
    raise NotImplementedError(f"Unsupported space type: {type(space)}")


@_batch_space.register
def _(space: gymnax.environments.spaces.Discrete, num_envs: int):
    space = type(space)(num_categories=space.n)
    # Annoyingly, `shape` isn't an argument and the space isn't a dataclass, so we can't use dataclasses.replace,
    # we have to modify this object in-place.
    space.shape = (num_envs,) + space.shape  # type: ignore
    return space


@_batch_space.register
def _(space: gymnax.environments.spaces.Box, num_envs: int):
    return type(space)(
        low=space.low, high=space.high, shape=(num_envs,) + space.shape, dtype=space.dtype
    )


@_batch_space.register
def _(space: gymnax.environments.spaces.Dict, num_envs: int):
    assert isinstance(space.spaces, dict)
    return type(space)({k: _batch_space(v, num_envs) for k, v in space.spaces.items()})


@_batch_space.register
def _(space: gymnax.environments.spaces.Tuple, num_envs: int):
    assert isinstance(space.spaces, tuple)
    return type(space)([_batch_space(space_i, num_envs) for space_i in space.spaces])


class BatchEnvWrapper(Wrapper[TEnvState, TEnvParams, EnvType]):
    """Batches reset and step functions."""

    def __init__(
        self,
        env: EnvType,
        num_envs: int,
    ):
        super().__init__(env)

        self.num_envs = num_envs
        # idea: Could we vmap and replace a method on `self` instead of creating a new attribute?
        # self.reset_env = jax.vmap(self.reset_env, in_axes=(0, None))
        # self.step_env = jax.vmap(self.step_env, in_axes=(0, 0, 0, None))

        self.reset_fn = jax.vmap(self.env.reset, in_axes=(0, None))
        self.step_fn = jax.vmap(self.env.step, in_axes=(0, 0, 0, None))

    def observation_space(
        self, params: EnvParams | None = None
    ) -> gymnax.environments.spaces.Space:
        space = super().observation_space(params)
        space = _batch_space(space, self.num_envs)
        return space

    def action_space(self, params: EnvParams | None = None) -> gymnax.environments.spaces.Space:
        space = super().action_space(params)
        space = _batch_space(space, self.num_envs)
        return space

    @partial(jax.jit, static_argnums=(0, 2))
    def reset(self, rng, params=None):
        rng, _rng = jax.random.split(rng)
        rngs = jax.random.split(_rng, self.num_envs)
        obs, env_state = self.reset_fn(rngs, params)
        return obs, env_state

    @partial(jax.jit, static_argnums=(0, 4))
    def step(
        self,
        rng: jax.Array,
        state: EnvState,
        action: jax.Array,
        params: EnvParams | None = None,
    ):
        rng, _rng = jax.random.split(rng)
        rngs = jax.random.split(_rng, self.num_envs)
        obs, state, reward, done, info = self.step_fn(rngs, state, action, params)

        return obs, state, reward, done, info


## Apparently unused?
class AutoResetEnvWrapper(Wrapper):
    """Provides standard auto-reset functionality, providing the same behaviour as Gymnax-
    default."""

    def __init__(self, env):
        super().__init__(env)

    @partial(jax.jit, static_argnums=(0, 2))
    def reset(self, key: jax.Array, params: EnvParams | None = None):
        return self.env.reset(key, params)

    @partial(jax.jit, static_argnums=(0, 4))
    def step(
        self,
        rng: jax.Array,
        state: EnvState,
        action: jax.Array,
        params: EnvParams | None = None,
    ):
        rng, _rng = jax.random.split(rng)
        obs_st, state_st, reward, done, info = self.env.step(_rng, state, action, params)

        rng, _rng = jax.random.split(rng)
        obs_re, state_re = self.env.reset(_rng, params)

        # Auto-reset environment based on termination
        def auto_reset(done, state_re, state_st, obs_re, obs_st):
            state = jax.tree.map(lambda x, y: jax.lax.select(done, x, y), state_re, state_st)
            obs = jax.lax.select(done, obs_re, obs_st)

            return obs, state

        obs, state = auto_reset(done, state_re, state_st, obs_re, obs_st)

        return obs, state, reward, done, info


class OptimisticResetVecEnvWrapper(BatchEnvWrapper[TEnvState, TEnvParams]):
    """Provides efficient 'optimistic' resets.

    The wrapper also necessarily handles the batching of environment steps and resetting.
    reset_ratio: the number of environment workers per environment reset.  Higher means more efficient but a higher
    chance of duplicate resets.
    """

    def __init__(
        self,
        env: LogWrapper,
        num_envs: int,
        reset_ratio: int,
    ):
        super().__init__(env, num_envs=num_envs)
        # more explicit version of this:
        # reset_ratio = min(config.optimistic_reset_ratio, config.num_envs)
        if reset_ratio > num_envs:
            logger.warning(
                f"Reset ratio {reset_ratio} is greater than num_envs {num_envs}. Setting it to {num_envs}."
            )
            reset_ratio = num_envs
        elif num_envs % reset_ratio != 0:
            raise RuntimeError("Reset ratio must perfectly divide num envs.")

        self.reset_ratio = reset_ratio
        self.num_resets = self.num_envs // reset_ratio

        # self.reset_fn = jax.vmap(self.env.reset, in_axes=(0, None))
        # self.step_fn = jax.vmap(self.env.step, in_axes=(0, 0, 0, None))

    @partial(jax.jit, static_argnums=(0, 2))
    def reset(self, rng: jax.Array, params: EnvParams | None = None):
        rng, _rng = jax.random.split(rng)
        rngs = jax.random.split(_rng, self.num_envs)
        obs, env_state = self.reset_fn(rngs, params)
        return obs, env_state

    @partial(jax.jit, static_argnums=(0, 4))
    def step(
        self,
        rng: jax.Array,
        state: EnvState,
        action: jax.Array,
        params: EnvParams | None = None,
    ):
        rng, _rng = jax.random.split(rng)
        rngs = jax.random.split(_rng, self.num_envs)
        obs_st, state_st, reward, done, info = self.step_fn(rngs, state, action, params)

        rng, _rng = jax.random.split(rng)
        rngs = jax.random.split(_rng, self.num_resets)
        obs_re, state_re = self.reset_fn(rngs, params)

        rng, _rng = jax.random.split(rng)
        reset_indexes = jnp.arange(self.num_resets).repeat(self.reset_ratio)

        # TODO: This seems to ignore the following warning about ill-defined behavior of jax.random.choice!
        # warning: If p has fewer non-zero elements than the requested number of samples, as specified in shape,
        # and replace=False, the output of this function is ill-defined. Please make sure to use appropriate inputs.
        being_reset = jax.random.choice(
            _rng,
            jnp.arange(self.num_envs),
            shape=(self.num_resets,),
            p=done,
            replace=False,
        )
        assert isinstance(done, jax.Array)
        # jax.debug.print(
        #     "Non-zero dones: {}, done of envs being reset: {}",
        #     done.sum(),
        #     jnp.sum(done, where=being_reset),
        # )
        # BUG: `being_reset` has sometimes much higher non-zero values than
        reset_indexes = reset_indexes.at[being_reset].set(jnp.arange(self.num_resets))

        obs_re = obs_re[reset_indexes]
        state_re = jax.tree.map(lambda x: x[reset_indexes], state_re)

        # Auto-reset environment based on termination
        def auto_reset(done, state_re, state_st, obs_re, obs_st):
            state = jax.tree.map(lambda x, y: jax.lax.select(done, x, y), state_re, state_st)
            obs = jax.lax.select(done, obs_re, obs_st)

            return state, obs

        state, obs = jax.vmap(auto_reset)(done, state_re, state_st, obs_re, obs_st)

        return obs, state, reward, done, info


# (typing bug on flax.struct.dataclass: frozen_default should be True on dataclass_transform wrapper).


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)  # type: ignore
class WrappedEnvState(EnvState, Generic[TEnvState]):
    env_state: TEnvState


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class LogEnvState(WrappedEnvState[TEnvState]):
    env_state: TEnvState
    episode_returns: float | jax.Array
    episode_lengths: int | jax.Array
    returned_episode_returns: float | jax.Array
    returned_episode_lengths: int | jax.Array
    # TODO: There's already a `time` field in the EnvState from gymnax, do we need this?
    # (in other words, does Craftax EnvState inherit from gymnax EnvState?)
    timestep: int | jax.Array


# Mostly a duplicate of the LogWrapper in gymnax, except that it has an added "timestep" field?
# Also, there's something annoying about craftax EnvState not inheriting from gymnax EnvState:
# It doesn't have a `time` field, and has a `timestep` field that seems to do the same thing. Not sure.
# from gymnax.wrappers.purerl import LogWrapper


class LogWrapper(
    Wrapper[
        LogEnvState[TEnvState],  # type: ignore
        TEnvParams,
        Environment[
            TEnvState,  # type: ignore
            TEnvParams,
        ],
    ]
):
    """Log the episode returns and lengths."""

    def __init__(self, env: Environment[TEnvState, TEnvParams]):
        super().__init__(env)

    @partial(jax.jit, static_argnums=(0, 2))
    def reset(self, key: chex.PRNGKey, params: TEnvParams | None = None):
        obs, env_state = self.env.reset(key, params)
        # TODO: Double-check that the Craftax env_state is actually a subclass of EnvState.
        # assert isinstance(env_state, EnvState)
        state = LogEnvState(
            env_state=env_state,
            episode_returns=jnp.zeros((), dtype=jnp.float32),
            episode_lengths=jnp.zeros((), dtype=jnp.int32),
            returned_episode_returns=jnp.zeros((), dtype=jnp.float32),
            returned_episode_lengths=jnp.zeros((), dtype=jnp.int32),
            timestep=jnp.zeros((), dtype=jnp.int32),
            time=(
                env_state.time
                if isinstance(env_state, EnvState)
                else getattr(env_state, "timestep", 0)
            ),
        )
        return obs, state

    @partial(jax.jit, static_argnums=(0, 4))
    def step(
        self,
        key: chex.PRNGKey,
        state: LogEnvState[TEnvState],
        action: int | float,
        params: TEnvParams | None = None,
    ):
        obs, env_state, reward, done, info = self.env.step(key, state.env_state, action, params)
        # assert isinstance(env_state, EnvState)  # not true in the case of Craftax!
        assert isinstance(state, LogEnvState)
        assert isinstance(done, jax.Array)
        assert isinstance(reward, jax.Array)
        new_episode_return = state.episode_returns + reward
        new_episode_length = state.episode_lengths + 1

        # state = LogEnvState(
        #     env_state=env_state,
        #     episode_returns=new_episode_return * (1 - done),
        #     episode_lengths=new_episode_length * (1 - done),
        #     returned_episode_returns=state.returned_episode_returns * (1 - done)
        #     + new_episode_return * done,
        #     returned_episode_lengths=state.returned_episode_lengths * (1 - done)
        #     + new_episode_length * done,
        #     time=getattr(env_state, "time", getattr(env_state, "timestep")),
        # )
        state = LogEnvState(
            env_state=env_state,
            # TODO: Seems like using jnp.where might cause weaker types than what was here before?
            episode_returns=jnp.where(
                done, jnp.zeros_like(state.episode_returns), new_episode_return
            ).astype(jnp.float32),
            episode_lengths=jnp.where(
                done, jnp.zeros_like(state.episode_lengths), new_episode_length
            ).astype(jnp.int32),
            returned_episode_returns=jnp.where(
                done, new_episode_return, state.returned_episode_returns
            ).astype(jnp.float32),
            returned_episode_lengths=jnp.where(
                done, new_episode_length, state.returned_episode_lengths
            ).astype(jnp.int32),
            # IDEA: maybe do a jax.lax.psum(axis_name="batch") over timesteps here somewhere?
            # Weird duplicated thing here? (time vs timestep?)
            timestep=state.timestep + 1,
            time=(
                env_state.time
                if isinstance(env_state, EnvState)
                else getattr(env_state, "timestep", 0)
            ),
        )
        info["returned_episode_returns"] = state.returned_episode_returns
        info["returned_episode_lengths"] = state.returned_episode_lengths
        info["timestep"] = state.timestep
        info["returned_episode"] = done
        return obs, state, reward, done, info
