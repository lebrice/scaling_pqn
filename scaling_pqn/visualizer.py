import logging
import operator
import typing
from collections.abc import Sequence
from typing import Any, Generic

import einops
import jax
import matplotlib.axes
import matplotlib.image
import numpy as np
from gymnax import EnvParams, EnvState
from gymnax.environments.environment import Environment, TEnvParams, TEnvState
from gymnax.visualize.vis_gym import render_env
from gymnax.visualize.visualizer import Visualizer as GymnaxVisualizer

from scaling_pqn.craftax_wrappers import Wrapper

logger = logging.getLogger(__name__)

intervals: dict[str, int] = {
    "Acrobot-v1": 50,
    "CartPole-v1": 50,
    "Pendulum-v1": 50,
    "MountainCar-v0": 50,
    "MountainCarContinuous-v0": 50,
}
"""Delay between frames in milliseconds for specific environments."""


class Visualizer(GymnaxVisualizer, Generic[TEnvState, TEnvParams]):
    def __init__(
        self,
        env_arg: Environment[TEnvState, TEnvParams],
        env_params_arg: TEnvParams,
        state_seq_arg: TEnvState | Sequence[TEnvState],
        reward_seq_arg: jax.Array,
        frames: jax.Array | None = None,
    ):
        super().__init__(env_arg, env_params_arg, state_seq_arg, reward_seq_arg)
        self.env = env_arg
        self.env_params = env_params_arg
        self.state_seq = state_seq_arg
        self.reward_seq = reward_seq_arg
        self.interval = intervals.get(self.env.name, int(1000 / 24))  # 24 fps by default?
        self.prerendered_frames: jax.Array | None = frames

        # if isinstance(self.state_seq, craftax.craftax.envs.craftax_symbolic_env.EnvState):
        if self.env.name in ["Craftax-Symbolic-v1", "Craftax-Symbolic-NoAutoReset-v1"]:
            from craftax.craftax.envs.craftax_symbolic_env import (
                CraftaxSymbolicEnv,
                CraftaxSymbolicEnvNoAutoReset,
            )

            render_env.register(CraftaxSymbolicEnv, _render_craftax_handler)  # type: ignore
            render_env.register(CraftaxSymbolicEnvNoAutoReset, _render_craftax_handler)  # type: ignore
            # Can pre-render all the frames at once efficiently with jax.vmap!
            assert isinstance(self.reward_seq, jax.Array)
            if self.reward_seq.ndim == 1:
                frames = jax.vmap(render_craftax)(self.state_seq)
                assert isinstance(frames, jax.Array)
                self.prerendered_frames = frames
            else:
                assert self.reward_seq.ndim == 2, self.reward_seq.shape
                num_envs = self.reward_seq.shape[0]
                n1, n2 = get_rec_size(num_envs)
                # FIXME: Debugging the rendering of craftax envs.
                # assert False, (n1, n2, num_envs, jax.tree.map(jax.typeof, self.state_seq))

                # Render all frames in all envs:
                # state_seq = jax.tree.map(
                #     lambda v: einops.rearrange(v, "N, t, ... -> t N ..."), self.state_seq
                # )
                frames = jax.vmap(jax.vmap(render_craftax))(self.state_seq)
                assert isinstance(frames, jax.Array)
                # place the frames in a n1xn2 grid
                frames = einops.rearrange(
                    frames,
                    "(n1 n2) t c h w -> t c (n1 h) (n2 w)",
                    n1=n1,
                    n2=n2,
                )
                self.prerendered_frames = frames
            # else:
            # assert self.reward_seq.ndim == 3, self.reward_seq.shape
            # rewards = einops.rearrange("t batch envs -> ()")

            # If the env is not a craftax env, then we need to slice the state and rewards for each env.
        elif not isinstance(self.state_seq, Sequence):
            assert isinstance(self.reward_seq, jax.Array | np.ndarray), (
                self.reward_seq,
                type(self.reward_seq),
            )
            if self.reward_seq.ndim == 1:
                self.state_seq = [
                    jax.tree.map(operator.itemgetter(t), self.state_seq)
                    for t in range(self.reward_seq.shape[0])
                ]
            elif self.reward_seq.ndim == 2:
                # b t
                env_index = 0
                self.reward_seq = self.reward_seq[env_index, :]
                self.state_seq = [
                    jax.tree.map(operator.itemgetter((env_index, t)), self.state_seq)
                    for t in range(self.reward_seq.shape[0])
                ]
            elif self.reward_seq.ndim == 3:
                # seed b t
                env_index = 0
                num_seeds = self.reward_seq.shape[0]
                timesteps = self.reward_seq.shape[1]

                assert False, (
                    jax.typeof(self.reward_seq),
                    jax.tree.map(jax.typeof, self.state_seq),
                )
                self.reward_seq = self.reward_seq[:, env_index, :]
                self.state_seq = [
                    [
                        jax.tree.map(operator.itemgetter((seed, env_index, t)), self.state_seq)
                        for t in range(timesteps)
                    ]
                    for seed in range(num_seeds)
                ]
            else:
                raise NotImplementedError(
                    f"Reward sequence should be 1d or 2d, but got shape {self.reward_seq.shape}"
                )

    def animate(
        self,
        save_fname: str | None = "test.gif",
        view: bool = False,
    ):
        return super().animate(save_fname=save_fname, view=view)

    def init(self):
        if self.env.name in [
            "Acrobot-v1",
            "CartPole-v1",
            "Pendulum-v1",
            "MountainCar-v0",
            "MountainCarContinuous-v0",
            "Catch-bsuite",
            "Asterix-MinAtar",
            "Breakout-MinAtar",
            "Freeway-MinAtar",
            "Seaquest-MinAtar",
            "SpaceInvaders-MinAtar",
            "Pong-misc",
            "PointRobot-misc",
            "MetaMaze-misc",
            "FourRooms-misc",
        ]:
            return super().init()

        # Craftax env or other weird env: Call the generic function.
        if self.prerendered_frames is not None:
            # Craftax env or other jax-based env where we pre-rendered all the frames.
            self.ax.set_xticks([])
            self.ax.set_yticks([])
            self.im = self.ax.imshow(self.prerendered_frames[0])
        else:
            assert isinstance(self.state_seq, Sequence)
            _init(
                self.ax,
                self.env,
                self.state_seq[0],
                self.env_params,
            )
        # Calling super is fine even if the env isn't supported, because
        # the if statements in the base class function aren't used, and the
        # common last block (updating the figure and such) is still called.
        # This avoids a copy the last codeblock from the base class method.
        return super().init()

    def update(self, frame: int):
        if self.env.name in [
            "Acrobot-v1",
            "CartPole-v1",
            "Pendulum-v1",
            "MountainCar-v0",
            "MountainCarContinuous-v0",
            "Catch-bsuite",
            "Asterix-MinAtar",
            "Breakout-MinAtar",
            "Freeway-MinAtar",
            "Seaquest-MinAtar",
            "SpaceInvaders-MinAtar",
            "Pong-misc",
            "PointRobot-misc",
            "MetaMaze-misc",
            "FourRooms-misc",
        ]:
            return super().update(frame)

        # IDEA: Render all the frames in advance, then just use them here.
        if self.prerendered_frames is not None:
            rgb_array = self.prerendered_frames[frame]
            self.im.set_data(rgb_array)
        else:
            # other env: Call the generic function.
            assert isinstance(self.state_seq, Sequence)
            rgb_array = render_env(self.env, state=self.state_seq[frame], params=self.env_params)
            self.im.set_data(rgb_array)
        # Calling super is fine even if the env isn't supported, because
        # the if statements in the base class function aren't used, and the
        # common last block (updating the figure and such) is still called.
        # This avoids a copy the last codeblock from the base method.
        return super().update(frame)


def get_rec_size(num_elements: int) -> tuple[int, int]:
    """Returns as square as possible size for the given number of elements."""
    # Get the square root of the number of elements
    sqrt = int(np.sqrt(num_elements))
    # Check if the number of elements is a perfect square
    if sqrt * sqrt == num_elements:
        return (sqrt, sqrt)
    # If not, find the next largest factor
    for i in range(sqrt, 0, -1):
        if num_elements % i == 0:
            return (i, num_elements // i)
    return (1, num_elements)  # Fallback to 1 x num_elements


def _init(
    ax: matplotlib.axes.Axes,
    env: Environment[TEnvState, TEnvParams],
    state: TEnvState,
    params: TEnvParams,
):
    """Initialize gym environment."""
    rgb_array = render_env(env, state=state, params=params)
    ax.set_xticks([])
    ax.set_yticks([])
    return ax.imshow(rgb_array)


def _update(
    im: matplotlib.image.AxesImage | Any,
    env: Environment[TEnvState, TEnvParams],
    state: TEnvState,
    params: TEnvParams,
):
    """Update gym environment."""
    rgb_array = render_env(env, state=state, params=params)
    im.set_data(rgb_array)
    return im


@render_env.register  # type: ignore
def render_wrapper(env: Wrapper, state: EnvState, params: EnvParams):
    unwrapped_state = getattr(state, "env_state", state)
    unwrapped_params = getattr(params, "env_params", params)
    return render_env(env.env, unwrapped_state, unwrapped_params)


if typing.TYPE_CHECKING:
    from craftax.craftax.envs.craftax_symbolic_env import (
        CraftaxSymbolicEnv,
        CraftaxSymbolicEnvNoAutoReset,
    )
    from craftax.craftax.envs.craftax_symbolic_env import (
        EnvParams as CraftaxEnvParams,
    )
    from craftax.craftax.envs.craftax_symbolic_env import (
        EnvState as CraftaxEnvState,
    )
else:
    CraftaxSymbolicEnv, CraftaxSymbolicEnvNoAutoReset, CraftaxEnvState, CraftaxEnvParams = (
        Any,
        Any,
        Any,
        Any,
    )


# @render_env.register  # type: ignore
def _render_craftax_handler(
    env: CraftaxSymbolicEnv | CraftaxSymbolicEnvNoAutoReset,
    state: CraftaxEnvState,
    params: CraftaxEnvParams,
) -> jax.Array | np.ndarray:
    """Render Craftax environment."""
    return render_craftax(state)


@jax.jit
def render_craftax(state: EnvState):
    # lazy imports because this does jax things and we want to be able to do
    # jax.distributed.initialize.
    from craftax.craftax.constants import BLOCK_PIXEL_SIZE_HUMAN
    from craftax.craftax.renderer import render_craftax_pixels

    rgb_array = render_craftax_pixels(state, BLOCK_PIXEL_SIZE_HUMAN)
    # Need to convert the data to int8, otherwise matplotlib's
    # imshow will give this warning and clip the data in a really bad way:
    # WARNING  Clipping input data to the valid range for imshow with RGB data
    #   ([0..1] for floats or [0..255] for integers). Got range [0.0..255.0].
    return rgb_array.astype(jax.numpy.uint8)
