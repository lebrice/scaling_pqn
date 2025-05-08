from collections.abc import Sequence
from typing import Any

import craftax
import craftax.craftax
import craftax.craftax.envs
import craftax.craftax.envs.craftax_symbolic_env
import craftax.environment_base
import jax
import matplotlib.axes
import matplotlib.image
import numpy as np
from gymnax import EnvParams, EnvState
from gymnax.environments.environment import Environment, TEnvParams, TEnvState
from gymnax.visualize.vis_gym import render_env
from gymnax.visualize.visualizer import Visualizer as GymnaxVisualizer
from matplotlib import animation
from matplotlib import pyplot as plt

from scaling_pqn.craftax_wrappers import Wrapper

intervals: dict[str, int] = {
    "Acrobot-v1": 50,
    "CartPole-v1": 50,
    "Pendulum-v1": 50,
    "MountainCar-v0": 50,
    "MountainCarContinuous-v0": 50,
}
"""Delay between frames in milliseconds for specific environments."""


class Visualizer[TEnvState: EnvState, TEnvParams: EnvParams](GymnaxVisualizer):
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

    def animate(
        self,
        save_fname: str | None = "test.gif",
        view: bool = False,
    ):
        """Anim for 2D fct - x (#steps, #pop, 2) & fitness (#steps, #pop)."""
        ani = animation.FuncAnimation(
            self.fig,
            self.update,
            frames=len(self.reward_seq),
            init_func=self.init,
            blit=False,
            interval=self.interval,
        )
        # Save the animation to a gif
        if save_fname is not None:
            ani.save(save_fname)
        # Simply view it 3 times
        if view:
            plt.show(block=False)
            plt.pause(3)
            plt.close()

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
        # TODO: For craftax envs, use a vmapped rendering function to get all frames at once.

        # Craftax env or other weird env: Call the generic function.
        assert isinstance(self.state_seq, EnvState), self.state_seq
        if self.prerendered_frames is None:
            self.prerendered_frames = jax.vmap(render_craftax)(self.state_seq)
        assert isinstance(self.prerendered_frames, jax.Array)
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        self.im = self.ax.imshow(self.prerendered_frames[0])

        # self.im = init(
        #     self.ax,
        #     self.env,
        #     self.state_seq[0],
        #     self.env_params,
        # )
        # Calling super is fine even if the env isn't supported, because
        # the if statements in the base class function arent used, and the
        # common last block (updating the figure and such) is still called.
        # This avoids a copy the last codeblock from the base class method.
        super().init()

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
        assert self.prerendered_frames is not None
        rgb_array = self.prerendered_frames[frame]
        self.im.set_data(rgb_array)
        # Craftax env or other env: Call the generic function.
        # self.im = update(
        #     self.im,
        #     self.env,
        #     self.state_seq[frame],
        #     self.env_params,
        # )
        # Calling super is fine even if the env isn't supported, because
        # the if statements in the base class function arent used, and the
        # common last block (updating the figure and such) is still called.
        # This avoids a copy the last codeblock from the base method.
        return super().update(frame)


def init(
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


def update(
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


@render_env.register  # type: ignore
def _render_craftax_handler(
    env: craftax.craftax.envs.craftax_symbolic_env.CraftaxSymbolicEnv
    | craftax.craftax.envs.craftax_symbolic_env.CraftaxSymbolicEnvNoAutoReset,
    state: craftax.craftax.envs.craftax_symbolic_env.EnvState,
    params: craftax.craftax.envs.craftax_symbolic_env.EnvParams,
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
