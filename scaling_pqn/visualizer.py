from typing import Any

import craftax
import craftax.craftax
import craftax.craftax.envs
import craftax.craftax.envs.craftax_symbolic_env
import craftax.environment_base
import matplotlib.axes
import matplotlib.image
from gymnax.environments.environment import Environment, TEnvParams, TEnvState
from gymnax.visualize.vis_gym import render_env
from gymnax.visualize.visualizer import Visualizer as GymnaxVisualizer


class Visualizer(GymnaxVisualizer):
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
        init(
            self.ax,
            self.env,
            self.state_seq[0],
            self.env_params,
        )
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
        # Craftax env or other env: Call the generic function.
        update(
            self.im,
            self.env,
            self.state_seq[frame],
            self.env_params,
        )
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
def render_craftax(
    env: craftax.craftax.envs.craftax_symbolic_env.CraftaxSymbolicEnv,
    state: craftax.craftax.envs.craftax_symbolic_env.EnvState,
    params: craftax.craftax.envs.craftax_symbolic_env.EnvParams,
) -> matplotlib.image.AxesImage:
    """Render Craftax environment."""
    # from craftax.craftax_classic.renderer import render_craftax_pixels, render_craftax_symbolic  # noqa
    from craftax.craftax.renderer import render_craftax_pixels, render_craftax_symbolic  # noqa

    rgb_array = render_craftax_pixels(state)
    return rgb_array
