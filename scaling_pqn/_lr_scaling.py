# Different ways of scaling the LR based on the number of devices


from logging import getLogger

import numpy as np

from scaling_pqn.slurm_env import SlurmDistributedEnv

logger = getLogger(__name__)

base_num_devices = 1
base_num_steps_per_env = 128
base_num_envs = 1024
base_num_epochs = 4
base_num_minibatches = 4

baseline_lr = 0.0003  # the baseline LR.


def get_data_scaling_ratio(new_num_devices: int, num_envs: int, num_steps: int) -> float:
    """Returns the ratio of data used per update for the scaled setup vs the baseline."""
    new_total_envs = new_num_devices * num_envs
    new_total_steps_per_update = new_total_envs * num_steps

    baseline_total_steps_per_update = base_num_devices * base_num_envs * base_num_steps_per_env

    return new_total_steps_per_update / baseline_total_steps_per_update


def linear(dist_env: SlurmDistributedEnv, num_envs: int, num_steps: int) -> float:
    scaling_ratio = get_data_scaling_ratio(
        dist_env.total_gpus, num_envs=num_envs, num_steps=num_steps
    )
    logger.info(f"Using {scaling_ratio}x more data per update compared with the baseline. ")
    return baseline_lr * scaling_ratio


def square_root(dist_env: SlurmDistributedEnv, num_envs: int, num_steps: int) -> float:
    scaling_ratio = get_data_scaling_ratio(
        dist_env.total_gpus, num_envs=num_envs, num_steps=num_steps
    )
    return baseline_lr * np.sqrt(scaling_ratio)
