#!/bin/bash

#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-task=4
#SBATCH --cpus-per-task=48
#SBATCH --partition=gpubase_bynode_b1
#SBATCH --mem=0
#SBATCH --time=0-01:00:00

# export http_proxy=http://squid1.tamia.ecpia.ca
# export https_proxy=http://squid1.tamia.ecpia.ca
export JAX_TRACEBACK_FILTERING=off

# Disable gpu mem pre-allocation so we can see how much we're using in wandb.
export XLA_PYTHON_CLIENT_PREALLOCATE=false

srun uv run --offline --frozen "$@"