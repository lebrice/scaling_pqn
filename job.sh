#!/bin/bash

#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-task=4
#SBATCH --cpus-per-task=48
#SBATCH --partition=gpubase_bynode_b1
#SBATCH --mem=0
#SBATCH --time=0-03:00:00
#SBATCH --output=logs/%A/slurm-%A_%a.out
#SBATCH --array=1-2%1   # Run in chunks of 3h each.

echo ""
echo "Job Array ID / Job ID: $SLURM_ARRAY_JOB_ID / $SLURM_JOB_ID"
echo "This is job $SLURM_ARRAY_TASK_ID out of $SLURM_ARRAY_TASK_COUNT jobs."
echo ""

# export http_proxy=http://squid1.tamia.ecpia.ca
# export https_proxy=http://squid1.tamia.ecpia.ca
export JAX_TRACEBACK_FILTERING=off

# Disable gpu mem pre-allocation so we can see how much we're using in wandb.
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# todo: prevent changes in $HOME from messing up pending jobs.
# git clone ~/repos/scaling_pqn /tmp/scaling_pqn
# cd /tmp/scaling_pqn
# git checkout $git_commit

srun uv run --offline --frozen "$@"