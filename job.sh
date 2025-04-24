#!/bin/bash

#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-task=4
#SBATCH --cpus-per-task=48
#SBATCH --mem=0
#SBATCH --time=0-03:00:00
#SBATCH --output=logs/%j/slurm-%j.out

set -eof pipefail

export JAX_TRACEBACK_FILTERING=off
# Disable gpu mem pre-allocation so we can see how much we're using in wandb.
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# Note: could potentially affect jax.distributed.initialize (according
#to the warning that appears when it is used).
module load httpproxy/1.0

# todo: prevent changes in $HOME from messing up pending jobs.
git clone ~/repos/scaling_pqn /tmp/scaling_pqn
echo "Checking out commit ${GIT_COMMIT:?'need a commit to use!'}"
ls /tmp/scaling_pqn
cd /tmp/scaling_pqn
git checkout $GIT_COMMIT

srun uv run --offline --frozen "$@"
