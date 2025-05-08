#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-task=8
#SBATCH --cpus-per-task=112
#SBATCH --mem=0
#SBATCH --time=0-03:00:00
#SBATCH --output=logs/%j/slurm-%j.out

set -eof pipefail
# TODO: Doesn't work at all, because $SLURM_TMPDIR isn't set and /tmp is apparently not the local temp dir on each node.
# TODO: Doesn't work with multiple nodes because /tmp/scaling_pqn is only created on the first node.
# Prevents changes in the python files from messing up future jobs.
# repo="$HOME/repos/scaling_pqn" # could also use the current directory.
# dest="${SLURM_TMPDIR:-/tmp}/$(basename "$repo")"
# # IF $SLURM_JOB_NUM_NODES > 1, skip this:
# if [[ $SLURM_JOB_NUM_NODES -gt 1 ]]; then
#     echo "Warning: Using the repo as the job workdir because this job is running on multiple nodes."
#     # echo "Checking out commit $GIT_COMMIT"
#     # git checkout $GIT_COMMIT
#     # idea:
#     # srun --ntasks-per-node=1 bash -c "git clone \"$repo\" \"$dest\" && cd \"$dest\" && git checkout $GIT_COMMIT"
#     # and `srun --chdir="$dest"` later.
#     # Other idea: use $SCRATCH/repo and do the same as below. However multiple jobs might interfere with each other.
# elif [[ -n "$GIT_COMMIT" ]]; then
#     echo "Checking out commit $GIT_COMMIT"
#     git clone "$repo" "$dest"
#     cd "$dest"
#     git checkout $GIT_COMMIT
# elif [[ -n "$(git -C $repo status --porcelain)" ]]; then
#     echo "Warning: GIT_COMMIT is not set and the current repo at $repo has uncommitted changes."
#     echo "This may cause future jobs to fail or produce inconsistent results!"
#     echo "Consider using the 'safe_sbatch' script to submit jobs instead."
# else
#     echo "GIT_COMMIT environment variable is not set, but the repo state is clean. "
#     echo "If you modify the files in the repo, future jobs might fail or produce inconsistent results. "
# fi

export JAX_TRACEBACK_FILTERING=off
# Disable gpu mem pre-allocation so we can see how much we're using in wandb.
export XLA_PYTHON_CLIENT_PREALLOCATE=false

export WANDB_DIR="$SCRATCH/wandb"
mkdir -p "$WANDB_DIR"

# Note: could potentially affect jax.distributed.initialize (according
# to the warning that appears when it is used).
# module load httpproxy/1.0
srun uv run --offline --frozen "$@"
