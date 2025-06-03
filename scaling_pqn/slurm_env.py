import dataclasses
import os


def get_gpus_per_task(tres_per_task: str) -> int:
    """Returns the number of GPUS per task from the SLURM env variables.
    
    >>> get_gpus_per_task('cpu=4,gres/gpu=1')
    1
    >>> get_gpus_per_task('cpu:12,gres/gpu:1')
    1
    >>> get_gpus_per_task('cpu:48,gres/gpu:4')
    4
    >>> get_gpus_per_task('cpu=48,gres/gpu=h100=2')
    2
    >>> get_gpus_per_task('cpu=48')
    0
    >>> get_gpus_per_task('cpu=48,gres/gpu:h100=4')
    """
    # todo: figure out how many GPUS per task given the tres_per_task.
    # Example: 'cpu=48,gres/gpu=4' --> 4
    # Example: 'cpu=48,gres/gpu=h100:4' --> 4
    for part in tres_per_task.split(","):
        sep = ":" if ":" in part else "="
        res_type, _, res_count = part.partition(sep)
        if res_type == "gres/gpu":
            gpus_per_task = int(res_count.rpartition(sep)[-1])
            assert gpus_per_task > 0
            return gpus_per_task
    raise NotImplementedError(f"Unknown tres_per_task format: {tres_per_task}")


@dataclasses.dataclass(frozen=True)
class SlurmDistributedEnv:
    """Distributed training context derived from SLURM Environment variables."""

    job_id: int = dataclasses.field(default_factory=lambda: int(os.environ["SLURM_JOB_ID"]))
    global_rank: int = dataclasses.field(default_factory=lambda: int(os.environ["SLURM_PROCID"]))
    local_rank: int = dataclasses.field(default_factory=lambda: int(os.environ["SLURM_LOCALID"]))
    num_tasks: int = dataclasses.field(default_factory=lambda: int(os.environ["SLURM_NTASKS"]))
    num_nodes: int = dataclasses.field(
        default_factory=lambda: int(os.environ.get("SLURM_JOB_NUM_NODES", 1))
    )
    ntasks_per_node: int = dataclasses.field(
        default_factory=lambda: int(
            os.environ.get(
                "SLURM_NTASKS_PER_NODE",  # Only set if --ntasks-per-node is passed.
                int(os.environ["SLURM_NTASKS"]) // int(os.environ.get("SLURM_JOB_NUM_NODES", 1)),
            )
        )
    )
    cpus_per_task: int = dataclasses.field(
        default_factory=lambda: int(
            os.environ.get("SLURM_CPUS_PER_TASK", os.environ["SLURM_CPUS_ON_NODE"])
        )
    )
    gpus_per_task: int = dataclasses.field(
        default_factory=lambda: (
            # cpu:48,gres/gpu:4
            get_gpus_per_task(slurm_tres_per_task)
            if (slurm_tres_per_task := os.environ.get("SLURM_TRES_PER_TASK"))
            and "gpu" in slurm_tres_per_task
            # fixme: might not be completely correct.
            else (
                int(os.environ["SLURM_GPUS_ON_NODE"])
                // int(os.environ.get("SLURM_TASKS_PER_NODE", "1").partition("(")[0])
            )
        )
    )
    node_index: int = dataclasses.field(default_factory=lambda: int(os.environ["SLURM_NODEID"]))
    node_list: tuple[str, ...] = dataclasses.field(
        default_factory=lambda: tuple(os.environ["SLURM_JOB_NODELIST"].split(","))
    )

    @property
    def total_gpus(self) -> int:
        return self.num_tasks * self.gpus_per_task

    @classmethod
    def current(cls):
        # Note: in vscode terminal with `mila code` we only have SLURM_JOB_ID.
        # This way, `current()` only returns an object if this is being properly run
        # with `srun`.
        # #BUG? in salloc we might not have an explicit "SLURM_NTASKS" set?
        if "SLURM_JOB_ID" in os.environ and "SLURM_NTASKS" in os.environ:
            return cls()
        return None
