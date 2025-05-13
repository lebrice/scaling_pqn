"""IDEA: Create a process that when starting, does wandb.init, and when it receives things via some kind of pipe, simply calls
wandb.log.

The goal is to create a list of these subprocess handles, so that we can log to many wandb runs in parallel.
"""

import dataclasses
import logging
import multiprocessing as mp  # noqa
import operator
from collections.abc import Callable, Sequence
from logging import getLogger
from multiprocessing import Pipe, Process
from multiprocessing.connection import Connection
from typing import Any

import jax
import jax.experimental
import jax.numpy as jnp
import rich
import rich.logging
import wandb
from xtils.jitpp import Static

from scaling_pqn.slurm_env import SlurmDistributedEnv
from scaling_pqn.utils import register_dataclass

SLURM_ENV = SlurmDistributedEnv.current()

logger = getLogger(__name__)
# class WandbLoggingProcess(Process):
#     def __init__(
#         self,
#         group: None = None,
#         target: Callable[..., object] | None = None,
#         name: str | None = None,
#         args: tuple[Connection, int] | None = None,
#         kwargs: Mapping[str, Any] | None = None,
#         *,
#         daemon: bool | None = None,
#     ) -> None:
#         if not args or len(args) != 2:
#             raise ValueError(f"args must be a tuple of (Connection, int), got {args}")
#         self.pipe: Connection = args[0]
#         self.seed: int = args[1]
#         # TODO: What should the target function be?
#         target = target_fn
#         super().__init__(group, target, name, args, kwargs or {}, daemon=daemon)


def target_fn(queue: mp.Queue):
    run = None

    command, args, kwargs = queue.get()
    assert command == "init"
    print(f"Calling wandb init with {args=}, {kwargs=}")
    run = wandb.init(*args, **kwargs)
    seed = run.config["seed"]  # fixme: required for now.
    # Wait for the `init` call.
    # Note: maybe the callbacks aren't being done in the right order?
    # So save the data of the log calls until `init` is received.
    while contents := queue.get():
        match contents:
            # idea: could use a different kind of function for images and such
            case ("log", data, step):
                print(f"Logging data for seed {seed}: step {step}: {data}")
                # logger.info("Logging data for step {}: data={}", step, data)
                # if isinstance(step, jax.Array):
                #     assert step.shape == ()
                #     step = step.item()
                # if not isinstance(step, int):
                #     raise ValueError(f"Step must be an int, got {step} of type {type(step)}")
                run.log(data, step=step)
            case _:
                raise ValueError(f"Unknown data sent to logging queue: {contents}")
    run.finish()


@register_dataclass
@dataclasses.dataclass(frozen=True)
class Run:
    queue: Static[mp.Queue]
    process: Static[mp.Process]
    multirun: int = False

    # @jax.custom_batching.custom_vmap
    @staticmethod
    def for_seed(seed: int):
        # with jax.disable_jit():
        run = Run.new()
        run.init(config={"seed": seed})
        return run

    # @for_seed.def_vmap
    # @staticmethod
    # def for_seed_vmap(axis_size: int, in_batched, seeds: Sequence[int]):
    #     runs = [Run.for_seed(seed) for seed in seeds]
    #     # Reuse the same object for the vmapped call?
    #     # return Run(pipe=[r.pipe for r in runs], process=[r.process for r in runs]), False
    #     # OR, create a new kind of object for this case.
    #     return Runs(runs=tuple(runs)), Runs(runs=tuple(False for _ in runs))

    @classmethod
    def new(cls):
        with jax.disable_jit():
            queue = mp.Queue()
            process = Process(args=(queue,), target=target_fn)
            process.start()
        return cls(queue=queue, process=process, multirun=False)

    def init(self, *args, **kwargs):
        """Ask the subprocess to run `wandb.init(config=config)`"""
        # self.pipe.send(("init", config))
        # self.queue.put(("init", config))
        jax.experimental.io_callback(
            lambda _args, _kwargs: self.queue.put(("init", _args, _kwargs)), (), args, kwargs
        )
        # todo: How to make a dependency on the result of the callback to force it to finish before continuing?
        # return self and thing

    def log(self, data: dict[str, Any], step: int | jax.Array):
        """Log data to the wandb run."""
        # self.pipe.send(("log", data, step))
        # jax.debug.print("Logging data: {} at step {}", data, step)
        # with jax.disable_jit():
        #     self.queue.put(("log", data, step))
        jax.experimental.io_callback(
            lambda _data, _step: self.queue.put(("log", _data, _step)), (), data, step
        )

    def _close(self):
        if self.process.is_alive():
            self.queue.put(None)
            self.process.join()
            self.queue.close()

    def __del__(self):
        self._close()

    def close(self):
        """Close the wandb run."""

        # self.pipe.close()
        # self.process.join()

        # _close_pipe_and_join_process()
        jax.experimental.io_callback(self._close, ())
        # jax.experimental.io_callback(
        #     lambda foo: self.process.join(), (), result
        # )  # input is None, doesn't really matter, but used to make a dependency in the order.


@register_dataclass
@dataclasses.dataclass(frozen=True)
class Runs:
    runs: tuple[Run, ...]

    def init(self, config: dict):
        for i, run in enumerate(self.runs):
            data_i = jax.tree.map(
                operator.itemgetter(i),
                # lambda v: v[i] if isinstance(v, jax.Array) and v.shape[0] == N else v,
                config,
            )
            run.init(data_i)

    def log(self, data: dict, step: int | jax.Array):
        for i, run in enumerate(self.runs):
            data_i = jax.tree.map(
                operator.itemgetter(i),
                # lambda v: v[i] if isinstance(v, jax.Array) and v.shape[0] == N else v,
                data,
            )
            run.log(data_i, step=step)
        # assert False, (data, step)

    def close(self):
        for run in self.runs:
            run.close()


# def wandb_init(config: dict):
#     """Ask the subprocess to run `wandb.init(config={**config, "seed": seed})`"""
#     parent_conn, child_conn = Pipe()
#     process = Process(args=(child_conn, config["seed"]), target=target_fn)
#     parent_conn.send(("init", config))
#     return Run(pipe=parent_conn, process=process)


def make_wandb_processes(seeds: Sequence[int]):
    pipes: list[Connection] = []
    processes: list[Process] = []
    for i, seed in enumerate(seeds):
        parent_conn, child_conn = Pipe()
        p = Process(args=(child_conn,), target=target_fn)
        p.start()
        processes.append(p)
        pipes.append(parent_conn)
    return list(zip(pipes, processes))


def custom_vmap[**P, OutT](fn: Callable[P, OutT]) -> Callable[P, OutT]:
    thing = jax.custom_batching.custom_vmap(fn)
    return thing


RUN_OBJECTS: dict[int, Run] = {}


# @custom_vmap
def wandb_init(seed: int):
    run = Run.for_seed(seed)
    run.init({"seed": seed})
    return run


# assert isinstance(wandb_init, jax.custom_batching.custom_vmap)


# def map_target_fn(shared_queue: mp.Queue, n_seeds: int):
#     """This function is called in the child process."""
#     # run = wandb.init()
#     # run = wandb.init(**kwargs)
#     # run = wandb.init(config=config
#     print(shared_queue.get())


# @wandb_init.def_vmap
# def wandb_init_vmap(axis_size: int, in_batched, seeds):
#     # result = Runs(runs=tuple([Run.for_seed(seed) for seed in seeds]))
#     # queues = [r.queue for r in result.runs]
#     # processes = [r.process for r in result.runs]
#     shared_queue = mp.Queue()
#     process = mp.Process(target=target_fn, args=(shared_queue,))
#     result = Run(
#         queue=shared_queue, process=process, multirun=axis_size
#     )  # seems like we really need to give the same structure as the original fn
#     output_is_batched = jax.tree.map(lambda v: True, result)
#     return result, output_is_batched
#     # assert False, (axis_size, in_batched, seeds)


# @custom_vmap
# def wandb_log(run, data: dict[str, Any], step: int | jax.Array):
#     run.log(data, step=step)
#     # wandb.log(data, step=step)  # type: ignore
#     # return run


# assert isinstance(wandb_log, jax.custom_batching.custom_vmap)


# @wandb_log.def_vmap
# def wandb_log_vmap(axis_size: int, in_batched, seeds):
#     assert False, (axis_size, in_batched, seeds)


def train(seed, run: Run | Runs):
    rng = jax.random.key(seed)
    # config = {"seed": seed}
    # run = wandb_init(seed)
    # run.init(config=config)
    # if not isinstance(run, Run):
    #     run = run[seed]

    def _train_step(carry: jax.Array, step_index: jax.Array):
        step_rng = jax.random.fold_in(rng, step_index)
        value = carry * jax.random.uniform(step_rng)
        run.log({"value": value}, step=step_index)
        # jax.debug.print("Step {}: {}", step_index, value)
        return carry + 1, value

    carry, values = jax.lax.scan(_train_step, init=jnp.zeros(1), xs=jnp.arange(5), length=5)
    jax.debug.print("Final carry: {} values: {}", carry, values)
    # run.close()
    return (carry, values), run


def test():
    seeds = [0, 1]
    jit = True
    # train_fn = train
    # if jit:
    #     train_fn = jax.jit(train_fn, static_argnums=1)
    # result, run = train_fn(seeds[0])
    # print(result)
    # run.close()

    wandb_runs = Runs(runs=tuple([Run.for_seed(seed) for seed in seeds]))

    def train_fn(rngs):
        return train(rngs, wandb_runs)

    if jit:
        train_fn = jax.jit(train_fn)

    # wandb_runs = jax.vmap(wandb_init)(jnp.asarray(seeds))
    # wandb_runs = [Run.for_seed(seed) for seed in seeds]
    results, runs = jax.vmap(train_fn, in_axes=0)(jnp.asarray(seeds))
    print(results)
    runs.close()


def setup_logging(local_rank: int, num_processes: int, verbose: int):
    logging.basicConfig(
        level=logging.WARNING,
        # Add the [{local_rank}/{num_processes}] prefix to log messages
        format=(
            (f"[{local_rank + 1}/{num_processes}] " if num_processes > 1 else "") + "%(message)s"
        ),
        handlers=[rich.logging.RichHandler(show_time=False, rich_tracebacks=True, markup=True)],
        force=True,
    )
    if verbose == 0:
        # logger.setLevel(logging.ERROR)
        logger.setLevel(logging.WARNING)
    elif verbose == 1:
        logger.setLevel(logging.INFO)
    elif verbose >= 2:
        logger.setLevel(logging.DEBUG)
    # else:
    #     assert verbose >= 3

    logging.getLogger("jax").setLevel(
        logging.DEBUG if verbose == 3 else logging.INFO if verbose == 2 else logging.WARNING
    )


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    SLURM_ENV = SlurmDistributedEnv.current()
    log_level = 2
    if SLURM_ENV:
        setup_logging(SLURM_ENV.global_rank, SLURM_ENV.num_tasks, log_level)
        task_gpus = list(range(SLURM_ENV.gpus_per_task))
        jax.distributed.initialize(local_device_ids=task_gpus)
    else:
        setup_logging(0, 1, log_level)
        task_gpus = None
    test()
