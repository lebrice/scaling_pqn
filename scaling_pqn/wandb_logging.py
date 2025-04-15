"""IDEA: Create a process that when starting, does wandb.init, and when it receives things via some kind of pipe, simply calls
wandb.log.

The goal is to create a list of these subprocess handles, so that we can log to many wandb runs in parallel.
"""

from collections.abc import Callable, Iterable, Mapping, Sequence
from multiprocessing import Pipe, Process
from multiprocessing.connection import Connection
from typing import Any

from scaling_pqn.config import Config


class WandbLoggingProcess(Process):
    def __init__(
        self,
        group: None = None,
        target: Callable[..., object] | None = None,
        name: str | None = None,
        args: Iterable[Any] = (),
        kwargs: Mapping[str, Any] | None = None,
        *,
        daemon: bool | None = None,
    ) -> None:
        super().__init__(group, target, name, args, kwargs or {}, daemon=daemon)


def init(pipe: Connection, config: Config):
    pipe.send(("init", config))


def make_wandb_processes(seeds: Sequence[int]):
    pipes: list[Connection] = []
    processes: list[WandbLoggingProcess] = []
    for i, seed in enumerate(seeds):
        parent_conn, child_conn = Pipe()
        p = WandbLoggingProcess(args=(child_conn, seed))
        processes.append(p)
        pipes.append(parent_conn)
    return list(zip(pipes, processes))
