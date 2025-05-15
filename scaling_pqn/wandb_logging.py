"""IDEA: Create a process that when starting, does wandb.init, and when it receives things via some kind of pipe, simply calls
wandb.log.

The goal is to create a list of these subprocess handles, so that we can log to many wandb runs in parallel.
"""

import copy
import os
from collections.abc import Callable, Sequence
from logging import getLogger
from typing import Any, Concatenate

import jax
import jax.experimental
import jax.experimental.multihost_utils
import numpy as np
import wandb
from wandb.sdk.wandb_run import Run

from scaling_pqn.utils import first_val

type NestedSequence[T] = Sequence[T | NestedSequence[T]]

logger = getLogger(__name__)


# IDEA: only show handles to Jax, put the Run objects in a global variable. (ugly)
# RUN_OBJECTS: dict[int, Run] = {}


def wandb_init[**P, OutT](
    _fn: Callable[P, OutT] = wandb.init,
    /,
    i: int | None = None,
    j: int | None = None,
    extra_config: dict[str, Any] | None = None,
    *args: P.args,
    **kwargs: P.kwargs,
) -> OutT:
    kwargs = dict(copy.deepcopy(kwargs))  # type: ignore
    config: dict[str, Any] = kwargs.pop("config", {})  # type: ignore
    if "SLURM_JOB_ID" in os.environ:
        name = kwargs.get("name", os.environ["SLURM_JOB_ID"])
        assert isinstance(name, str)
        # todo: use a simpler suffix like _0 _1 _2, etc instead of _{index//cols}_{index%cols} (grid position).
        name_with_suffixes = (
            name + (f"_{i}" if i is not None else "") + (f"_{j}" if j is not None else "")
        )
        kwargs["name"] = name_with_suffixes
        kwargs["group"] = os.environ["SLURM_JOB_ID"]
        config.update({k: v for k, v in os.environ.items() if k.startswith("SLURM")})
    if jax.process_index() != 0:
        kwargs["mode"] = "disabled"
    config.update(extra_config or {})
    kwargs["reinit"] = "create_new"
    # entity=config.ENTITY if config.ENTITY else None,
    # project=config.PROJECT if config.PROJECT else None,
    return _fn(*args, **kwargs, config=config | (extra_config or {}))  # type: ignore


def map_fn_and_log_to_wandb[**P](
    wandb_run: Run | NestedSequence[Run],
    step: jax.Array | int,
    fn: Callable[Concatenate[tuple[int, ...], P], dict[str, Any]],
    *args: P.args,
    **kwargs: P.kwargs,
):
    """Map a function over the (sliced) arg and kwargs and log the results to wandb.

    `fn` should be a function that takes a grid position (tuple of ints) in addition
    to args and kwargs, then return a dictionary of stuff to log to wandb.

    - If `wandb_run` is a single run, the function will be called with an empty
      tuple as first argument and the args and kwargs unchanged.
    - If `wandb_run` is a list of runs, the function will be called with the
      current position in the grid as the first argument, followed by the sliced
      args and kwargs.

    This works recursively, so the `wandb_run` can be a list of list of wandb runs, etc.
    """
    # Assume it's the same timestep for all runs, otherwise things might be tricky.
    if not isinstance(step, int):
        step = first_val(step)
        assert isinstance(step, int)

    def log_fn[**P2](
        wandb_run: Run | NestedSequence[Run],
        grid_pos: tuple[int, ...],
        fn: Callable[Concatenate[tuple[int, ...], P2], dict[str, Any]],
        *args: P2.args,
        **kwargs: P2.kwargs,
    ):
        if not isinstance(wandb_run, Sequence):
            metrics = fn(grid_pos, *args, **kwargs)
            # Base case: single run, single metric.
            logger.debug(
                "Logging to wandb run %s: metrics=%s step=%s", wandb_run.name, metrics, step
            )
            # if jax.process_index() != 0:
            #     return
            wandb_run.log(metrics, step=step)
            return
        for i, wandb_run in enumerate(wandb_run):
            # operator.itemgetter(i)
            args_i = jax.tree.map(lambda v: getitem(v, i), args)
            kwargs_i = jax.tree.map(lambda v: getitem(v, i), kwargs)
            # Recurse
            log_fn(wandb_run, grid_pos + (i,), fn, *args_i, **kwargs_i)

    log_fn(wandb_run, (), fn, *args, **kwargs)


def wandb_log(
    wandb_run: Run | NestedSequence[Run],
    metrics: Any,
    step: int | jax.Array,
    unstack: bool = True,
):
    """Log metrics to wandb.

    Doesn't work under jax.jit (intentionally so).
    """
    # Assume it's the same timestep for all runs, otherwise things might be tricky.
    step = first_val(step)
    assert isinstance(step, int)

    if not isinstance(wandb_run, Sequence):
        # Base case: single run, single metric.
        # if jax.process_index() != 0:
        #     return
        logger.debug("Logging to wandb run %s: metrics=%s step=%s", wandb_run.name, metrics, step)
        wandb_run.log(metrics, step=step)
    else:
        for i, wandb_run in enumerate(wandb_run):
            if unstack:
                metrics_i = jax.tree.map(lambda v: getitem(v, i), metrics)
            else:
                # log the same metric in all runs.
                metrics_i = metrics
            # Recurse
            wandb_log(wandb_run, metrics_i, step, unstack=unstack)


def getitem(v, i: int | tuple[int, ...] | slice | jax.Array | np.ndarray):
    if isinstance(v, jax.Array):
        # NotImplementedError: dynamic_slice on sharded dims where out dim (1) is not
        # divisible by mesh axes (2) with spec (seed) is not implemented.
        # No idea if this will work :(
        return v.at[i].get(out_sharding=jax.sharding.PartitionSpec())  # type: ignore
        # return jax.experimental.multihost_utils.process_allgather(v)[i]
    return v[i]
