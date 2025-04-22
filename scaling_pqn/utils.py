import dataclasses
import os
import typing
from collections.abc import Callable

import chex
import jax
import tqdm
from flax.traverse_util import flatten_dict, unflatten_dict
from jax.debug import callback
from jax.sharding import AbstractMesh, Mesh, get_abstract_mesh
from safetensors.flax import load_file, save_file
from xtils.jitpp import Static, is_annotated_static


@typing.dataclass_transform(frozen_default=True, kw_only_default=True)
def dataclass[T](dataclass_type: type[T]) -> type[T]:
    return register_dataclass(dataclasses.dataclass(frozen=True, kw_only=True)(dataclass_type))


def register_dataclass[T](dataclass_type: type[T]) -> type[T]:
    """Modification to `jax.tree_util.register_dataclass` to detect static fields via annotations.

    ## Example

    >>> import jax
    >>> from dataclasses import dataclass, field
    >>> from scaling_pqn.utils import Static
    ...
    >>> @register_dataclass
    ... @dataclass
    ... class MyStruct:
    ...   x: jax.Array  # defaults to non-static data field
    ...   y: jax.Array  # defaults to non-static data field
    ...   op: Static[str] = field(metadata=dict(static=True))  # marked as static meta field.
    ...
    >>> m = MyStruct(x=jnp.ones(3), y=jnp.arange(3), op='add')
    >>> m
    MyStruct(x=Array([1., 1., 1.], dtype=float32), y=Array([0, 1, 2], dtype=int32), op='add')

    Raises:
        TypeError: _description_

    Returns:
        _type_: _description_
    """
    if not dataclasses.is_dataclass(dataclass_type):
        raise TypeError(
            f"{dataclass_type} is not a dataclass. Make sure to use this above the `dataclasses.dataclass` decorator or on a dataclass."
        )
    annotations = typing.get_type_hints(dataclass_type, include_extras=True)
    static_fields: list[str] = [
        field_name
        for field_name, field_type in annotations.items()
        if is_annotated_static(field_type)
    ]
    data_fields = [k for k in annotations if k not in static_fields]
    return jax.tree_util.register_dataclass(
        dataclass_type, meta_fields=static_fields, data_fields=data_fields
    )


def in_shard_map_context() -> bool:
    # mesh_lib.thread_resources.env.physical_mesh
    return get_abstract_mesh() != AbstractMesh((), axis_names=(), axis_types=())


# @jit
def scan_with_progress[
    Carry,
    In: int | jax.Array | tuple[int | jax.Array, ...],
    Out,
](
    fn: Static[Callable[[Carry, In], tuple[Carry, Out]]],
    init: Carry,
    xs: In,
    length: Static[int],
    desc: Static[str | None] = None,
    initial: Static[float] = 0,
    total: Static[float | None] = None,
    disable: Static[bool] = False,
    unit_scale: Static[int | float] = False,
    unit: Static[str] = "it",
    **kwargs,
) -> tuple[Carry, Out]:
    if in_shard_map_context():  # or in_vmap_context():
        # pbar = tqdm.tqdm(
        #     initial=initial,
        #     total=total,
        #     disable=disable,
        #     unit_scale=unit_scale,
        #     unit=unit,
        #     desc=desc,
        #     **kwargs,
        # )
        original_fn = fn

        def _wrapped(carry, x, *args, **kwargs):
            # from jax.sharding import SingleDeviceSharding
            # before = jax.experimental.io_callback(
            #     time.time, jax.ShapeDtypeStruct(shape=(1,), dtype=float)
            # )
            carry, out = original_fn(carry, x, *args, **kwargs)
            # after = jax.experimental.io_callback(
            #     time.time, jax.ShapeDtypeStruct(shape=(1,), dtype=float)
            # )
            # jax.debug.print("Step {}: {} steps per second", x, unit_scale / (after - before))
            # jax.debug.print()
            # jax.experimental.io_callback(pbar.update, jax.ShapeDtypeStruct((1,), bool))
            return carry, out

        fn = _wrapped
    else:
        fn = scan_tqdm(
            length,
            initial=initial,
            total=total,
            disable=disable,
            unit_scale=unit_scale,
            unit=unit,
            desc=desc,
            **kwargs,
        )(fn)

    return jax.lax.scan(
        fn,
        init=init,
        xs=xs,
        length=length,
    )


# @scan_with_progress.def_vmap


@chex.dataclass
class PBar:
    id: int
    carry: typing.Any


# @jax.custom_batching.custom_vmap
# @jit
def scan_tqdm(
    n: Static[int],
    print_rate: Static[int | None] = None,
    tqdm_type: Static[str] = "auto",
    desc: Static[str | None] = None,
    initial: Static[float] = 0,
    total: Static[float | None] = None,
    disable: Static[bool] = False,
    unit_scale: Static[int | float] = False,
    unit: Static[str] = "it",
    **kwargs,
) -> typing.Callable:
    """Tqdm progress bar for a JAX scan.

    Parameters
    ----------
    n : int
        Number of scan steps/iterations.
    print_rate : int
        Optional integer rate at which the progress bar will be updated,
        by default the print rate will 1/20th of the total number of steps.
    tqdm_type: str
        Type of progress-bar, should be one of "auto", "std", or "notebook".
    **kwargs
        Extra keyword arguments to pass to tqdm.

    Returns
    -------
    typing.Callable:
        Progress bar wrapping function.
    """

    update_progress_bar, close_tqdm = build_tqdm(
        n,
        print_rate,
        tqdm_type,
        desc=desc,
        initial=initial,
        total=total,
        disable=disable,
        unit_scale=unit_scale,
        unit=unit,
        **kwargs,
    )

    def _scan_tqdm(func):
        """Decorator that adds a tqdm progress bar to `body_fun` used in `jax.lax.scan`.

        Note that `body_fun` must either be looping over `jnp.arange(n)`,
        or be looping over a tuple who's first element is `jnp.arange(n)`
        This means that `iter_num` is the current iteration number
        """

        def wrapper_progress_bar(carry, x):
            if type(x) is tuple:
                iter_num, *_ = x
            else:
                iter_num = x

            if isinstance(carry, PBar):
                bar_id = carry.id
                carry = carry.carry
                carry, x = update_progress_bar((carry, x), iter_num, bar_id=bar_id)
                result = func(carry, x)
                result = (PBar(id=bar_id, carry=result[0]), result[1])
                return close_tqdm(result, iter_num, bar_id=bar_id)
            else:
                carry, x = update_progress_bar((carry, x), iter_num)
                result = func(carry, x)
                return close_tqdm(result, iter_num)

        return wrapper_progress_bar

    return _scan_tqdm


# idea; Would like to use a single pbar when under the vmap / shard_map context and allow the ordered callbacks.
# @scan_tqdm.def_vmap
# def scan_tqdm_vmap_rule(
#     axis_size: int,
#     in_batched,
#     n: int,
#     print_rate: int | None = None,
#     tqdm_type: Static[str] = "auto",
#     # length: Static[int],
#     desc: Static[str | None] = None,
#     initial: Static[float] = 0,
#     total: Static[float | None] = None,
#     disable: Static[bool] = False,
#     unit_scale: Static[int | float] = False,
#     unit: Static[str] = "it",
# ):
#     # do a single progress bar (with a different desc or unit perhaps?)
#     out_batched = True
#     return scan_tqdm(
#         n=n,
#         print_rate=print_rate,
#         tqdm_type=tqdm_type,
#         desc=(desc or "") + f" with Vmap of size {axis_size}",
#         initial=initial,
#         total=total,
#         disable=disable,
#         unit_scale=unit_scale,
#         unit=unit,
#     ), out_batched


def loop_tqdm(
    n: int,
    print_rate: int | None = None,
    tqdm_type: str = "auto",
    **kwargs,
) -> typing.Callable:
    """Tqdm progress bar for a JAX fori_loop.

    Parameters
    ----------
    n: int
        Number of iterations.
    print_rate: int
        Optional integer rate at which the progress bar will be updated,
        by default the print rate will 1/20th of the total number of steps.
    tqdm_type: str
        Type of progress-bar, should be one of "auto", "std", or "notebook".
    **kwargs
        Extra keyword arguments to pass to tqdm.

    Returns
    -------
    typing.Callable:
        Progress bar wrapping function.
    """

    update_progress_bar, close_tqdm = build_tqdm(n, print_rate, tqdm_type, **kwargs)

    def _loop_tqdm(func):
        """Decorator that adds a tqdm progress bar to `body_fun` used in `jax.lax.fori_loop`."""

        def wrapper_progress_bar(i, val):
            if isinstance(val, PBar):
                bar_id = val.id
                val = val.carry
                i, val = update_progress_bar((i, val), i, bar_id=bar_id)
                result = func(i, val)
                result = PBar(id=bar_id, carry=result)
                return close_tqdm(result, i, bar_id=bar_id)
            else:
                i, val = update_progress_bar((i, val), i)
                result = func(i, val)
                return close_tqdm(result, i)

        return wrapper_progress_bar

    return _loop_tqdm


def build_tqdm(
    n: int,
    print_rate: int | None,
    tqdm_type: str,
    **kwargs,
) -> tuple[typing.Callable, typing.Callable]:
    """Build the tqdm progress bar on the host.

    Parameters
    ----------
    n: int
        Number of updates
    print_rate: int
        Optional integer rate at which the progress bar will be updated,
        If ``None`` the print rate will 1/20th of the total number of steps.
    tqdm_type: str
        Type of progress-bar, should be one of "auto", "std", or "notebook".
    **kwargs
        Extra keyword arguments to pass to tqdm.
    """

    if tqdm_type not in ("auto", "std", "notebook"):
        raise ValueError(
            f'tqdm_type should be one of "auto", "std", or "notebook" but got "{tqdm_type}"'
        )
    pbar = getattr(tqdm, tqdm_type).tqdm

    desc = kwargs.pop("desc", f"Running for {n:,} iterations")
    message = kwargs.pop("message", desc)
    position_offset = kwargs.pop("position", 0)

    for kwarg in ("total", "mininterval", "maxinterval", "miniters"):
        kwargs.pop(kwarg, None)

    tqdm_bars = dict()

    if print_rate is None:
        if n > 20:
            print_rate = int(n / 20)
        else:
            print_rate = 1
    else:
        if print_rate < 1:
            raise ValueError(f"Print rate should be > 0 got {print_rate}")
        elif print_rate > n:
            raise ValueError(
                f"Print rate should be less than the number of steps {n}, got {print_rate}"
            )

    remainder = n % print_rate
    remainder = remainder if remainder > 0 else print_rate

    def _define_tqdm(bar_id: int):
        bar_id = int(bar_id)
        tqdm_bars[bar_id] = pbar(
            total=n,
            position=bar_id + position_offset,
            desc=message,
            **kwargs,
        )

    def _update_tqdm(bar_id: int):
        tqdm_bars[int(bar_id)].update(print_rate)

    def _close_tqdm(bar_id: int):
        _pbar = tqdm_bars.pop(int(bar_id))
        _pbar.update(remainder)
        _pbar.clear()
        _pbar.close()

    def update_progress_bar(carry: typing.Any, iter_num: int, bar_id: int = 0):
        """Updates tqdm from a JAX scan or loop."""

        def _inner_init(_i, _carry):
            callback(_define_tqdm, bar_id, ordered=True)
            return _carry

        def _inner_update(i, _carry):
            _ = jax.lax.cond(
                i % print_rate == 0,
                lambda: callback(_update_tqdm, bar_id, ordered=True),
                lambda: None,
            )
            return _carry

        carry = jax.lax.cond(
            iter_num == 0,
            _inner_init,
            _inner_update,
            iter_num,
            carry,
        )

        return carry

    def close_tqdm(result: typing.Any, iter_num: int, bar_id: int = 0):
        def _inner_close(_result):
            callback(_close_tqdm, bar_id, ordered=True)
            return _result

        result = jax.lax.cond(iter_num + 1 == n, _inner_close, lambda r: r, result)
        return result

    return update_progress_bar, close_tqdm


def save_params(params: dict, filename: str | os.PathLike) -> None:
    flattened_dict = flatten_dict(params, sep=",")
    save_file(flattened_dict, filename)  # type: ignore


def load_params(filename: str | os.PathLike) -> dict:
    flattened_dict = load_file(filename)
    return unflatten_dict(flattened_dict, sep=",")


def get_mesh_axis_size(axis_name: str, mesh: Mesh | AbstractMesh | None = None) -> int | None:
    mesh = mesh if mesh is not None else get_abstract_mesh()
    if axis_name not in mesh.axis_names:
        return None
    return mesh.axis_sizes[mesh.axis_names.index(axis_name)]
