import dataclasses
import functools
import os
import typing
from collections.abc import Callable, Hashable, Mapping, Sequence
from pathlib import Path
from typing import Any, ParamSpec, TypeVar, overload
import einops
import chex
import hydra
import jax
import jax.core
import jax.experimental
import jax.experimental.shard_map
import optree
from flax.traverse_util import flatten_dict, unflatten_dict
from jax.sharding import AbstractMesh, Mesh, get_abstract_mesh
from jax_tqdm import scan_tqdm
from omegaconf import DictConfig
from safetensors.flax import load_file, save_file
from xtils.jitpp import Static, is_annotated_static


AxisName = Hashable

SCRATCH = Path(os.environ["SCRATCH"]) if "SCRATCH" in os.environ else None
T = TypeVar("T")
P = ParamSpec("P")
OutT = TypeVar("OutT")


def replicate(value: T, mesh: Mesh) -> T:
    # mesh = jax.sharding.get_abstract_mesh()
    # if mesh is None or mesh.size == 1:
    #     return value
    return value
    # return jax.lax.all_gather(value, axis_name="seed", tiled=True)
    return jax.experimental.shard_map.shard_map(
        lambda x: jax.lax.all_gather(x, axis_name="seed", tiled=True),
        mesh=mesh,
        in_specs=jax.sharding.PartitionSpec("seed"),
        out_specs=jax.sharding.PartitionSpec(),
        check_rep=False,
    )(value)


def vmap_positionals(
    fn: Callable[P, OutT],
    in_axes: int | None | Sequence[Any] = 0,
    out_axes: Any = 0,
    axis_name: AxisName | None = None,
    axis_size: int | None = None,
    spmd_axis_name: AxisName | tuple[AxisName, ...] | None = None,
):
    """Vmap the function only along the positional arguments."""

    def _wrapper(*args: P.args, **kwargs: P.kwargs) -> OutT:
        return jax.vmap(
            functools.partial(fn, **kwargs),
            in_axes=in_axes,
            out_axes=out_axes,
            axis_name=axis_name,
            axis_size=axis_size,
            spmd_axis_name=spmd_axis_name,
        )(*args)

    return _wrapper


@typing.dataclass_transform(frozen_default=True, kw_only_default=True)
def dataclass(dataclass_type: type[T]) -> type[T]:
    return register_dataclass(dataclasses.dataclass(frozen=True, kw_only=True)(dataclass_type))


def register_dataclass(dataclass_type: type[T]) -> type[T]:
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
    dc_fields = {f.name: f for f in dataclasses.fields(dataclass_type)}

    annotations: dict[str, type] | None = None
    static_fields: list[str] = []
    data_fields: list[str] = []
    for field in dc_fields.values():
        if not field.init:
            continue  # neither data nor meta field
        if field.metadata.get("static", False):
            static_fields.append(field.name)
            continue

        field_type = field.type
        if isinstance(field_type, str):
            if annotations is None:
                # Do this lazily because it can cause issues with typing-only imports and such.
                annotations = typing.get_type_hints(dataclass_type, include_extras=True)
            field_type = annotations[field.name]

        if is_annotated_static(field_type):
            static_fields.append(field.name)
        else:
            data_fields.append(field.name)

    return jax.tree_util.register_dataclass(
        dataclass_type, meta_fields=static_fields, data_fields=data_fields
    )


def in_shard_map_context() -> bool:
    # mesh_lib.thread_resources.env.physical_mesh
    return get_abstract_mesh() != AbstractMesh((), axis_names=(), axis_types=())


Carry = TypeVar("Carry")
In = TypeVar("In", bound=int | jax.Array | tuple[int | jax.Array, ...])
Out = TypeVar("Out")


# @jit
def scan_with_progress(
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
    return mesh.shape[axis_name]


class MappingMixin:
    @overload
    def get(self, key: str) -> Any: ...

    @overload
    def get(self, key: str, default: T) -> T: ...
    def get(
        self, key: str, default: T | dataclasses._MISSING_TYPE = dataclasses.MISSING
    ) -> T | Any:
        if default is dataclasses.MISSING:
            return getattr(self, key)
        return getattr(self, key, default)

    def __getitem__(self, key: str):
        return getattr(self, key)

    def keys(self):
        return dataclasses.asdict(self).keys()

    def values(self):
        return dataclasses.asdict(self).values()

    def items(self):
        return dataclasses.asdict(self).items()


def instantiate_values(config_dict: DictConfig | dict | None) -> list[Any] | None:
    """Returns the list of objects at the values in this dict of configs.

    This is used for the config of the `trainer/logger` and `trainer/callbacks` fields, where
    we can combine multiple config groups by adding entries in a dict.

    For example, using `trainer/logger=wandb` and `trainer/logger=tensorboard` would result in a
    dict with `wandb` and `tensorboard` as keys, and the corresponding config groups as values.

    This would then return a list with the instantiated WandbLogger and TensorBoardLogger objects.
    """
    if not config_dict:
        return None
    objects_dict = hydra.utils.instantiate(config_dict, _recursive_=True)
    if objects_dict is None:
        return None

    assert isinstance(objects_dict, dict | DictConfig)
    return [v for v in objects_dict.values() if v is not None]


class Proxy:
    """IDEA: A proxy that calls methods as callbacks under jax.jit."""

    def __init__(self, obj: Any):
        self._obj = obj

    def __getattr__(self, name: str) -> Any:
        attribute = getattr(self._obj, name)
        if not callable(attribute):
            return attribute

        def _wrapper(*args, **kwargs):
            if optree.tree_any(lambda v: isinstance(v, jax.core.Tracer), (args, kwargs)):
                return jax.experimental.io_callback(attribute, args, kwargs)

        return _wrapper


def first_val(v: int | jax.Array):
    if not isinstance(v, jax.Array):
        return v
    if v.ndim == 0:
        return v.item()
    if mesh := get_abstract_mesh():
        return (
            v.flatten()
            .at[0]
            .get(out_sharding=jax.NamedSharding(mesh, jax.sharding.PartitionSpec()))  # type: ignore
            .item()
        )
    return v.flatten()[0].item()


def add_prefix(prefix: str, d: Mapping[str, T]) -> dict[str, T]:
    """Add a prefix to all keys in a dictionary."""
    return {f"{prefix}{k}": v for k, v in d.items()}


def rearrange(v: T, pattern: str, **kwargs) -> T:
    """einops.rearrange applicable to pytrees (as well as tensors)."""
    return jax.tree.map(functools.partial(einops.rearrange, pattern=pattern, **kwargs), v)
