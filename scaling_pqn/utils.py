from collections.abc import Callable

import jax
from jax_tqdm import scan_tqdm
from xtils.jitpp import Static, jit


@jax.custom_batching.custom_vmap
@jit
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
    if desc:
        kwargs["desc"] = desc
    return jax.lax.scan(
        scan_tqdm(
            length,
            initial=initial,
            total=total,
            disable=disable,
            unit_scale=unit_scale,
            unit=unit,
            **kwargs,
        )(fn),
        init=init,
        xs=xs,
        length=length,
    )


@scan_with_progress.def_vmap
@jit
def scan_vmap_rule[Carry, In: int | jax.Array, Out](
    axis_size: int,
    in_batched,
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
):
    # do a single progress bar (with a different desc or unit perhaps?)
    out_batched = True
    return scan_with_progress(
        fn,
        init=init,
        xs=xs,
        length=length,
        desc=(desc or "") + f" with Vmap of size {axis_size}",
        initial=initial,
        total=total,
        disable=disable,
        unit_scale=unit_scale,
        unit=unit,
    ), out_batched
