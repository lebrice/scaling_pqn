from collections.abc import Callable

import jax
from jax_tqdm import scan_tqdm


def scan_with_progress[
    Carry,
    In: int | jax.Array | tuple[int | jax.Array, ...],
    Out,
](
    fn: Callable[[Carry, In], tuple[Carry, Out]],
    init: Carry,
    xs: In,
    length: int,
    desc: str | None = None,
    **kwargs,
) -> tuple[Carry, Out]:
    if desc:
        kwargs["desc"] = desc
    return jax.lax.scan(
        scan_tqdm(length, **kwargs)(fn),
        init=init,
        xs=xs,
        length=length,
    )
