"""Order-table machinery shared by the Bessel-type functions (ADR-002).

Private helpers for three-term order recurrences of the form

    f_{n-1} + f_{n+1} = a_n(z) f_n,

which covers the spherical Bessel functions (``a_n = (2n + 1) / z``, #22) and the
cylindrical ones (``a_m = 2m / z``, #23). All loops are fixed-length ``lax.scan``s
over a **static** number of orders, so the functions work under ``jit``, ``vmap`` and
autodiff and cost the same for every element (no divergent lanes on GPU).

Tables put the order on the **last** axis: ``(*z.shape, nmax + 1)``.

Stability (ADR-002, amended in #22):

* ``upward`` is stable for a dominant solution (one that grows with the order at
  least as fast as every other solution), for example ``y_n`` for real ``z`` or the
  exponentially *decaying* Hankel function (``h1`` for ``Im z >= 0``).
* A minimal solution (``j_n``, ``J_m``) needs ``miller_ratios`` (backward) wherever
  it is minimal. See ``treax.special._bessel_sph`` for the region rule.
"""

from __future__ import annotations

import operator
from collections.abc import Callable

import jax.numpy as jnp
from jax import lax

Coef = Callable[[jnp.ndarray], jnp.ndarray]


def check_order(nmax: int, name: str = "nmax") -> int:
    """Validate a static maximal order (ADR-004: static invalid input raises).

    Returns:
        ``nmax`` as a Python int.

    Raises:
        TypeError: If ``nmax`` is not an integer (for example a tracer or a float).
        ValueError: If ``nmax < 0``.
    """
    try:
        n = operator.index(nmax)
    except TypeError as err:
        raise TypeError(f"{name} must be a static Python int, got {nmax!r}") from err
    if n < 0:
        raise ValueError(f"{name} must be >= 0, got {n}")
    return n


def upward(nmax: int, f0: jnp.ndarray, f1: jnp.ndarray, coef: Coef) -> jnp.ndarray:
    """Upward recurrence ``f_{n+1} = coef(n) f_n - f_{n-1}`` for ``n = 1..nmax-1``.

    Args:
        nmax: Static maximal order (>= 0).
        f0: Order-0 values, any shape.
        f1: Order-1 values, same shape (ignored if ``nmax == 0``).
        coef: ``coef(n)`` with ``n`` a scalar of the real dtype of ``f0``; returns the
            recurrence coefficient ``a_n`` broadcastable with ``f0``.

    Returns:
        Table ``(*f0.shape, nmax + 1)``.
    """
    if nmax == 0:
        return f0[..., None]
    if nmax == 1:
        return jnp.stack([f0, f1], axis=-1)

    def step(carry, n):
        fm, f = carry
        fp = coef(n) * f - fm
        return (f, fp), fp

    rdtype = jnp.finfo(f0.dtype).dtype
    _, rest = lax.scan(step, (f0, f1), jnp.arange(1, nmax, dtype=rdtype))
    return jnp.concatenate(
        [f0[..., None], f1[..., None], jnp.moveaxis(rest, 0, -1)], -1
    )


def miller_ratios(nmax: int, mstart: int, coef: Coef, like: jnp.ndarray) -> jnp.ndarray:
    """Backward (Miller) ratio recurrence for the minimal solution.

    ``r_n = f_n / f_{n-1} = 1 / (coef(n) - r_{n+1})`` from ``r_{mstart+1} = 0`` down
    to ``n = 1``. The static start order ``mstart`` must be large enough that the
    minimal solution has converged by ``nmax`` (see the callers).

    Args:
        nmax: Static maximal order (>= 1).
        mstart: Static start order (>= nmax).
        coef: As in :func:`upward`.
        like: Array with the shape and dtype of the ratios.

    Returns:
        Ratios ``r_1 .. r_nmax`` with shape ``(*like.shape, nmax)``.
    """
    if mstart < nmax:
        raise ValueError(f"mstart={mstart} < nmax={nmax}")

    def step(r, n):
        r = 1 / (coef(n) - r)
        return r, r

    rdtype = jnp.finfo(like.dtype).dtype
    # orders mstart .. nmax + 1: carry only (no stacked outputs, O(1) memory)
    r, _ = lax.scan(
        lambda r, n: (step(r, n)[0], None),
        jnp.zeros_like(like),
        jnp.arange(mstart, nmax, -1, dtype=rdtype),
    )
    # orders nmax .. 1: keep the ratios
    _, rs = lax.scan(step, r, jnp.arange(nmax, 0, -1, dtype=rdtype))
    # rs[i] is r_{nmax - i}; return r_1 .. r_nmax in increasing order
    return jnp.moveaxis(rs[::-1], 0, -1)


def from_ratios(f0: jnp.ndarray, f1: jnp.ndarray, ratios: jnp.ndarray) -> jnp.ndarray:
    """Build a table from ratios ``r_n = f_n / f_{n-1}``, anchored at f0 or f1.

    The anchor is whichever of ``f0``, ``f1`` is larger in magnitude, so a zero of
    ``f0`` (or ``f1``) does not spoil the table.

    Args:
        f0: Exact order-0 values.
        f1: Exact order-1 values.
        ratios: ``(*f0.shape, nmax)`` from :func:`miller_ratios`, ``nmax >= 1``.

    Returns:
        Table ``(*f0.shape, nmax + 1)``.
    """
    use0 = (jnp.abs(f0) >= jnp.abs(f1))[..., None]
    from0 = f0[..., None] * jnp.cumprod(ratios, axis=-1)
    ones = jnp.ones_like(ratios[..., :1])
    from1 = f1[..., None] * jnp.cumprod(
        jnp.concatenate([ones, ratios[..., 1:]], -1), axis=-1
    )
    return jnp.concatenate([f0[..., None], jnp.where(use0, from0, from1)], -1)
