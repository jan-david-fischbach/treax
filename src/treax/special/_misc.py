"""Miscellaneous helpers (port of treams/special/_misc.pyx).

Issue: E2.1 (misc helpers). ``minusonepow`` is implemented as the bootstrap example
kernel. ``safe_where`` and ``safe_div`` implement the double-where policy of ADR-004
(issue E1.3). The remaining helpers (``ipow``, log-space factorial ratios, ``csqrt``)
are part of E2.1.
"""

from collections.abc import Callable

import jax.numpy as jnp
from jax.typing import ArrayLike


def minusonepow(l: ArrayLike) -> jnp.ndarray:  # noqa: E741
    """Compute ``(-1) ** l`` for integer ``l`` (also negative), elementwise.

    Port of ``treams.special._misc.minusonepow`` (_misc.pyx:71).

    Args:
        l: Integer array.

    Returns:
        Integer array with entries ``1`` or ``-1``.
    """
    l = jnp.asarray(l)  # noqa: E741
    return 1 - 2 * (l % 2)


def safe_where(
    cond: ArrayLike,
    f: Callable[..., jnp.ndarray],
    x: ArrayLike | tuple[ArrayLike, ...],
    fallback: ArrayLike,
    safe_x: ArrayLike | tuple[ArrayLike, ...] = 1.0,
) -> jnp.ndarray:
    """Evaluate ``where(cond, f(x), fallback)`` with finite gradients (double where).

    A plain ``jnp.where(cond, f(x), fallback)`` still differentiates ``f`` at the
    entries where ``cond`` is false. If ``f`` is singular there (``1 / x`` at 0,
    ``log`` at 0 ...), the cotangent ``0 * inf`` is NaN. Here ``f`` only ever sees
    ``safe_x`` at those entries, so the gradient there is the gradient of
    ``fallback`` (0 for a constant), never NaN (ADR-004).

    Args:
        cond: Boolean array, true where ``f(x)`` is valid. Broadcasts with ``x``.
        f: Elementwise function. Called once, with the same number of arguments as
            there are entries in ``x``.
        x: Argument of ``f``, or a tuple of arguments.
        fallback: Value where ``cond`` is false. Broadcasts with ``f(x)``.
        safe_x: Replacement argument(s) at the masked entries. Must be a point where
            ``f`` and its derivative are finite. A tuple if ``x`` is a tuple.

    Returns:
        Array with the broadcast shape of ``cond``, ``f(x)`` and ``fallback``.
    """
    xs = x if isinstance(x, tuple) else (x,)
    safe = safe_x if isinstance(safe_x, tuple) else (safe_x,) * len(xs)
    if len(safe) != len(xs):
        raise ValueError(f"got {len(xs)} arguments but {len(safe)} safe values")
    cond = jnp.asarray(cond)
    xs = tuple(
        jnp.where(cond, xi, jnp.asarray(si, dtype=jnp.result_type(xi)))
        for xi, si in zip(xs, safe, strict=True)
    )
    return jnp.where(cond, f(*xs), fallback)


def safe_div(a: ArrayLike, b: ArrayLike, fallback: ArrayLike = 0.0) -> jnp.ndarray:
    """Divide ``a / b``, returning ``fallback`` where ``b == 0``, with finite gradients.

    Use it only where the treams value at ``b == 0`` is a known limit (for example
    0 for a vanishing prefactor). Genuine poles keep ``inf``/``NaN`` like treams.

    Args:
        a: Numerator.
        b: Denominator (real or complex).
        fallback: Value where ``b == 0``.

    Returns:
        ``a / b`` where ``b != 0``, else ``fallback``, broadcast over all arguments.
    """
    a = jnp.asarray(a)
    b = jnp.asarray(b)
    nonzero = b != 0
    b_safe = jnp.where(nonzero, b, jnp.ones((), dtype=b.dtype))
    return jnp.where(nonzero, a / b_safe, fallback)
