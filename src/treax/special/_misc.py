"""Miscellaneous helpers (port of treams/special/_misc.pyx).

Issue: E2.1 (misc helpers). ``minusonepow`` is implemented as the bootstrap example
kernel; the remaining helpers (log-space factorial ratios, safe division / double
``where``) are part of E2.1.
"""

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
