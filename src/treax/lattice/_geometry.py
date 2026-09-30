"""Lattice geometry helpers (issue #37 [4.1]).

Port of ``treams/lattice/_misc.pyx`` and the geometry gufuncs of
``treams/lattice/_gufuncs.pyx`` (``volume``/``area``, ``reciprocal``).

``area``, ``volume`` and ``reciprocal`` are JAX functions: they broadcast over leading
axes (for example a leading ``K`` axis) and are differentiable in the lattice vectors.
``cube``, ``cubeedge`` and ``diffr_orders_circle`` return host NumPy point sets. They
fix array shapes, so they are static by construction; ``cube`` and ``cubeedge`` are
cached and return read-only arrays.
"""

import functools
import itertools

import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

__all__ = [
    "area",
    "cube",
    "cubeedge",
    "diffr_orders_circle",
    "reciprocal",
    "volume",
]


def _vectors(a, dims):
    a = jnp.asarray(a)
    a = a.astype(jnp.result_type(a.dtype, float))
    if a.ndim < 2 or a.shape[-1] != a.shape[-2] or a.shape[-1] not in dims:
        raise ValueError(f"lattice vectors must have shape (..., d, d), got {a.shape}")
    return a


def _cross(u, v):
    return jnp.stack(
        [
            u[..., 1] * v[..., 2] - u[..., 2] * v[..., 1],
            u[..., 2] * v[..., 0] - u[..., 0] * v[..., 2],
            u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0],
        ],
        axis=-1,
    )


def volume(a: ArrayLike) -> jnp.ndarray:
    """Signed volume (3d) or area (2d) spanned by the rows of ``a``.

    Port of ``treams.lattice.volume`` (``_misc.pyx:9-19``, gufunc ``(i,i)->()``). The
    sign gives the handedness of the vectors.

    Args:
        a: Lattice vectors as rows, shape ``(..., 2, 2)`` or ``(..., 3, 3)``.

    Returns:
        The signed volume, shape ``(...)``.

    Raises:
        ValueError: If ``a`` is not a stack of 2x2 or 3x3 matrices.
    """
    a = _vectors(a, (2, 3))
    if a.shape[-1] == 2:
        return a[..., 0, 0] * a[..., 1, 1] - a[..., 0, 1] * a[..., 1, 0]
    return jnp.sum(a[..., 0, :] * _cross(a[..., 1, :], a[..., 2, :]), axis=-1)


area = volume
"""Alias of :func:`volume`, as in treams (``area = volume``)."""


def reciprocal(a: ArrayLike) -> jnp.ndarray:
    """Reciprocal lattice vectors ``b`` with ``a_i . b_j = 2 pi delta_ij``.

    Port of ``treams.lattice.reciprocal`` (``_misc.pyx:81-116``, ``recvec2`` and
    ``recvec3``).

    Args:
        a: Lattice vectors as rows, shape ``(..., 2, 2)`` or ``(..., 3, 3)``.

    Returns:
        The reciprocal vectors as rows, same shape as ``a``. Linearly dependent
        vectors give NaN (treams raises ``ValueError``; see D28 in
        docs/treams_discrepancies.md).

    Raises:
        ValueError: If ``a`` is not a stack of 2x2 or 3x3 matrices.
    """
    a = _vectors(a, (2, 3))
    vol = volume(a)
    ok = vol != 0
    scale = (2 * np.pi / jnp.where(ok, vol, 1.0))[..., None, None]
    if a.shape[-1] == 2:
        b = jnp.stack(
            [
                jnp.stack([a[..., 1, 1], -a[..., 1, 0]], axis=-1),
                jnp.stack([-a[..., 0, 1], a[..., 0, 0]], axis=-1),
            ],
            axis=-2,
        )
    else:
        a0, a1, a2 = a[..., 0, :], a[..., 1, :], a[..., 2, :]
        b = jnp.stack([_cross(a1, a2), _cross(a2, a0), _cross(a0, a1)], axis=-2)
    return jnp.where(ok[..., None, None], b * scale, jnp.nan)


def _check_cube(d, n):
    if not 1 <= d <= 3:
        raise ValueError(f"Dimension is {d} but must be 1, 2, or 3")
    if n < 0:
        raise ValueError(f"{n} is negative")


@functools.cache
def cube(d: int, n: int) -> np.ndarray:
    """All integer points in the ``d``-dimensional cube ``[-n, n]^d``.

    Port of ``treams.lattice.cube`` (``_misc.pyx``, ``cube_next``). The order is
    treams' order: lexicographic with the last coordinate running fastest.

    Args:
        d: Space dimension, 1, 2 or 3.
        n: Half side length, ``n >= 0``.

    Returns:
        Read-only integer array ``((2 n + 1)^d, d)``.

    Raises:
        ValueError: For ``d`` outside 1..3 or negative ``n`` (as treams).
    """
    d, n = int(d), int(n)
    _check_cube(d, n)
    out = np.array(list(itertools.product(range(-n, n + 1), repeat=d)), dtype=np.int64)
    out.flags.writeable = False
    return out


@functools.cache
def cubeedge(d: int, n: int) -> np.ndarray:
    """All integer points on the surface of the cube ``[-n, n]^d``.

    Port of ``treams.lattice.cubeedge`` (``_misc.pyx``, ``cubeedge_next``). treams'
    iterator visits the surface points in the lexicographic order of :func:`cube`,
    which is the order used here (checked against treams for d = 1..3, n = 0..7).

    Args:
        d: Space dimension, 1, 2 or 3.
        n: Half side length, ``n >= 0``.

    Returns:
        Read-only integer array ``((2 n + 1)^d - (2 n - 1)^d, d)`` (one point for
        ``n = 0``).

    Raises:
        ValueError: For ``d`` outside 1..3 or negative ``n`` (as treams).
    """
    d, n = int(d), int(n)
    _check_cube(d, n)
    pts = cube(d, n)
    out = np.ascontiguousarray(pts[np.abs(pts).max(axis=1) == n])
    out.flags.writeable = False
    return out


def _next_diffr_order(b, rmax, mn):
    """One step of treams' ``_next_diff_or`` (``_misc.pyx:118-167``); None if done."""
    m0, n0 = mn
    if m0 > 0 or (m0 == 0 and n0 > 0):
        return -m0, -n0
    m, n = -m0, -n0
    r2 = rmax * rmax
    if n >= 0:
        x = m * b[0][0] + (n + 1) * b[1][0]
        y = m * b[0][1] + (n + 1) * b[1][1]
        if x * x + y * y <= r2:
            return m, n + 1
        n = 0
    if m != 0:
        x = m * b[0][0] + (n - 1) * b[1][0]
        y = m * b[0][1] + (n - 1) * b[1][1]
        if x * x + y * y <= r2:
            return m, n - 1
    m += 1
    if m * m * (b[0][0] * b[0][0] + b[0][1] * b[0][1]) <= r2:
        return m, 0
    return None


def diffr_orders_circle(b: ArrayLike, rmax: float) -> np.ndarray:
    """Diffraction orders of a 2d reciprocal lattice within a circle.

    Port of ``treams.lattice.diffr_orders_circle`` (``_misc.pyx:118-200``), including
    its visiting order: ``(0, 0)`` first, then each order followed by its negative.
    Like treams, the walk goes along ``n`` for each ``m`` and stops at the first ``m``
    whose point ``(m, 0)`` lies outside the circle, so it assumes a lattice where that
    is the last ``m`` with points inside (true for the usual reduced bases).

    Args:
        b: Reciprocal lattice vectors as rows, shape ``(2, 2)`` (host values).
        rmax: Maximal radius.

    Returns:
        Integer array ``(n, 2)`` of the orders ``(m, n)`` with
        ``|m b_0 + n b_1| <= rmax``, empty ``(0, 2)`` for negative ``rmax``.

    Raises:
        ValueError: If ``b`` does not have shape ``(2, 2)``.
    """
    b = np.asarray(b, dtype=float)
    if b.shape != (2, 2):
        raise ValueError("Wrong shape")
    rmax = float(rmax)
    if rmax < 0:
        return np.empty((0, 2), np.int64)
    bl = b.tolist()
    res = [(0, 0)]
    mn = _next_diffr_order(bl, rmax, (0, 0))
    while mn is not None:
        res.append(mn)
        mn = _next_diffr_order(bl, rmax, mn)
    return np.array(res, dtype=np.int64)
