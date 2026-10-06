"""Spherical Bessel and Hankel functions as order tables (issue #22 [2.5]).

Port of ``treams/special/_bessel.pyx:34-56`` (``spherical_hankel1/2`` and their
derivatives, via AMOS ``hankel1/2(n + 1/2, z)``) and of scipy's ``spherical_jn`` /
``spherical_yn``, which treams re-exports (``special/__init__.py:194-240``).

Evaluation (ADR-002, amended in #22). All orders ``0..nmax`` come from fixed-length
recurrences (``treax.special._recurrence``) seeded with the closed forms
``j_0 = sin z / z``, ``j_1``, ``h_0``, ``h_1``:

* ``h_s``, the Hankel function that decays away from the real axis (``h^(1)`` for
  ``Im z >= 0``, ``h^(2)`` for ``Im z < 0``), by upward recurrence. It is the dominant
  solution in the order, so this is stable everywhere.
* ``j_n`` by upward recurrence where that is stable (``|z| > nmax`` and
  ``nmax^2 |Im z| <= 3 |z|^2``), otherwise by the Miller backward ratio recurrence
  from the static start order ``3 nmax + 30``, normalised with ``j_0`` or ``j_1``.
  (The spike's rule "upward for ``|z| > nmax``" loses up to 3 digits per 10 orders
  for complex ``z``: 4e-3 relative error at ``nmax = 60``, ``z = 90 + 38i``.)
* The other functions follow without cancellation:
  ``h_b = 2 j - h_s`` for the growing Hankel function (upward recurrence of it is
  unstable: 1e16 relative error at ``z = 13 + 41i``), and
  ``y = -i s (h_s - j)`` with ``s = sign(Im z)``. For real input ``y_n`` is computed
  by upward recurrence in real arithmetic.

Maximum relative error against mpmath (40 digits) for ``nmax <= 60``,
``|z| in [1e-6, 1e3]``, ``|Im z| <= 300``: about 1e-14 (see the tests and
``docs/benchmarks/2.5.md``); values below ~1e-290 lose digits and underflow to 0.

Derivatives use ``f_n' = f_{n-1} - (n + 1) / z f_n`` and ``f_0' = -f_1`` (DLMF 10.51.2,
as scipy) and are also the ``custom_jvp`` of every table.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.typing import ArrayLike

from treax.special._recurrence import (
    check_order,
    from_ratios,
    miller_ratios,
    upward,
)

#: upward recurrence for j_n where |z| > nmax and nmax^2 |Im z| <= _C_UP |z|^2
_C_UP = 3.0


def _mstart(nmax: int) -> int:
    """Static start order of the Miller recurrence (validated in #22)."""
    return 3 * nmax + 30


def _real_dtype(z):
    return jnp.result_type(z, 1.0)


def _complex_dtype(z):
    return jnp.result_type(z, 1j)


def _prep(z, dtype):
    z = jnp.asarray(z)
    z = z.astype(dtype)
    zero = z == 0
    zs = jnp.where(zero, jnp.ones((), dtype), z)
    return z, zero, zs


def _coef(zs):
    return lambda n: (2 * n + 1) / zs


def _j_raw(nmax: int, z: jnp.ndarray) -> jnp.ndarray:
    """j_0..j_nmax (nmax >= 1) in the dtype of z."""
    z, zero, zs = _prep(z, z.dtype)
    s, c = jnp.sin(zs), jnp.cos(zs)
    j0 = s / zs
    j1 = (j0 - c) / zs
    coef = _coef(zs)
    up = upward(nmax, j0, j1, coef)
    mil = from_ratios(j0, j1, miller_ratios(nmax, _mstart(nmax), coef, zs))
    az = jnp.abs(zs)
    use_up = (az > nmax) & (nmax**2 * jnp.abs(jnp.imag(zs)) <= _C_UP * az**2)
    t = jnp.where(use_up[..., None], up, mil)
    delta = (jnp.arange(nmax + 1) == 0).astype(t.dtype)
    t = jnp.where(zero[..., None], delta, t)
    # scipy: j_n(+-inf) = 0 on the real axis (sin z / z has no limit in floats)
    real_inf = (jnp.isinf(jnp.real(z)) & (jnp.imag(z) == 0))[..., None]
    return jnp.where(real_inf, jnp.zeros((), t.dtype), t)


def _hs_raw(nmax: int, z: jnp.ndarray):
    """Decaying Hankel function (h1 for Im z >= 0, else h2) and its sign s."""
    z, zero, zs = _prep(z, z.dtype)
    rdtype = jnp.finfo(z.dtype).dtype
    s = jnp.where(jnp.imag(zs) >= 0, 1.0, -1.0).astype(rdtype)
    e = jnp.exp(1j * s * zs)
    h0 = -1j * s * e / zs
    h1 = -e * (zs + 1j * s) / (zs * zs)
    return upward(nmax, h0, h1, _coef(zs)), s, zero


def _nan_at_zero(t, zero):
    return jnp.where(zero[..., None], jnp.array(jnp.nan, t.dtype), t)


def _yr_raw(nmax: int, z: jnp.ndarray) -> jnp.ndarray:
    """y_n for real z: upward recurrence in real arithmetic (y is dominant)."""
    z, zero, zs = _prep(z, z.dtype)
    s, c = jnp.sin(zs), jnp.cos(zs)
    y0 = -c / zs
    y1 = (y0 - s) / zs
    t = upward(nmax, y0, y1, _coef(zs))
    t = jnp.where(zero[..., None], jnp.array(-jnp.inf, t.dtype), t)  # like scipy
    return jnp.where(jnp.isinf(z)[..., None], jnp.zeros((), t.dtype), t)


def _yc_raw(nmax: int, z: jnp.ndarray) -> jnp.ndarray:
    hs, s, zero = _hs_raw(nmax, z)
    j = _j_raw(nmax, z)
    t = -1j * s[..., None] * (hs - j)
    t = _nan_at_zero(t, zero)
    real_inf = (jnp.isinf(jnp.real(z)) & (jnp.imag(z) == 0))[..., None]
    return jnp.where(real_inf, jnp.zeros((), t.dtype), t)


def _h_raw(kind: int, nmax: int, z: jnp.ndarray) -> jnp.ndarray:
    hs, s, zero = _hs_raw(nmax, z)
    small = (s > 0) if kind == 1 else (s < 0)

    def mixed():
        return jnp.where(small[..., None], hs, 2 * _j_raw(nmax, z) - hs)

    # j_n (and its Miller recurrence) is only needed on the growing side, e.g.
    # Im z < 0 for h1: skip it when no element is there (real wave numbers)
    t = lax.cond(jnp.all(small), lambda: hs, mixed)
    return _nan_at_zero(t, zero)


def _derivative(t: jnp.ndarray, z: jnp.ndarray, at_zero: jnp.ndarray | None):
    """Derivative table from a table with at least two orders (DLMF 10.51.2).

    ``f_0' = -f_1``, ``f_n' = f_{n-1} - (n + 1) / z f_n``; returns the same number of
    orders as ``t``. ``at_zero`` is the value at z = 0 (NaN if None).
    """
    zero = z == 0
    zs = jnp.where(zero, jnp.ones((), z.dtype), z)
    n = jnp.arange(t.shape[-1], dtype=jnp.finfo(t.dtype).dtype)
    d0 = -t[..., 1:2]
    dn = t[..., :-1] - (n[1:] + 1) / zs[..., None] * t[..., 1:]
    d = jnp.concatenate([d0, dn], -1)
    if at_zero is None:
        at_zero = jnp.array(jnp.nan, d.dtype)
    return jnp.where(zero[..., None], at_zero, d)


def _j_at_zero(norders, dtype):
    # j_0'(0) = -0.0 (scipy), j_1'(0) = 1/3, else 0
    v = np.zeros(norders)
    v[0] = -0.0
    if norders > 1:
        v[1] = 1 / 3
    return jnp.asarray(v, dtype)


def _y_real_at_zero(norders, dtype):
    # scipy: y_0'(0) = inf, y_n'(0) = nan for n >= 1
    v = np.full(norders, np.nan)
    v[0] = np.inf
    return jnp.asarray(v, dtype)


def _make_table(raw: Callable, at_zero: Callable | None, doc: str):
    """Wrap ``raw(nmax, z)`` into a table function with an analytic custom_jvp."""

    @partial(jax.custom_jvp, nondiff_argnums=(0,))
    def table(nmax, z):
        return raw(max(nmax, 1), z)[..., : nmax + 1]

    @table.defjvp
    def table_jvp(nmax, primals, tangents):
        (z,) = primals
        (dz,) = tangents
        ext = table(max(nmax, 1), z)
        az = None if at_zero is None else at_zero(ext.shape[-1], ext.dtype)
        d = _derivative(ext, z, az)
        return ext[..., : nmax + 1], d[..., : nmax + 1] * dz[..., None]

    def d_table(nmax, z):
        ext = table(max(nmax, 1), z)
        az = None if at_zero is None else at_zero(ext.shape[-1], ext.dtype)
        return _derivative(ext, z, az)[..., : nmax + 1]

    table.__doc__ = doc
    return table, d_table


_jn_table, _jn_d_table = _make_table(_j_raw, _j_at_zero, "j_n table")
_yn_real_table, _yn_real_d_table = _make_table(_yr_raw, _y_real_at_zero, "y_n real")
_yn_cplx_table, _yn_cplx_d_table = _make_table(_yc_raw, None, "y_n complex")
_h1_table, _h1_d_table = _make_table(partial(_h_raw, 1), None, "h1_n table")
_h2_table, _h2_d_table = _make_table(partial(_h_raw, 2), None, "h2_n table")


def _as_real_or_complex(z):
    z = jnp.asarray(z)
    return z.astype(_real_dtype(z))


def _as_complex(z):
    z = jnp.asarray(z)
    return z.astype(_complex_dtype(z))


def _is_complex(z):
    return jnp.issubdtype(z.dtype, jnp.complexfloating)


# ----------------------------------------------------------------------------- tables


def spherical_jn_table(nmax: int, z: ArrayLike) -> jnp.ndarray:
    """Spherical Bessel functions of the first kind ``j_0(z) .. j_nmax(z)``.

    Same values as scipy's ``spherical_jn`` (which treams re-exports,
    ``special/__init__.py:194``), for all orders at once (ADR-002). Real input gives
    real output, complex input complex output. ``j_n(0) = delta_{n0}``.

    Args:
        nmax: Static maximal order, ``>= 0``.
        z: Real or complex argument, any shape.

    Returns:
        Array ``(*z.shape, nmax + 1)``.
    """
    return _jn_table(check_order(nmax), _as_real_or_complex(z))


def spherical_jn_d_table(nmax: int, z: ArrayLike) -> jnp.ndarray:
    """Derivatives ``j_n'(z)`` for ``n = 0..nmax`` (``spherical_jn(n, z, True)``).

    ``j_1'(0) = 1/3`` and ``j_n'(0) = 0`` otherwise, like scipy.

    Args:
        nmax: Static maximal order, ``>= 0``.
        z: Real or complex argument.

    Returns:
        Array ``(*z.shape, nmax + 1)``.
    """
    return _jn_d_table(check_order(nmax), _as_real_or_complex(z))


def spherical_yn_table(nmax: int, z: ArrayLike) -> jnp.ndarray:
    """Spherical Bessel functions of the second kind ``y_0(z) .. y_nmax(z)``.

    Same values as scipy's ``spherical_yn``. Real input gives real output (``-inf``
    at 0, like scipy); complex input gives complex output (NaN at 0).

    Args:
        nmax: Static maximal order, ``>= 0``.
        z: Real or complex argument.

    Returns:
        Array ``(*z.shape, nmax + 1)``.
    """
    z = _as_real_or_complex(z)
    nmax = check_order(nmax)
    return _yn_cplx_table(nmax, z) if _is_complex(z) else _yn_real_table(nmax, z)


def spherical_yn_d_table(nmax: int, z: ArrayLike) -> jnp.ndarray:
    """Derivatives ``y_n'(z)`` for ``n = 0..nmax`` (``spherical_yn(n, z, True)``).

    Args:
        nmax: Static maximal order, ``>= 0``.
        z: Real or complex argument.

    Returns:
        Array ``(*z.shape, nmax + 1)``.
    """
    z = _as_real_or_complex(z)
    nmax = check_order(nmax)
    if _is_complex(z):
        return _yn_cplx_d_table(nmax, z)
    return _yn_real_d_table(nmax, z)


def spherical_hankel1_table(nmax: int, z: ArrayLike) -> jnp.ndarray:
    """Spherical Hankel functions of the first kind ``h_n^(1)(z)``, ``n = 0..nmax``.

    treams: ``spherical_hankel1(n, z) = sqrt(pi / (2 z)) hankel1(n + 1/2, z)``
    (``_bessel.pyx:34-36``). Always complex; real ``z`` is taken as ``z + 0j``.
    At ``z = 0`` the result is NaN (treams raises ``ZeroDivisionError``, see
    ``docs/treams_discrepancies.md``).

    Args:
        nmax: Static maximal order, ``>= 0``.
        z: Real or complex argument.

    Returns:
        Complex array ``(*z.shape, nmax + 1)``.
    """
    return _h1_table(check_order(nmax), _as_complex(z))


def spherical_hankel1_d_table(nmax: int, z: ArrayLike) -> jnp.ndarray:
    """Derivatives of ``h_n^(1)`` for ``n = 0..nmax`` (``_bessel.pyx:39-43``).

    Args:
        nmax: Static maximal order, ``>= 0``.
        z: Real or complex argument.

    Returns:
        Complex array ``(*z.shape, nmax + 1)``.
    """
    return _h1_d_table(check_order(nmax), _as_complex(z))


def spherical_hankel2_table(nmax: int, z: ArrayLike) -> jnp.ndarray:
    """Spherical Hankel functions of the second kind ``h_n^(2)(z)``, ``n = 0..nmax``.

    treams: ``sqrt(pi / (2 z)) hankel2(n + 1/2, z)`` (``_bessel.pyx:46-48``).

    Args:
        nmax: Static maximal order, ``>= 0``.
        z: Real or complex argument.

    Returns:
        Complex array ``(*z.shape, nmax + 1)``.
    """
    return _h2_table(check_order(nmax), _as_complex(z))


def spherical_hankel2_d_table(nmax: int, z: ArrayLike) -> jnp.ndarray:
    """Derivatives of ``h_n^(2)`` for ``n = 0..nmax`` (``_bessel.pyx:51-55``).

    Args:
        nmax: Static maximal order, ``>= 0``.
        z: Real or complex argument.

    Returns:
        Complex array ``(*z.shape, nmax + 1)``.
    """
    return _h2_d_table(check_order(nmax), _as_complex(z))


# ------------------------------------------------------------- treams-style wrappers


def _static_orders(n) -> np.ndarray:
    if isinstance(n, jax.core.Tracer):
        raise TypeError(
            "the order n must be static (host int or NumPy array); for traced orders "
            "compute a *_table(nmax, z) and gather from it"
        )
    arr = np.asarray(n)
    if arr.dtype.kind not in "iub":
        if arr.dtype.kind != "f" or not np.all(arr == np.round(arr)):
            raise ValueError(f"orders must be integers, got {n!r}")
        arr = arr.astype(np.int64)
    if np.any(arr < 0):
        raise ValueError(f"orders must be >= 0, got {n!r}")
    return arr.astype(np.int64)


def _gather(table_fn: Callable, n, z) -> jnp.ndarray:
    n = _static_orders(n)
    z = jnp.asarray(z)
    nmax = int(n.max()) if n.size else 0
    t = table_fn(nmax, z)
    if n.ndim == 0:
        return t[..., int(n)]
    shape = jnp.broadcast_shapes(n.shape, z.shape)
    t = jnp.broadcast_to(t, (*shape, nmax + 1))
    idx = jnp.broadcast_to(jnp.asarray(n), shape)[..., None]
    return jnp.take_along_axis(t, idx, axis=-1)[..., 0]


def spherical_jn(n: ArrayLike, z: ArrayLike, derivative: bool = False) -> jnp.ndarray:
    """Spherical Bessel function of the first kind (scipy/treams ``spherical_jn``).

    Gathers from :func:`spherical_jn_table` with ``nmax = max(n)``.

    Args:
        n: Static non-negative integer order(s), broadcast with ``z``.
        z: Real or complex argument.
        derivative: Return ``j_n'(z)`` instead.

    Returns:
        Array with the broadcast shape of ``n`` and ``z``.
    """
    return _gather(spherical_jn_d_table if derivative else spherical_jn_table, n, z)


def spherical_yn(n: ArrayLike, z: ArrayLike, derivative: bool = False) -> jnp.ndarray:
    """Spherical Bessel function of the second kind (scipy/treams ``spherical_yn``).

    Args:
        n: Static non-negative integer order(s), broadcast with ``z``.
        z: Real or complex argument.
        derivative: Return ``y_n'(z)`` instead.

    Returns:
        Array with the broadcast shape of ``n`` and ``z``.
    """
    return _gather(spherical_yn_d_table if derivative else spherical_yn_table, n, z)


def spherical_jn_d(n: ArrayLike, z: ArrayLike) -> jnp.ndarray:
    """Derivative of ``j_n`` (treams ``special/__init__.py:217``)."""
    return spherical_jn(n, z, True)


def spherical_yn_d(n: ArrayLike, z: ArrayLike) -> jnp.ndarray:
    """Derivative of ``y_n`` (treams ``special/__init__.py:238``)."""
    return spherical_yn(n, z, True)


def spherical_hankel1(n: ArrayLike, z: ArrayLike) -> jnp.ndarray:
    """Spherical Hankel function of the first kind (``_bessel.pyx:34``).

    Args:
        n: Static non-negative integer order(s), broadcast with ``z``.
        z: Real or complex argument.

    Returns:
        Complex array with the broadcast shape of ``n`` and ``z``.
    """
    return _gather(spherical_hankel1_table, n, z)


def spherical_hankel1_d(n: ArrayLike, z: ArrayLike) -> jnp.ndarray:
    """Derivative of the spherical Hankel function of the first kind (``:39``)."""
    return _gather(spherical_hankel1_d_table, n, z)


def spherical_hankel2(n: ArrayLike, z: ArrayLike) -> jnp.ndarray:
    """Spherical Hankel function of the second kind (``_bessel.pyx:46``)."""
    return _gather(spherical_hankel2_table, n, z)


def spherical_hankel2_d(n: ArrayLike, z: ArrayLike) -> jnp.ndarray:
    """Derivative of the spherical Hankel function of the second kind (``:51``)."""
    return _gather(spherical_hankel2_d_table, n, z)
