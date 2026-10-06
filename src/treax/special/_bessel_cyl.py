"""Cylindrical Bessel and Hankel functions of integer order (issue #23, [2.6]).

Port of scipy's ``jv``, ``yv``, ``hankel1``, ``hankel2`` (AMOS) for integer order and
complex argument, which treams re-exports (``treams/special/__init__.py:195-200``), and
of treams' derivatives ``jv_d``, ``yv_d``, ``hankel1_d``, ``hankel2_d``
(``treams/special/_bessel.pyx:13-62``).

Strategy (ADR-002): order tables. All orders ``0..mmax`` come from one pass of fixed
length; negative orders follow from ``f_{-m} = (-1)^m f_m``. The algorithm has three
parts.

**Seeds** ``J_0, J_1, H^(1)_0, H^(1)_1`` are evaluated in the closed first quadrant
``u = |Re z| + i |Im z|`` and mapped to ``z`` with the reflection formulas below. In the
first quadrant (all expansions with a fixed number of terms, selected with
``jnp.where``):

* ``J_0, J_1``: for ``|u| < 17`` a backward ratio recurrence (Miller) from order 50,
  normalised with ``exp(-iu) = J_0 + 2 sum_m (-i)^m J_m`` (DLMF 10.12.2). In the first
  quadrant the terms of this sum do not cancel (``|exp(-iu)| >= 1``), unlike the usual
  ``1 = J_0 + 2 sum J_2k``, which loses ``exp(|Im u|)``.
* ``H^(1)_0, H^(1)_1``: power series of ``J`` and ``Y`` (DLMF 10.8.1-2) for small
  ``|u|`` and near the real axis, where ``J + iY`` does not cancel; elsewhere for
  ``|u| < 17`` through ``H^(1)_nu(u) = 2/(pi i) e^{-i nu pi/2} K_nu(-iu)`` (DLMF
  10.27.8) with Temme's continued fraction CF2 for ``K_0, K_1`` (Steed's algorithm as
  in Numerical Recipes ``bessik``), 80 steps. This evaluates ``H^(1)`` directly, which
  is exponentially small in the upper half plane, where ``J + iY`` cancels
  (the spike seeds lost 6e-10 there, docs/benchmarks/e1.1.md).
* ``|u| >= 17``: Hankel asymptotic expansions (DLMF 10.17.5-6), 36 terms.

**Orders** (upper half plane ``Im z >= 0``; the lower half plane follows from
``J(conj z) = conj J(z)``, ``H^(1)(conj z) = conj H^(2)(z)``). Shared machinery:
``treax.special._recurrence`` (``upward``, ``miller_ratios``, ``from_ratios``), for the
three-term recurrence ``f_{m-1} + f_{m+1} = a_m(z) f_m`` with ``a_m = 2m / z``
(same form as the spherical case, #22, with ``(2n+1)/z`` there):

* ``H^(1)_m``: upward recurrence (``_recurrence.upward``). It is the dominant solution
  in ``m`` for ``Im z >= 0`` (``|H^(2)_m / H^(1)_m|`` decreases with ``m``), so this is
  stable everywhere.
* ``J_m``: upward recurrence where that is stable (``|z| > mmax`` and
  ``mmax^2 |Im z| <= 3 |z|^2``, the region rule validated for the spherical case in
  #22 and re-checked here against mpmath), otherwise the backward ratio recurrence
  (``_recurrence.miller_ratios``) from the static start order ``3 mmax + 30``,
  normalised with ``J_0`` or ``J_1`` (``_recurrence.from_ratios``). Plain "upward for
  ``|z| > mmax``" loses accuracy along the imaginary direction (ADR-002 amendment).
* ``H^(2)_m = 2 J_m - H^(1)_m`` and ``Y_m = -i (H^(1)_m - J_m)``. Neither cancels in
  the upper half plane. Recurring ``H^(2)`` (or ``Y``) upward directly is unstable
  there (it grows like ``J`` and inherits its cancellation), so it is never done.

Branch cut and special values follow scipy/AMOS: the cut of ``Y`` and ``H`` is the
negative real axis, and a zero imaginary part of either sign selects the upper side
(AMOS ignores the sign of ``-0j``, D21). At ``z = 0``: ``J_0 = 1``, ``J_m = 0``,
``Y_m = -inf`` (``(-1)^m`` for negative ``m``), ``H_m = nan + nan j`` except
``H^(2)_0(0) = nan + inf j``.
"""

import math
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.typing import ArrayLike

from treax.special._gather import compact, take_static
from treax.special._recurrence import check_order, from_ratios, miller_ratios, upward

__all__ = [
    "hankel1",
    "hankel1_d",
    "hankel1_d_table",
    "hankel1_table",
    "hankel2",
    "hankel2_d",
    "hankel2_d_table",
    "hankel2_table",
    "jv",
    "jv_d",
    "jv_d_table",
    "jv_table",
    "yv",
    "yv_d",
    "yv_d_table",
    "yv_table",
]

_EULER_GAMMA = 0.57721566490153286061
_UNROLL = 8

# seed regions in the first quadrant (see the module docstring)
_R_ASYM = 17.0  # Hankel asymptotics for |u| >= _R_ASYM
_R_SERIES = 2.0  # J/Y power series for |u| <= _R_SERIES ...
_R_SERIES_REAL = 4.0  # ... and for |u| <= _R_SERIES_REAL with Im u <= _SERIES_SLOPE |u|
_SERIES_SLOPE = 0.25
_N_SERIES = 24
_N_MILLER_SEED = 50
_N_CF2 = 80
_N_ASYM = 36


def _series_coeffs():
    k = np.arange(_N_SERIES)
    fact = np.array([math.factorial(int(i)) for i in k], dtype=float)
    harm = np.concatenate([[0.0], np.cumsum(1.0 / np.arange(1, _N_SERIES))])
    sgn = (-1.0) ** k
    cj0 = sgn / fact**2  # DLMF 10.8.1 in w = z^2 / 4
    cj1 = sgn / (fact * fact * (k + 1))
    cy0 = -sgn * harm / fact**2  # DLMF 10.8.2 for n = 0
    psi = -2 * _EULER_GAMMA + harm + (harm + 1.0 / (k + 1))  # psi(k+1) + psi(k+2)
    cy1 = sgn * psi / (fact * fact * (k + 1))  # DLMF 10.8.2 for n = 1
    return tuple(tuple(c[::-1].tolist()) for c in (cj0, cj1, cy0, cy1))


_CJ0, _CJ1, _CY0, _CY1 = _series_coeffs()


def _asym_coeffs(nu):
    """a_k(nu) of DLMF 10.17.1 times i^k, highest order first (Horner in 1/z)."""
    a = [1.0 + 0j]
    for k in range(1, _N_ASYM):
        a.append(a[-1] * (4 * nu * nu - (2 * k - 1) ** 2) / (k * 8) * 1j)
    return tuple(a[::-1])


_A0, _A1 = _asym_coeffs(0), _asym_coeffs(1)


def _horner(coeffs, x):
    c = jnp.asarray(coeffs, dtype=jnp.result_type(x.dtype, np.asarray(coeffs).dtype))

    def step(i, acc):
        return acc * x + c[i]

    init = jnp.full_like(x, coeffs[0])
    return lax.fori_loop(1, len(coeffs), step, init, unroll=_UNROLL)


def _seed_series(u):
    """J_0, J_1, H1_0, H1_1 by the power series (DLMF 10.8.1-2)."""
    w = u * u / 4
    lg = jnp.log(u / 2)
    j0 = _horner(_CJ0, w)
    j1 = u / 2 * _horner(_CJ1, w)
    y0 = (2 / jnp.pi) * ((lg + _EULER_GAMMA) * j0 + _horner(_CY0, w))
    y1 = -2 / (jnp.pi * u) + (2 / jnp.pi) * lg * j1
    y1 = y1 - u / (2 * jnp.pi) * _horner(_CY1, w)
    return j0 + 1j * y0, j1 + 1j * y1


def _seed_miller(u):
    """J_0, J_1 by backward ratio recurrence, normalised with exp(-iu) (DLMF 10.12.2).

    One pass: ``r_m = J_m / J_{m-1} = 1 / (2m/u - r_{m+1})`` and
    ``t_m = r_m (c_m + t_{m+1})`` accumulate ``sum_{m>=1} c_m J_m / J_0`` with
    ``c_m = 2 (-i)^m``, so no intermediate value overflows.
    """
    rdt = u.real.dtype
    phase = jnp.asarray([2 * (-1j) ** (k % 4) for k in range(4)], dtype=u.dtype)

    def step(i, carry):
        r, t = carry
        m = _N_MILLER_SEED - i
        r = 1 / (2 * m.astype(rdt) / u - r)
        return r, r * (phase[m % 4] + t)

    zero = jnp.zeros_like(u)
    r1, t = lax.fori_loop(0, _N_MILLER_SEED, step, (zero, zero), unroll=_UNROLL)
    j0 = jnp.exp(-1j * u) / (1 + t)
    return j0, r1 * j0


def _seed_cf2(u):
    """H1_0, H1_1 via K_0, K_1(-iu): Temme CF2 (Steed, NR ``bessik``), fixed length."""
    x = -1j * u
    rdt = u.real.dtype
    b = 2 * (1 + x)
    d = 1 / b
    h = d
    delh = d
    a1 = 0.25
    q = jnp.full_like(x, a1)
    s = 1 + q * delh
    init = (
        jnp.full_like(x, -a1),
        q,
        jnp.zeros_like(x),
        jnp.ones_like(x),
        q,
        b,
        d,
        h,
        delh,
        s,
    )

    def step(i, carry):
        a, c, q1, q2, q, b, d, h, delh, s = carry
        fi = i.astype(rdt)
        a = a - 2 * fi
        c = -a * c / (fi + 1)
        qnew = (q1 - b * q2) / a
        q = q + c * qnew
        b = b + 2
        d = 1 / (b + a * d)
        delh = (b * d - 1) * delh
        h = h + delh
        s = s + q * delh
        return a, c, q2, qnew, q, b, d, h, delh, s

    carry = lax.fori_loop(1, _N_CF2, step, init, unroll=_UNROLL)
    h, s = carry[7], carry[9]
    k0 = jnp.sqrt(jnp.pi / (2 * x)) * jnp.exp(-x) / s
    k1 = k0 * (x + 0.5 - a1 * h) / x
    return (-2j / jnp.pi) * k0, (-2 / jnp.pi) * k1


def _seed_asym(u):
    """J_0, J_1, H1_0, H1_1 by the Hankel expansions (DLMF 10.17.5-6)."""
    iu = 1 / u
    pre = jnp.sqrt(2 / (jnp.pi * u))
    e1 = jnp.exp(1j * (u - jnp.pi / 4))
    e2 = jnp.exp(-1j * (u - jnp.pi / 4))
    # sum_k i^k a_k / u^k for H1 and sum_k (-i)^k a_k / u^k = conj-coefficients for H2
    h10 = pre * e1 * _horner(_A0, iu)
    h20 = pre * e2 * _horner(tuple(np.conj(_A0)), iu)
    h11 = -1j * pre * e1 * _horner(_A1, iu)
    h21 = 1j * pre * e2 * _horner(tuple(np.conj(_A1)), iu)
    return (h10 + h20) / 2, (h11 + h21) / 2, h10, h11


def _seeds_q1(u):
    """J_0, J_1, H1_0, H1_1 for ``u`` in the closed first quadrant."""
    r = jnp.abs(u)
    use_asym = r >= _R_ASYM
    use_series = ~use_asym & (
        (r <= _R_SERIES) | ((r <= _R_SERIES_REAL) & (jnp.imag(u) <= _SERIES_SLOPE * r))
    )
    use_cf2 = ~use_asym & ~use_series
    one = jnp.ones((), u.dtype)
    # double where: every branch only sees arguments of its own region (ADR-004)
    j0m, j1m = _seed_miller(jnp.where(use_asym, one, u))
    hs0, hs1 = _seed_series(jnp.where(use_series, u, one))
    hc0, hc1 = _seed_cf2(jnp.where(use_cf2, u, 3 * one))
    ja0, ja1, ha0, ha1 = _seed_asym(jnp.where(use_asym, u, 20 * one))
    j0 = jnp.where(use_asym, ja0, j0m)
    j1 = jnp.where(use_asym, ja1, j1m)
    h0 = jnp.where(use_asym, ha0, jnp.where(use_series, hs0, hc0))
    h1 = jnp.where(use_asym, ha1, jnp.where(use_series, hs1, hc1))
    return j0, j1, h0, h1


def _seeds_upper(w):
    """Seeds for ``Im w >= 0`` (including ``-0.0``), ``w != 0``.

    For ``Re w < 0``: ``w = v e^{i pi}`` with ``v = -w``, and ``u = conj(v)`` is in the
    first quadrant. DLMF 10.11.1, 10.11.5 and the reflection ``f(conj u) = conj f(u)``
    give ``J_n(w) = (-1)^n conj J_n(u)`` and ``H1_n(w) = -(-1)^n conj H1_n(u)``.
    """
    x = jnp.real(w)
    u = jax.lax.complex(jnp.abs(x), jnp.abs(jnp.imag(w)))
    j0, j1, h0, h1 = _seeds_q1(u)
    left = x < 0
    j0 = jnp.where(left, jnp.conj(j0), j0)
    j1 = jnp.where(left, -jnp.conj(j1), j1)
    h0 = jnp.where(left, -jnp.conj(h0), h0)
    h1 = jnp.where(left, jnp.conj(h1), h1)
    return j0, j1, h0, h1


#: upward recurrence for J_m where |z| > mmax and mmax^2 |Im z| <= _C_UP |z|^2
#: (region rule validated against mpmath for the spherical case in #22 and re-checked
#: here; ADR-002 amendment)
_C_UP = 3.0


def _mstart(mmax: int) -> int:
    """Static Miller start order (``3 mmax + 30``, as validated in #22)."""
    return 3 * mmax + 30


def _coef(w):
    return lambda m: (2 * m) / w


def _tables_upper(nmax, w):
    """J, H1 for orders 0..nmax (order axis last), ``Im w >= 0``, ``w != 0``, nmax >= 1.

    ``H1`` by upward recurrence (``_recurrence.upward``) from the seeds, everywhere.
    ``J`` by upward recurrence where ``|w| > nmax`` and ``nmax^2 |Im w| <= _C_UP
    |w|^2``, otherwise by the backward ratio recurrence (``_recurrence.miller_ratios``,
    ``_recurrence.from_ratios``) from the static start order ``_mstart(nmax)``,
    normalised with the larger of the seeds ``J_0``, ``J_1``.
    """
    j0, j1, h0, h1 = _seeds_upper(w)
    coef = _coef(w)
    hs = upward(nmax, h0, h1, coef)
    j_up = upward(nmax, j0, j1, coef)
    j_mil = from_ratios(j0, j1, miller_ratios(nmax, _mstart(nmax), coef, w))
    aw = jnp.abs(w)
    use_up = (aw > nmax) & (nmax**2 * jnp.abs(jnp.imag(w)) <= _C_UP * aw**2)
    js = jnp.where(use_up[..., None], j_up, j_mil)
    return js, hs


def _core(nmax, z):
    """J, Y, H1, H2 for orders 0..nmax, shape (*z.shape, nmax + 1), complex z."""
    upper = jnp.imag(z) >= 0  # -0.0 counts as upper, like AMOS
    zero = z == 0
    finite = jnp.isfinite(z)
    one = jnp.ones((), z.dtype)
    w = jnp.where(upper, z, jnp.conj(z))
    w = jnp.where(zero | ~finite, one, w)
    js, h1s = _tables_upper(nmax, w)
    h2s = 2 * js - h1s
    up = upper[..., None]
    j = jnp.where(up, js, jnp.conj(js))
    h1 = jnp.where(up, h1s, jnp.conj(h2s))
    h2 = jnp.where(up, h2s, jnp.conj(h1s))
    y = jnp.where(up, -1j * (h1s - js), jnp.conj(-1j * (h1s - js)))

    # z = 0 (scipy/AMOS values) and non-finite z (NaN)
    m = np.arange(nmax + 1)
    nan = jnp.asarray(complex(np.nan, np.nan), z.dtype)
    z0 = zero[..., None]
    j = jnp.where(z0, jnp.asarray((m == 0).astype(float), z.dtype), j)
    y = jnp.where(z0, jnp.asarray(-np.inf, z.dtype), y)
    h1 = jnp.where(z0, nan, h1)
    h2_zero = np.where(m == 0, complex(np.nan, np.inf), complex(np.nan, np.nan))
    h2 = jnp.where(z0, jnp.asarray(h2_zero, z.dtype), h2)
    bad = ~finite[..., None]
    return tuple(jnp.where(bad, nan, t) for t in (j, y, h1, h2))


#: ``_core`` evaluates several fixed-length unrolled loops (the seeds) unconditionally
#: on every call (double-where, ADR-004), which is expensive for XLA to *compile* as
#: a chain of separately-dispatched eager primitives (measured ~1s per call, not
#: amortized across calls, since the caching lives at the primitive level and there
#: are many of them). Wrapping it in one ``jax.jit`` compiles the whole thing as a
#: single fused program per ``(nmax, z.shape, z.dtype)``, cached like any jit call, so
#: repeated eager calls (the treams-style scalar wrappers, not wrapped in `jit` by
#: their callers) cost one dispatch instead of dozens. Compile time for one table call
#: dropped from several seconds (uncached, per-primitive) to well under a second;
#: see docs/benchmarks/2.6.md.
_core_jit = jax.jit(_core, static_argnums=0)


@partial(jax.custom_jvp, nondiff_argnums=(0,))
def _tables(nmax, z):
    """(J, Y, H1, H2) for orders 0..nmax; custom_jvp from the neighbouring orders."""
    return tuple(t[..., : nmax + 1] for t in _core_jit(nmax + 1, z))


def _derivative(t):
    """f'_m = (f_{m-1} - f_{m+1}) / 2 (DLMF 10.6.1) for m = 0..n-2, f_{-1} = -f_1."""
    prev = jnp.concatenate([-t[..., 1:2], t[..., :-2]], axis=-1)
    return (prev - t[..., 1:]) / 2


@_tables.defjvp
def _tables_jvp(nmax, primals, tangents):
    (z,), (dz,) = primals, tangents
    full = _core_jit(nmax + 1, z)
    out = tuple(t[..., : nmax + 1] for t in full)
    tan = tuple(_derivative(t) * dz[..., None] for t in full)
    return out, tan


# --------------------------------------------------------------------------- API


def _static_mmax(mmax):
    return check_order(mmax, "mmax")


def _static_orders(m):
    """Orders are static host integers (ADR-004): raise TypeError otherwise."""
    if isinstance(m, jax.core.Tracer):
        raise TypeError(
            "the order must be static (a Python int or NumPy integer array), not a "
            "traced value; for traced orders compute a *_table(mmax, z) and gather "
            "from it"
        )
    arr = np.asarray(m)
    if arr.dtype.kind == "f":
        if not np.all(np.isfinite(arr)) or np.any(arr != np.round(arr)):
            raise ValueError(f"only integer orders are supported, got {m!r}")
    elif arr.dtype.kind not in "iub":
        raise ValueError(f"only integer orders are supported, got {m!r}")
    return arr.astype(np.int64)


def _prepare(z):
    z = jnp.asarray(z)
    z = z.astype(jnp.result_type(z.dtype, float))
    is_real = not jnp.issubdtype(z.dtype, jnp.complexfloating)
    return z, z.astype(jnp.result_type(z.dtype, jnp.complex64)), is_real


def _finish(kind, x, out, is_real):
    """Real input: J and Y are real (Y is NaN for x < 0, like scipy)."""
    if not is_real or kind >= 2:
        return out
    out = jnp.real(out)
    if kind == 1:
        out = jnp.where(x < 0, jnp.nan, out)
    return out


def _negate(m):
    """Host mask ``f_{-m} = (-1)^m f_m``, plus ``|m|`` to index the 0..mmax table."""
    am = np.abs(m)
    return (m < 0) & (am % 2 == 1), am


def _gather_table(t, m):
    """Order-axis entries ``m`` (host ints, shape ``t.shape``) from orders 0..n.

    Unlike :func:`_gather_scalar`, ``m`` already carries the output order axis (one
    gather index per output position, e.g. ``-mmax .. mmax``), so its shape matches
    ``t`` and no axis needs adding for ``take_along_axis``. The sign flip uses
    ``jnp.where(neg, -x, x)`` rather than ``sign * x``: complex multiplication by a
    real ``-1.0`` recombines real and imaginary parts (``(-1)*(-inf+0j)`` gives
    ``inf+nanj``, an ``inf * 0`` artifact), while negation flips each part exactly.
    """
    neg, am = _negate(m)
    g = take_static(t, am, axis=-1)
    return jnp.where(compact(neg), -g, g)


def _gather_scalar(t, m):
    """Order ``m`` entries (host ints, matching ``t.shape[:-1]``) from orders 0..n."""
    neg, am = _negate(m)
    g = take_static(t, am[..., None], axis=-1)[..., 0]
    return jnp.where(compact(neg), -g, g)


def _table(kind, mmax, z, deriv=False):
    mmax = _static_mmax(mmax)
    z, zc, is_real = _prepare(z)
    n = mmax + 1 if deriv else mmax
    m = np.arange(-mmax, mmax + 1)
    t = _tables(n, zc)[kind]
    m = np.broadcast_to(m, t.shape[:-1] + m.shape)
    if deriv:
        out = (_gather_table(t, m - 1) - _gather_table(t, m + 1)) / 2
    else:
        out = _gather_table(t, m)
    return _finish(kind, z[..., None], out, is_real)


def _scalar(kind, m, z, deriv=False):
    m = _static_orders(m)
    z, zc, is_real = _prepare(z)
    shape = np.broadcast_shapes(m.shape, z.shape)
    m = np.broadcast_to(m, shape)
    zb = jnp.broadcast_to(zc, shape)
    mmax = int(np.max(np.abs(m))) if m.size else 0
    t = _tables(mmax + 1 if deriv else mmax, zb)[kind]
    if deriv:
        out = (_gather_scalar(t, m - 1) - _gather_scalar(t, m + 1)) / 2
    else:
        out = _gather_scalar(t, m)
    return _finish(kind, jnp.broadcast_to(z, shape), out, is_real)


def jv(m: ArrayLike, z: ArrayLike) -> jnp.ndarray:
    """Bessel function of the first kind ``J_m(z)`` of integer order.

    Port of scipy's ``jv`` (AMOS) for integer orders, which treams re-exports
    (``treams/special/__init__.py:197``). Evaluated from an order table up to
    ``max|m|`` (module docstring) and gathered.

    Args:
        m: Integer order(s), static (Python int or NumPy integer array), also negative
            (``f_{-m} = (-1)^m f_m``). Broadcasts with ``z``.
        z: Real or complex argument. Real input gives a real result.

    Returns:
        Array with the broadcast shape of ``m`` and ``z``.

    Raises:
        ValueError: If ``m`` is traced or not an integer.
    """
    return _scalar(0, m, z)


def jv_d(m: ArrayLike, z: ArrayLike) -> jnp.ndarray:
    """Derivative of the bessel function of the first kind with respect to ``z``.

    Port of treams' ``_bessel.pyx:27-31`` ``jv_d``: ``(J_{m-1} - J_{m+1}) / 2``
    (DLMF 10.6.1), which equals ``-J_1`` for ``m = 0``.

    Args:
        m: Integer order(s), static. Broadcasts with ``z``.
        z: Real or complex argument. Real input gives a real result.

    Returns:
        Array with the broadcast shape of ``m`` and ``z``.

    Raises:
        ValueError: If ``m`` is traced or not an integer.
    """
    return _scalar(0, m, z, deriv=True)


def jv_table(mmax: int, z: ArrayLike) -> jnp.ndarray:
    """``J_m(z)`` for all orders ``m = -mmax .. mmax`` (order table, ADR-002).

    Args:
        mmax: Largest order, a static non-negative int.
        z: Real or complex argument, any shape. Real input gives a real result.

    Returns:
        Array of shape ``(*z.shape, 2 * mmax + 1)``; ``[..., m + mmax]`` is order ``m``.
    """
    return _table(0, mmax, z)


def jv_d_table(mmax: int, z: ArrayLike) -> jnp.ndarray:
    """Derivatives ``J'_m(z)`` for all orders ``m = -mmax .. mmax``.

    Args:
        mmax: Largest order, a static non-negative int.
        z: Real or complex argument, any shape. Real input gives a real result.

    Returns:
        Array of shape ``(*z.shape, 2 * mmax + 1)``; ``[..., m + mmax]`` is order ``m``.
    """
    return _table(0, mmax, z, deriv=True)


def yv(m: ArrayLike, z: ArrayLike) -> jnp.ndarray:
    """Bessel function of the second kind ``Y_m(z)`` of integer order.

    Port of scipy's ``yv`` (AMOS) for integer orders, which treams re-exports
    (``treams/special/__init__.py:200``). Evaluated from an order table up to
    ``max|m|`` (module docstring) and gathered.

    Args:
        m: Integer order(s), static (Python int or NumPy integer array), also negative
            (``f_{-m} = (-1)^m f_m``). Broadcasts with ``z``.
        z: Real or complex argument. Real input gives a real
            result (NaN for ``z < 0``, like scipy).

    Returns:
        Array with the broadcast shape of ``m`` and ``z``.

    Raises:
        ValueError: If ``m`` is traced or not an integer.
    """
    return _scalar(1, m, z)


def yv_d(m: ArrayLike, z: ArrayLike) -> jnp.ndarray:
    """Derivative of the bessel function of the second kind with respect to ``z``.

    Port of treams' ``_bessel.pyx:58-62`` ``yv_d``: ``(Y_{m-1} - Y_{m+1}) / 2``
    (DLMF 10.6.1), which equals ``-Y_1`` for ``m = 0``.

    Args:
        m: Integer order(s), static. Broadcasts with ``z``.
        z: Real or complex argument. Real input gives a real
            result (NaN for ``z < 0``, like scipy).

    Returns:
        Array with the broadcast shape of ``m`` and ``z``.

    Raises:
        ValueError: If ``m`` is traced or not an integer.
    """
    return _scalar(1, m, z, deriv=True)


def yv_table(mmax: int, z: ArrayLike) -> jnp.ndarray:
    """``Y_m(z)`` for all orders ``m = -mmax .. mmax`` (order table, ADR-002).

    Args:
        mmax: Largest order, a static non-negative int.
        z: Real or complex argument, any shape. Real input gives a real
            result (NaN for ``z < 0``, like scipy).

    Returns:
        Array of shape ``(*z.shape, 2 * mmax + 1)``; ``[..., m + mmax]`` is order ``m``.
    """
    return _table(1, mmax, z)


def yv_d_table(mmax: int, z: ArrayLike) -> jnp.ndarray:
    """Derivatives ``Y'_m(z)`` for all orders ``m = -mmax .. mmax``.

    Args:
        mmax: Largest order, a static non-negative int.
        z: Real or complex argument, any shape. Real input gives a real
            result (NaN for ``z < 0``, like scipy).

    Returns:
        Array of shape ``(*z.shape, 2 * mmax + 1)``; ``[..., m + mmax]`` is order ``m``.
    """
    return _table(1, mmax, z, deriv=True)


def hankel1(m: ArrayLike, z: ArrayLike) -> jnp.ndarray:
    """Hankel function of the first kind ``H^(1)_m(z)`` of integer order.

    Port of scipy's ``hankel1`` (AMOS) for integer orders, which treams re-exports
    (``treams/special/__init__.py:195``). Evaluated from an order table up to
    ``max|m|`` (module docstring) and gathered.

    Args:
        m: Integer order(s), static (Python int or NumPy integer array), also negative
            (``f_{-m} = (-1)^m f_m``). Broadcasts with ``z``.
        z: Real or complex argument. The result is always complex.

    Returns:
        Array with the broadcast shape of ``m`` and ``z``.

    Raises:
        ValueError: If ``m`` is traced or not an integer.
    """
    return _scalar(2, m, z)


def hankel1_d(m: ArrayLike, z: ArrayLike) -> jnp.ndarray:
    """Derivative of the Hankel function of the first kind with respect to ``z``.

    Port of treams' ``_bessel.pyx:13-17`` ``hankel1_d``:
    ``(H^(1)_{m-1} - H^(1)_{m+1}) / 2``
    (DLMF 10.6.1), which equals ``-H^(1)_1`` for ``m = 0``.

    Args:
        m: Integer order(s), static. Broadcasts with ``z``.
        z: Real or complex argument. The result is always complex.

    Returns:
        Array with the broadcast shape of ``m`` and ``z``.

    Raises:
        ValueError: If ``m`` is traced or not an integer.
    """
    return _scalar(2, m, z, deriv=True)


def hankel1_table(mmax: int, z: ArrayLike) -> jnp.ndarray:
    """``H^(1)_m(z)`` for all orders ``m = -mmax .. mmax`` (order table, ADR-002).

    Args:
        mmax: Largest order, a static non-negative int.
        z: Real or complex argument, any shape. The result is always complex.

    Returns:
        Array of shape ``(*z.shape, 2 * mmax + 1)``; ``[..., m + mmax]`` is order ``m``.
    """
    return _table(2, mmax, z)


def hankel1_d_table(mmax: int, z: ArrayLike) -> jnp.ndarray:
    """Derivatives ``H^(1)'_m(z)`` for all orders ``m = -mmax .. mmax``.

    Args:
        mmax: Largest order, a static non-negative int.
        z: Real or complex argument, any shape. The result is always complex.

    Returns:
        Array of shape ``(*z.shape, 2 * mmax + 1)``; ``[..., m + mmax]`` is order ``m``.
    """
    return _table(2, mmax, z, deriv=True)


def hankel2(m: ArrayLike, z: ArrayLike) -> jnp.ndarray:
    """Hankel function of the second kind ``H^(2)_m(z)`` of integer order.

    Port of scipy's ``hankel2`` (AMOS) for integer orders, which treams re-exports
    (``treams/special/__init__.py:196``). Evaluated from an order table up to
    ``max|m|`` (module docstring) and gathered.

    Args:
        m: Integer order(s), static (Python int or NumPy integer array), also negative
            (``f_{-m} = (-1)^m f_m``). Broadcasts with ``z``.
        z: Real or complex argument. The result is always complex.

    Returns:
        Array with the broadcast shape of ``m`` and ``z``.

    Raises:
        ValueError: If ``m`` is traced or not an integer.
    """
    return _scalar(3, m, z)


def hankel2_d(m: ArrayLike, z: ArrayLike) -> jnp.ndarray:
    """Derivative of the Hankel function of the second kind with respect to ``z``.

    Port of treams' ``_bessel.pyx:20-24`` ``hankel2_d``:
    ``(H^(2)_{m-1} - H^(2)_{m+1}) / 2``
    (DLMF 10.6.1), which equals ``-H^(2)_1`` for ``m = 0``.

    Args:
        m: Integer order(s), static. Broadcasts with ``z``.
        z: Real or complex argument. The result is always complex.

    Returns:
        Array with the broadcast shape of ``m`` and ``z``.

    Raises:
        ValueError: If ``m`` is traced or not an integer.
    """
    return _scalar(3, m, z, deriv=True)


def hankel2_table(mmax: int, z: ArrayLike) -> jnp.ndarray:
    """``H^(2)_m(z)`` for all orders ``m = -mmax .. mmax`` (order table, ADR-002).

    Args:
        mmax: Largest order, a static non-negative int.
        z: Real or complex argument, any shape. The result is always complex.

    Returns:
        Array of shape ``(*z.shape, 2 * mmax + 1)``; ``[..., m + mmax]`` is order ``m``.
    """
    return _table(3, mmax, z)


def hankel2_d_table(mmax: int, z: ArrayLike) -> jnp.ndarray:
    """Derivatives ``H^(2)'_m(z)`` for all orders ``m = -mmax .. mmax``.

    Args:
        mmax: Largest order, a static non-negative int.
        z: Real or complex argument, any shape. The result is always complex.

    Returns:
        Array of shape ``(*z.shape, 2 * mmax + 1)``; ``[..., m + mmax]`` is order ``m``.
    """
    return _table(3, mmax, z, deriv=True)
