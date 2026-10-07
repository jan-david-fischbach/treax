r"""Upper incomplete gamma function, integer and half-integer order (#21, [2.4]).

Port of ``treams.special.incgamma`` (``treams/special/_integrals.pyx:18-52``).

.. math::

    \Gamma(n, z) = \int_z^\infty t^{n-1} e^{-t} \mathrm dt

for integer and half-integer ``n`` and complex ``z``, with the branch cut on the
negative real axis (the sign of a zero imaginary part selects the side, like treams).

treams starts from ``E1`` (``n = 0``), ``exp`` (``n = 1``) or ``sqrt(pi) erfc(sqrt z)``
(``n = 1/2``) and recurses per element with

.. math::

    \Gamma(n + 1, z) = n \Gamma(n, z) + z^n e^{-z}

upwards for ``n > 1`` and downwards for ``n < 0``. Each direction is only stable in
part of the ``(n, z)`` plane. Upwards is stable for ``n <~ |z|`` and downwards for
``n <~ -|z|`` or ``n >~ |z|``. Recursing downwards from ``n = 0`` for ``|z| > 1``
therefore loses up to ``exp(|z| + |Re z|)`` relative. treams is off by up to 1e42 at
``n = -100``, ``|z| ~ 100``. Recursing upwards into ``n >> |z|`` loses up to
``exp(2|z|)`` when ``Re z < 0`` (D18).

treax evaluates an **order table** (ADR-002) for a static range of orders and chooses
the stable direction per element:

1. A direct value at the crossover ``n_c = ceil(-|z|)`` (clamped to the range):
   a power series (DLMF 8.7.3, and 8.4.15 for integer ``n <= 0``) for ``|z| < 2``
   and in a narrow wedge around the negative real axis (``|z| + Re z < 1``, where the
   series barely cancels). Elsewhere, Legendre's continued fraction (DLMF 8.9.2), with
   120 levels evaluated backwards.
2. Downward recursion from ``n_c`` for the orders below it, and upward recursion for
   the orders above it up to ``|z|``.
3. For orders above ``|z|``: a direct value at the top order, from the series
   ``gamma(n, z) = z^n e^{-z} sum_k z^k / (n (n+1) ... (n+k))``. Its terms
   decrease monotonically for ``n > |z|``, so there is no cancellation. Then downward
   recursion from the top.

The internal table always contains order 0 (or 1/2), so the direct values are only
needed in the regimes above. The series length depends on the static order range.
Against mpmath (50 digits), for orders -40 to 1, ``|z|`` in ``[1e-3, 150]``, all
quadrants and both sides of the cut, the maximum relative error is 4e-13. For orders
-100 to 100 it is 3e-13.
"""

import math
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from treax import _config
from treax.special._erf import erfc

_EULER_GAMMA = 0.57721566490153286061
#: Direct value by power series for |z| below this radius.
_R_SERIES = 2.0
#: ... and in the wedge |z| + Re z < _T_WEDGE around the negative real axis ...
_T_WEDGE = 1.0
#: ... as long as |z| < 2 |n_c| + _BIG (beyond, the continued fraction converges there).
_BIG = 30.0
#: Levels of the continued fraction.
_N_CF = 120
#: Partial unrolling of the fixed-length loops (see _expint.py).
_UNROLL = 16


def _n_series(lo: float) -> int:
    """Series length for the lower direct value; covers |z| < 2 |lo| + _BIG."""
    r = 2 * max(abs(lo), 1.0) + _BIG
    return int(math.ceil(r + 6 * math.sqrt(r) + 25))


def _n_top(hi: float) -> int:
    """Series length for the top direct value (n > |z|): terms ~ exp(-k^2 / (2n))."""
    return int(math.ceil(math.sqrt(80 * max(hi, 1.0)))) + 30


def _clog(z):
    """Principal log with the branch side from the sign of a zero imaginary part."""
    return jax.lax.complex(jnp.log(jnp.abs(z)), jnp.arctan2(jnp.imag(z), jnp.real(z)))


def _check_order_range(nmin, nmax):
    for name, v in (("nmin", nmin), ("nmax", nmax)):
        if isinstance(v, jax.Array | jax.core.Tracer) or not float(v).is_integer():
            raise ValueError(f"{name} must be a static integer, got {v!r}")
    if nmax < nmin:
        raise ValueError(f"nmax = {nmax} < nmin = {nmin}")


def _series_low(a, z, lz, idx, lo, n_terms, half, tables):
    """Gamma(a, z) by power series at the dynamic order a = lo + idx (+1/2) <= 1/2."""
    if half:
        # DLMF 8.7.3: Gamma(a, z) = Gamma(a) - gamma(a, z); two forms of gamma(a, z):
        #   A: z^a sum (-z)^k / (k! (a + k))         (no cancellation for Re z < 0)
        #   B: z^a e^-z sum z^k / (a (a+1)...(a+k))  (no cancellation for Re z >= 0)
        def body(k, c):
            ta, sa, tb, sb = c
            sa = sa + ta / (a + k)
            ta = ta * (-z) / (k + 1)
            sb = sb + tb
            tb = tb * z / (a + k + 1)
            return ta, sa, tb, sb

        one = jnp.ones_like(z)
        init = (one, jnp.zeros_like(z), one / a, jnp.zeros_like(z))
        _, sa, _, sb = jax.lax.fori_loop(0, n_terms, body, init, unroll=_UNROLL)
        gam = jnp.asarray(tables["gamma"])[idx]
        g_a = jnp.exp(a * lz) * sa
        g_b = jnp.exp(a * lz - z) * sb
        return gam - jnp.where(jnp.real(z) < 0, g_a, g_b)
    # integer a = -m <= 0, DLMF 8.4.15:
    # Gamma(-m, z) = (-1)^m/m! (psi(m+1) - log z)
    #                - sum_{k != m} (-1)^k z^(k-m) / (k! (k-m))
    m = -(lo + idx)
    mf = m.astype(jnp.real(z).dtype)

    def body(k, c):
        t, s = c  # t = (-z)^k / k!
        d = k - mf
        s = s + jnp.where(k == m, 0.0, t / jnp.where(k == m, 1.0, d))
        return t * (-z) / (k + 1), s

    _, s = jax.lax.fori_loop(
        0, n_terms, body, (jnp.ones_like(z), jnp.zeros_like(z)), unroll=_UNROLL
    )
    inv_fact = jnp.asarray(tables["minus1_pow_over_fact"])[m]
    psi = jnp.asarray(tables["psi"])[m]
    return inv_fact * (psi - lz) - jnp.exp(-mf * lz) * s


def _cf(a, z, lz):
    """Legendre's continued fraction (DLMF 8.9.2), evaluated backwards."""

    def body(i, t):
        k = _N_CF - i
        return z + (2 * k - 1) - a - k * (k - a) / t

    t = jax.lax.fori_loop(0, _N_CF, body, z + (2 * _N_CF + 1) - a, unroll=_UNROLL)
    return jnp.exp(a * lz - z) / t


def _series_top(a, z, lz, n_terms):
    """Gamma(a, z) for static a > |z| > 0: Gamma(a) - z^a e^-z sum z^k/(a)_{k+1}."""

    def body(k, c):
        t, s = c
        return t * z / (a + k + 1), s + t

    init = (jnp.full_like(z, 1 / a), jnp.zeros_like(z))
    _, s = jax.lax.fori_loop(0, n_terms, body, init, unroll=_UNROLL)
    return math.gamma(a) - jnp.exp(a * lz - z) * s


def _host_tables(lo: int, hi: int, half: bool):
    off = 0.5 if half else 0.0
    orders = np.arange(lo, hi + 1) + off
    m = np.arange(0, max(-lo, 0) + 1)
    gam = np.array([math.gamma(a) if a > 0 or a != int(a) else np.inf for a in orders])
    return {
        "orders": orders,
        "gamma": gam,
        "minus1_pow_over_fact": np.array([(-1.0) ** k / math.factorial(k) for k in m]),
        "psi": np.array(
            [-_EULER_GAMMA + math.fsum(1 / j for j in range(1, k + 1)) for k in m]
        ),
    }


def _table_complex(lo: int, hi: int, half: bool, z):
    """Internal table for orders lo..hi (+1/2); requires lo <= off <= hi. z != 0."""
    tables = _host_tables(lo, hi, half)
    off = 0.5 if half else 0.0
    orders = tables["orders"]
    big_m = len(orders)
    rdt = jnp.real(z).dtype
    absz = jnp.abs(z)
    lz = _clog(z)
    # lower crossover index: order ceil(-|z|) clamped to [lo, off]
    c_l = jnp.clip(jnp.ceil(-absz - off) - lo, 0, round(-lo)).astype(jnp.int32)
    a_l = (c_l + lo + off).astype(rdt)
    near = (absz + jnp.real(z)) < _T_WEDGE
    use_series = (absz < _R_SERIES) | (near & (absz < 2 * jnp.abs(a_l) + _BIG))
    z_s = jnp.where(use_series, z, jnp.ones_like(z))
    z_c = jnp.where(use_series, jnp.full_like(z, 10.0), z)
    g_s = _series_low(a_l, z_s, _clog(z_s), c_l, lo, _n_series(lo + off), half, tables)
    g_c = _cf(a_l, z_c, _clog(z_c))
    g_l = jnp.where(use_series, g_s, g_c)
    # upper crossover: first order above |z|; orders from there come down from the top
    top = orders[-1] >= 1
    c_u = jnp.clip(jnp.floor(absz - off) + 1 - lo, 0, big_m).astype(jnp.int32)
    if top:
        has_top = c_u < big_m
        z_t = jnp.where(has_top, z, jnp.zeros_like(z) + 0.5 * orders[-1])
        g_t = _series_top(float(orders[-1]), z_t, _clog(z_t), _n_top(orders[-1]))
    else:
        c_u = jnp.full_like(c_l, big_m)
        g_t = jnp.zeros_like(z)
    # z^a e^-z for all orders (a static)
    a_all = jnp.asarray(orders, dtype=rdt)
    src = jnp.exp(a_all * lz[..., None] - z[..., None])
    src = jnp.moveaxis(src, -1, 0)  # (M, ...) for scan
    a_div = jnp.asarray(np.where(orders == 0, 1.0, orders), dtype=rdt)
    js = jnp.arange(big_m)

    # downward scan (j = M-1 .. 0): from the lower crossover and from the top
    def down(carry, x):
        y_l, y_t = carry
        j, a, s = x
        new_l = jnp.where(j == c_l, g_l, jnp.where(j < c_l, (y_l - s) / a, g_l))
        new_t = jnp.where(
            j == big_m - 1, g_t, jnp.where(j >= c_u, (y_t - s) / a, jnp.zeros_like(y_t))
        )
        return (new_l, new_t), (new_l, new_t)

    _, (dn_l, dn_t) = jax.lax.scan(down, (g_l, g_t), (js, a_div, src), reverse=True)

    # upward scan (j = 0 .. M-1): from the lower crossover up to below c_u
    s_prev = jnp.concatenate([jnp.zeros_like(src[:1]), src[:-1]])
    a_prev = jnp.asarray(np.concatenate([[0.0], orders[:-1]]), dtype=rdt)

    def up(y, x):
        j, a1, s1 = x  # order a = a1 + 1, source term of order a1
        new = jnp.where(
            j == c_l,
            g_l,
            jnp.where((j > c_l) & (j < c_u), a1 * y + s1, jnp.where(j < c_l, g_l, 0.0)),
        )
        return new, new

    _, upv = jax.lax.scan(up, g_l, (js, a_prev, s_prev))
    jj = js.reshape((big_m,) + (1,) * z.ndim)
    out = jnp.where(jj >= c_u, dn_t, jnp.where(jj <= c_l, dn_l, upv))
    return jnp.moveaxis(out, 0, -1)


def _static_range(nmin, nmax, half):
    """Internal range: always contains order 0 (or 1/2), see the module docstring."""
    off = 0.5 if half else 0.0
    return min(int(nmin), 0), max(int(nmax), 0), off


def _incgamma_table_impl(nmin, nmax, half, z):
    """Orders nmin..nmax (+1/2) for complex z (any, incl. 0).

    The slicing to the requested orders happens here, inside the ``custom_jvp``, so
    the padding orders of the internal table (which always contains order 0 or 1/2)
    never enter the derivative. Their pole at ``z = 0`` would otherwise turn a zero
    cotangent into NaN in reverse mode.
    """
    lo, hi, off = _static_range(nmin, nmax, half)
    orders = np.arange(nmin, nmax + 1) + off
    zero = z == 0
    z_safe = jnp.where(zero, jnp.ones_like(z), z)
    out = _table_complex(lo, hi, half, z_safe)[..., nmin - lo : nmax - lo + 1]
    at_zero = np.array([math.gamma(a) if a > 0 else np.inf for a in orders])
    return jnp.where(zero[..., None], jnp.asarray(at_zero, dtype=out.dtype), out)


_incgamma_table = jax.custom_jvp(_incgamma_table_impl, nondiff_argnums=(0, 1, 2))


@_incgamma_table.defjvp
def _incgamma_table_jvp(nmin, nmax, half, primals, tangents):
    (z,), (dz,) = primals, tangents
    off = 0.5 if half else 0.0
    orders = np.arange(nmin, nmax + 1) + off
    out = _incgamma_table(nmin, nmax, half, z)
    # d/dz Gamma(a, z) = -z^(a-1) e^-z; at z = 0: 0 (a > 1), -1 (a = 1), pole (a < 1)
    zero = z == 0
    z_safe = jnp.where(zero, jnp.ones_like(z), z)
    rdt = jnp.real(z).dtype
    a1 = jnp.asarray(orders - 1, dtype=rdt)
    d = -jnp.exp(a1 * _clog(z_safe)[..., None] - z_safe[..., None])
    d0 = np.where(orders > 1, 0.0, np.where(orders == 1, -1.0, -np.inf))
    d = jnp.where(zero[..., None], jnp.asarray(d0, dtype=d.dtype), d)
    return out, d * dz[..., None]


def _as_complex(z):
    z = jnp.asarray(z)
    return z.astype(jnp.result_type(z.dtype, complex))


def _real_mask(orders, x):
    """Mask of treams' real-dtype NaNs (D3).

    Real ``z < 0`` gives NaN unless ``n`` is a positive integer: treams recurses from
    the real ``exp1``, which is NaN there.
    """
    ok = (orders >= 1) & (orders == np.round(orders))
    return (x[..., None] < 0) & ~jnp.asarray(ok)


def unshifted_incgamma_table(
    nmin: int, nmax: int, z: ArrayLike, half: bool = False
) -> jnp.ndarray:
    r"""Table of the upper incomplete gamma function ``Gamma(n, z)`` over orders.

    Order-table version (ADR-002) of ``treams.special.incgamma``
    (``treams/special/_integrals.pyx:18``), and of treaaams' ``unshifted_incgamma``
    (the function with treams' cut, independent of ``BRANCH_CUT_INCGAMMA``). The
    orders are ``n = nmin, ..., nmax`` or, with ``half=True``,
    ``n = nmin + 1/2, ..., nmax + 1/2``. The lattice sums need
    ``n`` in ``[-lmax - 1, 1]`` and the half-integers in between
    (``treams/lattice/_esum.pyx:96-380``).

    The stable recursion direction is chosen per element (see the module docstring).
    The branch cut is the negative real axis: ``Gamma(n, -x + 0j)`` and
    ``Gamma(n, -x - 0j)`` are the values above and below the cut, like treams.

    At ``z = 0`` the result is ``Gamma(n)`` for ``n > 0``, else ``inf`` (treams).
    Real ``z`` gives a real result. For ``z < 0`` it is NaN unless ``n`` is a positive
    integer, which reproduces treams' real ufunc loop
    (``docs/treams_discrepancies.md``, D3).

    The JVP is ``d/dz Gamma(n, z) = -z^(n-1) e^(-z)``.

    Args:
        nmin: Lowest order (static integer).
        nmax: Highest order (static integer, ``>= nmin``).
        z: Real or complex array. Broadcasts over all leading axes (for example a
            leading ``K`` axis).
        half: Shift all orders by 1/2 (static).

    Returns:
        Array of shape ``(*z.shape, nmax - nmin + 1)``, complex for complex ``z`` and
        real for real ``z``.

    Raises:
        ValueError: If ``nmin`` or ``nmax`` is not a static integer or ``nmax < nmin``.
    """
    _check_order_range(nmin, nmax)
    nmin, nmax = int(nmin), int(nmax)
    half = bool(half)
    off = 0.5 if half else 0.0
    z = jnp.asarray(z)
    real = not jnp.issubdtype(z.dtype, jnp.complexfloating)
    zc = _as_complex(z)
    out = _incgamma_table(nmin, nmax, half, zc)
    if real:
        orders = np.arange(nmin, nmax + 1) + off
        x = jnp.real(zc)
        out = jnp.where(_real_mask(orders, x), jnp.nan, jnp.real(out))
    return out


def incgamma_table(
    nmin: int, nmax: int, z: ArrayLike, half: bool = False
) -> jnp.ndarray:
    r"""Table of ``Gamma(n, z)`` with the configurable branch cut of treaaams.

    Port of treaaams' ``incgamma`` (``special/_integrals.pyx``): the cut lies along
    ``arg z = treax.config.BRANCH_CUT_INCGAMMA``. For ``arg z`` above it the function
    is continued from below across the negative real axis, i.e. evaluated at
    ``z e^{-2 pi i}`` (DLMF 8.2.9),

    .. math::

        \Gamma(n, z e^{-2 \pi i}) = e^{-2 \pi i n} \Gamma(n, z)
        + (1 - e^{-2 \pi i n}) \Gamma(n),

    which is ``2 Gamma(n) - Gamma(n, z)`` for half-integer ``n`` and, in the limit,
    ``Gamma(n, z) + 2 pi i (-1)^N / N!`` for integer ``n = -N <= 0`` (the logarithmic
    cut, ``E_1`` for ``n = 0``); positive integer orders are entire. The default
    ``pi`` is treams' cut on the negative real axis (identical to
    :func:`unshifted_incgamma_table`); treaaams uses ``pi / 2``. Real ``z`` is not
    shifted (as treaaams). treaaams evaluates ``(1 - e^{2 pi i n}) Gamma(n)`` for
    integer ``n <= 0`` in floating point, ``0 * inf``, and returns NaN for every complex
    ``z`` (D43).

    Arguments and result as :func:`unshifted_incgamma_table`.
    """
    out = unshifted_incgamma_table(nmin, nmax, z, half)
    angle = _config.BRANCH_CUT_INCGAMMA
    z = jnp.asarray(z)
    if angle >= math.pi or not jnp.issubdtype(z.dtype, jnp.complexfloating):
        return out
    shifted = (jnp.angle(z) > angle)[..., None]
    if half:
        orders = np.arange(int(nmin), int(nmax) + 1) + 0.5
        gam = np.array([math.gamma(n) for n in orders])
        return jnp.where(shifted, 2 * gam - out, out)
    orders = np.arange(int(nmin), int(nmax) + 1)
    jump = np.array(
        [2j * math.pi * (-1) ** (-n) / math.factorial(-n) if n <= 0 else 0.0
         for n in orders]
    )  # fmt: skip
    return jnp.where(shifted, out + jump, out)


def incgamma(n: ArrayLike, z: ArrayLike) -> jnp.ndarray:
    r"""Upper incomplete gamma function ``Gamma(n, z)``, integer or half-integer ``n``.

    The branch cut follows ``treax.config.BRANCH_CUT_INCGAMMA`` (treaaams'
    ``incgamma``; the default is treams' negative real axis), see
    :func:`incgamma_table`.

    Port of ``treams.special.incgamma`` (``treams/special/_integrals.pyx:18``). ``n`` is
    static (a Python number or a host NumPy array, as it fixes the order range). The
    function gathers from :func:`incgamma_table` over the orders present in ``n``.

    Args:
        n: Static integer or half-integer order(s). Broadcasts with ``z``.
        z: Real or complex array.

    Returns:
        ``Gamma(n, z)`` with the broadcast shape of ``n`` and ``z``. The dtype is
        complex for complex ``z`` and real for real ``z`` (see :func:`incgamma_table`).

    Raises:
        ValueError: If ``n`` is traced, or not an integer or half-integer (treams raises
            the same ``ValueError``, D6).
    """
    if isinstance(n, jax.Array | jax.core.Tracer):
        raise ValueError("incgamma: the order n must be static (Python or NumPy)")
    n = np.asarray(n, dtype=float)
    twice = 2 * n
    if not np.all(twice == np.round(twice)):
        raise ValueError(f"{n} is neither integer nor half-integer")
    z = jnp.asarray(z)
    shape = np.broadcast_shapes(n.shape, z.shape)
    is_half = twice % 2 == 1
    out = None
    for half in (False, True):
        sel = is_half if half else ~is_half
        if not sel.any():
            continue
        base = np.floor(n[sel]).astype(int) if half else np.round(n[sel]).astype(int)
        nmin, nmax = int(base.min()), int(base.max())
        tab = incgamma_table(nmin, nmax, z, half=half)
        idx = np.where(sel, (np.floor(n) if half else np.round(n)) - nmin, 0)
        idx = np.clip(idx, 0, nmax - nmin).astype(np.int32)
        tab = jnp.broadcast_to(tab, (*shape, nmax - nmin + 1))
        val = jnp.take_along_axis(tab, jnp.broadcast_to(idx, shape)[..., None], -1)[
            ..., 0
        ]
        out = val if out is None else jnp.where(jnp.broadcast_to(sel, shape), val, out)
    return out


def unshifted_incgamma(n: ArrayLike, z: ArrayLike) -> jnp.ndarray:
    r"""``Gamma(n, z)`` with treams' cut on the negative real axis, always.

    Port of treaaams' ``unshifted_incgamma`` (``special/_ufuncs.pyx``); for the
    default configuration identical to :func:`incgamma`.

    Port of ``treams.special.incgamma`` (``treams/special/_integrals.pyx:18``). ``n`` is
    static (a Python number or a host NumPy array, as it fixes the order range). The
    function gathers from :func:`incgamma_table` over the orders present in ``n``.

    Args:
        n: Static integer or half-integer order(s). Broadcasts with ``z``.
        z: Real or complex array.

    Returns:
        ``Gamma(n, z)`` with the broadcast shape of ``n`` and ``z``. The dtype is
        complex for complex ``z`` and real for real ``z`` (see :func:`incgamma_table`).

    Raises:
        ValueError: If ``n`` is traced, or not an integer or half-integer (treams raises
            the same ``ValueError``, D6).
    """
    if isinstance(n, jax.Array | jax.core.Tracer):
        raise ValueError(
            "unshifted_incgamma: the order n must be static (Python or NumPy)"
        )
    n = np.asarray(n, dtype=float)
    twice = 2 * n
    if not np.all(twice == np.round(twice)):
        raise ValueError(f"{n} is neither integer nor half-integer")
    z = jnp.asarray(z)
    shape = np.broadcast_shapes(n.shape, z.shape)
    is_half = twice % 2 == 1
    out = None
    for half in (False, True):
        sel = is_half if half else ~is_half
        if not sel.any():
            continue
        base = np.floor(n[sel]).astype(int) if half else np.round(n[sel]).astype(int)
        nmin, nmax = int(base.min()), int(base.max())
        tab = unshifted_incgamma_table(nmin, nmax, z, half=half)
        idx = np.where(sel, (np.floor(n) if half else np.round(n)) - nmin, 0)
        idx = np.clip(idx, 0, nmax - nmin).astype(np.int32)
        tab = jnp.broadcast_to(tab, (*shape, nmax - nmin + 1))
        val = jnp.take_along_axis(tab, jnp.broadcast_to(idx, shape)[..., None], -1)[
            ..., 0
        ]
        out = val if out is None else jnp.where(jnp.broadcast_to(sel, shape), val, out)
    return out


# --------------------------------------------------------------------- Kambe integral
#
# I_n(z, eta) = int_eta^inf t^n exp(-z^2 t^2 / 2 + 1 / (2 t^2)) dt
# (treams/special/_integrals.pyx:55-254), see intkambe_table for the method.

#: Terms of the incomplete-gamma series (odd seeds, and negative orders for large
#: |eta|). The series converges like the exponential series of lambda = 1 / (2 eta^2):
#: 48 terms give 1e-15 for |lambda| <= 8 (|eta| >= 0.25).
_KAMBE_TERMS = 48
#: Negative orders below -3 come from the series where |eta| >= this (downward
#: recursion is unstable there) and from downward recursion below it.
_KAMBE_ETA_SERIES = 0.5
#: Terms of the series for the negative orders (|lambda| <= 1 / (2 * 0.5^2) = 2).
_KAMBE_TERMS_NEG = 30


def _kambe_branch(x, ze):
    """Integer ``m`` with ``log x = 2 log(z eta) - log 2 + 2 pi i m`` (principal logs).

    The path ``t = eta .. inf`` maps to ``s = z^2 t^2 / 2`` running from ``x`` to
    ``+inf``; the incomplete gamma functions of the series are continued along it,
    which differs from the principal branch at ``x`` when ``Re(z eta) < 0`` (``m != 0``,
    D24). For real ``z eta < 0`` the path passes through ``t = 0``; there treams'
    principal branch is kept (``m = 0``).
    """
    d = jnp.imag(_clog(x) - 2 * _clog(ze)) / (2 * np.pi)
    return jnp.where(jnp.imag(ze) == 0, 0.0, jnp.round(d))


def _gamma_continued(g, orders, m):
    """Continue principal ``Gamma(a, x)`` values ``g`` (orders on the last axis)."""
    orders = np.asarray(orders, dtype=float)
    m = m[..., None]
    if np.all(orders == np.round(orders)):
        # Gamma(-k, x) = (-1)^k / k! (E1(x) - ...), E1 = -log x + ...: log shifts by
        # 2 pi i m. Positive integer orders are entire.
        k = -orders
        coef = np.where(
            k >= 0,
            (-1.0) ** np.abs(k) / np.array([math.gamma(abs(v) + 1) for v in k]),
            0.0,
        )
        return g + jnp.asarray(coef) * (2j * np.pi) * m
    # half-integer: x^a changes sign for odd m
    gam = np.array([math.gamma(a) for a in orders])
    s = 1.0 - 2.0 * jnp.mod(m, 2)
    return jnp.asarray(gam) * (1 - s) + s * g


def _kambe_seeds(z, eta, x, m, nterms):
    """I_-3, I_-2, I_-1, I_0 for z != 0, eta != 0, Re z >= 0 (complex)."""
    i_m2, i_0 = _kambe_seeds_even(z, eta)
    i_m3, i_m1 = _kambe_seeds_odd(z, eta, x, m, nterms)
    return i_m3, i_m2, i_m1, i_0


def _kambe_seeds_even(z, eta, z0=False):
    """I_-2, I_0: erfc closed form (_integrals.pyx:98-150); with ``z0`` also I_-2(0).

    All erfc values come from one call on stacked arguments: every call inlines the
    whole Faddeeva evaluation, so separate calls multiplied the compiled code.
    """
    sq = np.sqrt(0.5)
    args = [(z * eta - 1j / eta) * sq, (z * eta + 1j / eta) * sq]
    if z0:
        args.append(jnp.broadcast_to(-1j / eta * sq, jnp.shape(z)))
    e = erfc(jnp.stack(args, -1))
    fp = e[..., 0] * jnp.exp(-1j * z)
    fm = e[..., 1] * jnp.exp(1j * z)
    sqpi = math.sqrt(math.pi)
    i_m2 = -0.5j * (fp - fm) * sqpi * sq
    i_0 = (fp + fm) * sqpi * 0.5 * sq / z
    if not z0:
        return i_m2, i_0
    # z = 0: erfc(i/(sqrt(2) eta)) = 2 - erfc(-i/(sqrt(2) eta))
    i_m2_z0 = -0.5j * (2 * e[..., 2] - 2) * sqpi * sq
    return i_m2, i_0, i_m2_z0


def _kambe_seeds_odd(z, eta, x, m, nterms):
    """I_-3, I_-1: sum_mu (z^2/4)^mu / mu! Gamma(-mu (- 1), x) (_integrals.pyx:55)."""
    orders = np.arange(-nterms, 1)
    g = _gamma_continued(_incgamma_table(-nterms, 0, False, x), orders, m)
    # x^(-a) Gamma(a, x): with (z^2 / 4)^mu the powers of z cancel
    # (q / x = 1 / (2 eta^2)), so tiny z neither under- nor overflows (#109)
    gs = _scaled_gamma(g, orders, False, x, m)
    mu = np.arange(nterms)
    q = z * z / 4
    lq = _clog(q)[..., None]
    lx = _clog(x)[..., None]
    lfac = jnp.asarray([math.lgamma(v + 1) for v in mu])
    # g[..., j] is order j - nterms: order -mu at index nterms - mu
    c1 = jnp.exp(mu * lq - lfac - mu * lx)  # order a = -mu
    c3 = jnp.exp(mu * lq - lfac - (mu + 1) * lx)  # order a = -mu - 1
    i_m1 = 0.5 * jnp.sum(c1 * gs[..., nterms - mu], axis=-1)
    i_m3 = q * jnp.sum(c3 * gs[..., nterms - 1 - mu], axis=-1)
    return i_m3, i_m1


def _scaled_gamma(g, orders, half, x, m):
    """``x^(-a) Gamma_m(a, x)`` (principal ``x^(-a)``) of continued values ``g``.

    For ``|x| < 1`` the products overflow/underflow at very negative orders, so the
    scaled values come from the downward recursion
    ``G(a) = (x G(a + 1) - s e^(-x)) / a`` (``s = (-1)^m`` for half-integer orders, 1
    otherwise, the continued ``x^a``), which is stable there, seeded at the top order.
    """
    lx = _clog(x)[..., None]
    small = jnp.abs(x) < 1
    g_safe = jnp.where(small[..., None], 1.0, g)  # double where: no inf in the branch
    direct = jnp.exp(-jnp.asarray(orders) * lx) * g_safe
    seed = jnp.exp(-orders[-1] * lx[..., 0]) * g[..., -1]
    sign = (1.0 - 2.0 * jnp.mod(m, 2)) if half else jnp.ones_like(m)
    ex = jnp.exp(-x)
    vals = [seed]
    for a in orders[-2::-1]:
        vals.append((x * vals[-1] - sign * ex) / a)
    rec = jnp.stack(vals[::-1], axis=-1)
    return jnp.where(small[..., None], rec, direct)


def _kambe_series_neg(nmin, z, eta, x, m, nterms, parity=None):
    """I_n for n = nmin .. -4 by the incomplete-gamma series (orders on last axis).

    ``I_n = 1/2 sum_mu 2^a z^(-2a) / (mu! 2^mu) Gamma(a, x)``, ``a = (n + 1) / 2 - mu``
    (expand ``exp(1 / (2 t^2))``, integrate term by term).
    """
    ns = np.arange(nmin, -3)
    mu = np.arange(nterms)
    out = []
    lz = _clog(z)[..., None, None]
    for half in (False, True):
        sel = (ns % 2 == 0) if half else (ns % 2 != 0)
        if parity is not None:
            sel &= ns % 2 == parity
        if not sel.any():
            out.append(None)
            continue
        nn = ns[sel]
        # a = (n + 1)/2 - mu: integer part lo .. hi (+1/2 for even n)
        a = (nn[:, None] + 1) / 2 - mu[None, :]
        base = np.floor(a).astype(int)
        lo, hi = int(base.min()), int(base.max())
        orders = np.arange(lo, hi + 1) + (0.5 if half else 0.0)
        g = _incgamma_table(lo, hi, half, x)
        g = _gamma_continued(g, orders, m)
        gs = _scaled_gamma(g, orders, half, x, m)  # x^(-a) Gamma(a, x), finite
        gg = gs[..., base - lo]  # (..., n, mu)
        lcoef = (
            a * math.log(2)
            - mu * math.log(2)
            - np.array([math.lgamma(v + 1) for v in mu])
        )
        # 2^a z^(-2a) x^a with the integer power z^(2 mu - n - 1): the powers of z
        # cancel (x ~ z^2), so tiny z neither under- nor overflows (#109)
        p = (2 * mu[None, :] - nn[:, None] - 1).astype(float)
        lx = _clog(x)[..., None, None]
        term = jnp.exp(jnp.asarray(lcoef) + p * lz + a * lx) * gg
        out.append((nn, 0.5 * jnp.sum(term, axis=-1)))
    vals = [None] * ns.size
    for item in out:
        if item is None:
            continue
        nn, v = item
        for i, n in enumerate(nn):
            vals[n - nmin] = v[..., i]
    zero = jnp.zeros(jnp.shape(z), jnp.result_type(z))
    return jnp.stack([zero if v is None else v for v in vals], axis=-1)


def _kambe_core(nmin, nmax, z, eta, nterms, step=1):
    """I_n for n = nmin .. nmax (last axis), complex z and eta broadcast together.

    ``step = 2`` returns only the orders ``nmin, nmin + 2, .. nmax``. The recursions
    never mix even and odd orders, so then only the seeds of that parity are computed:
    the closed form (``I_-2``, ``I_0``) or the incomplete-gamma series (``I_-3``,
    ``I_-1``). The lattice sums use one parity only.
    """
    z, eta = jnp.broadcast_arrays(z, eta)
    z = jnp.where(jnp.real(z) < 0, -z, z)  # I_n depends on z^2 (_integrals.pyx:99)
    zero_z = z == 0
    zero_eta = eta == 0
    one = jnp.ones((), z.dtype)
    zs = jnp.where(zero_z, one, z)
    es = jnp.where(zero_eta, one, eta)
    z2 = zs * zs
    w = (1 / (es * es) - z2 * es * es) / 2
    ew = jnp.exp(w)
    x = z2 * es * es / 2
    m = _kambe_branch(x, zs * es)
    lo, hi = min(nmin, -3), max(nmax, 0)
    parity = nmin % 2 if step == 2 else None
    unused = jnp.zeros(z.shape, z.dtype)  # the other parity: carried, never returned
    if parity in (None, 0):
        i_m2, i_0, i_m2_z0 = _kambe_seeds_even(zs, es, z0=True)
    else:
        i_m2 = i_0 = unused
    if parity in (None, 1):
        i_m3, i_m1 = _kambe_seeds_odd(zs, es, x, m, nterms)
    else:
        i_m3 = i_m1 = unused

    # z = 0 (_integrals.pyx:190-201): I_-3 = exp(1/(2 eta^2)) - 1, I_n = inf for
    # n >= -1, and I_-2 from the closed form (finite at z = 0)
    e0 = jnp.exp(0.5 / (es * es))
    inf = jnp.asarray(complex(np.inf, 0.0), z.dtype)
    if parity in (None, 0):
        i_m2 = jnp.where(zero_z, i_m2_z0, i_m2)
        i_0 = jnp.where(zero_z, inf, i_0)
    if parity in (None, 1):
        i_m3 = jnp.where(zero_z, e0 - 1, i_m3)
        i_m1 = jnp.where(zero_z, inf, i_m1)
    z2 = jnp.where(zero_z, jnp.zeros_like(z2), z2)
    ew = jnp.where(zero_z, e0, ew)
    cols = {-3: i_m3, -2: i_m2, -1: i_m1, 0: i_0}

    # upward, n = 1 .. hi: I_n z^2 = (n - 1) I_{n-2} - I_{n-4} + eta^(n-1) e^w
    if hi >= 1:

        def up(carry, n):
            a4, a3, a2, a1, p = carry  # I_{n-4} .. I_{n-1}, eta^(n-1) e^w
            new = ((n - 1) * a2 - a4 + p) / z2
            return (a3, a2, a1, new, p * es), new

        init = (i_m3, i_m2, i_m1, i_0, ew)
        _, ups = jax.lax.scan(up, init, jnp.arange(1, hi + 1, dtype=jnp.real(z).dtype))
        ups = jnp.where(zero_z, inf, ups)
        for k in range(hi):
            cols[k + 1] = ups[k]

    # downward, n = -4 .. lo: I_n = (n + 3) I_{n+2} - z^2 I_{n+4} + eta^(n+3) e^w
    if lo <= -4:

        def down(carry, n):
            b1, b2, b3, b4, p = carry  # I_{n+1} .. I_{n+4}, eta^(n+3) e^w
            zt = jnp.where(zero_z, jnp.zeros_like(b4), z2 * b4)  # 0 * inf at z = 0
            new = (n + 3) * b2 - zt + p
            return (new, b1, b2, b3, p / es), new

        init = (i_m3, i_m2, i_m1, i_0, ew / es)
        _, downs = jax.lax.scan(
            down, init, jnp.arange(-4, lo - 1, -1, dtype=jnp.real(z).dtype)
        )
        ser = _kambe_series_neg(lo, zs, es, x, m, _KAMBE_TERMS_NEG, parity)
        use_ser = (jnp.abs(eta) >= _KAMBE_ETA_SERIES) & ~zero_z
        for k in range(-4 - lo + 1):
            n = -4 - k
            cols[n] = jnp.where(use_ser, ser[..., n - lo], downs[k])

    out = jnp.stack([cols[n] for n in range(nmin, nmax + 1, step)], axis=-1)
    return jnp.where(zero_eta[..., None], inf, out)


#: one fused program per (orders, shapes): eager treams-style calls would otherwise
#: dispatch the seeds, series and recursions primitive by primitive
_kambe_core_jit = jax.jit(_kambe_core, static_argnums=(0, 1, 4, 5))


@partial(jax.custom_jvp, nondiff_argnums=(0, 1, 4, 5))
def _kambe_table(nmin, nmax, z, eta, nterms, step=1):
    return _kambe_core_jit(nmin, nmax, z, eta, nterms, step)


@_kambe_table.defjvp
def _kambe_table_jvp(nmin, nmax, nterms, step, primals, tangents):
    z, eta = primals
    dz, deta = tangents
    full = _kambe_table(nmin, nmax + 2, z, eta, nterms, step)
    shift = 2 // step  # I_{n+2} is 2 // step columns further
    out = full[..., :-shift]
    zb, eb = jnp.broadcast_arrays(z, eta)
    # dI_n/dz = -z I_{n+2} (also for Re z < 0: I_n is even in z); at z = 0 it is 0
    # (I_n is even), not 0 * inf where I_{n+2} = inf (n = -3, -2)
    zero = (zb == 0)[..., None]
    dz_part = jnp.where(zero, 0.0, -zb[..., None] * full[..., shift:])
    # dI_n/deta = -eta^n exp(-z^2 eta^2 / 2 + 1 / (2 eta^2))
    ns = np.arange(nmin, nmax + 1, step)
    w = (1 / (eb * eb) - zb * zb * eb * eb) / 2
    deta_part = -jnp.exp(ns * _clog(eb)[..., None] + w[..., None])
    dzb = jnp.broadcast_to(dz, zb.shape)[..., None]
    detab = jnp.broadcast_to(deta, eb.shape)[..., None]
    return out, dz_part * dzb + deta_part * detab


def _check_nterms(nterms):
    if isinstance(nterms, bool) or not isinstance(nterms, int | np.integer):
        raise ValueError(f"nterms must be a static int, got {nterms!r}")
    if nterms < 1:
        raise ValueError(f"nterms must be positive, got {nterms}")
    return int(nterms)


def intkambe_table(
    nmin: int,
    nmax: int,
    z: ArrayLike,
    eta: ArrayLike,
    nterms: int = _KAMBE_TERMS,
    *,
    step: int = 1,
) -> jnp.ndarray:
    r"""Kambe integrals ``I_n(z, eta)`` for all orders ``n = nmin .. nmax``.

    Order-table version (ADR-002) of ``treams.special.intkambe``
    (``treams/special/_integrals.pyx:55-254``):

    .. math::

        I_n(z, \eta) = \int_\eta^\infty t^n
        \mathrm e^{-\frac{z^2 t^2}{2} + \frac{1}{2 t^2}} \mathrm d t

    Method (``Re z < 0`` is flipped, ``I_n`` depends on ``z^2`` only):

    * ``I_-2``, ``I_0``: closed form with ``erfc`` (``_integrals.pyx:98-150``);
    * ``I_-3``, ``I_-1``: series in incomplete gamma functions
      ``sum_mu (z^2/4)^mu / mu! Gamma(-mu (-1), z^2 eta^2 / 2)``
      (``_integrals.pyx:55-95``) with ``nterms`` terms instead of treams' fixed 21
      (D4). It converges like the exponential series of ``1 / (2 eta^2)``: the default
      48 terms reach 1e-15 for ``|eta| >= 0.25`` (treams' 21 terms lose 1e-7 at
      ``eta = 0.3``);
    * ``n >= 1``: upward recursion
      ``z^2 I_n = (n - 1) I_{n-2} - I_{n-4} + eta^(n-1) e^w``,
      ``w = (1/eta^2 - z^2 eta^2) / 2``, which is stable (``I_n`` is the dominant
      solution for increasing ``n``);
    * ``n <= -4``: downward recursion for ``|eta| < 0.5``, as treams. For larger
      ``|eta|`` the downward recursion is unstable (``I_n`` decays like ``eta^n`` while
      the homogeneous solutions grow factorially; treams loses all digits by
      ``n = -30`` at ``eta = 3``, D23), so the orders come directly from the general
      series ``I_n = 1/2 sum_mu 2^a z^(-2a) / (mu! 2^mu) Gamma(a, z^2 eta^2 / 2)``,
      ``a = (n + 1)/2 - mu`` (30 terms, as ``|1 / (2 eta^2)| <= 2`` there).

    The incomplete gamma functions are continued along the integration path
    (``s = z^2 t^2 / 2`` from ``z^2 eta^2 / 2`` to ``+inf``). This differs from
    treams' principal branch when ``Re(z eta) < 0``, where treams' odd orders do not
    match the integral (D24).

    Special values follow treams (``_integrals.pyx:188-201``): ``eta = 0`` gives
    ``inf``; at ``z = 0``, ``I_n = inf`` for ``n >= -1``,
    ``I_-3 = exp(1/(2 eta^2)) - 1``, and the negative orders follow from the recursion
    without the ``z^2`` term (treams returns NaN for odd ``n <= -5`` there, D25).

    The JVP uses ``dI_n/dz = -z I_{n+2}`` and
    ``dI_n/deta = -eta^n exp(-z^2 eta^2 / 2 + 1 / (2 eta^2))``.

    Args:
        nmin: Lowest order (static integer).
        nmax: Highest order (static integer, ``>= nmin``).
        z: Real or complex argument. Broadcasts with ``eta`` over all leading axes.
        eta: Real or complex lower integration limit.
        nterms: Terms of the series for ``I_-3``, ``I_-1`` (static).
        step: 2 returns only ``nmin, nmin + 2, .., nmax`` (``nmax - nmin`` even) and
            evaluates only the seeds of that parity (about half the work for even
            orders, which skip the incomplete-gamma series).

    Returns:
        Array of shape ``(*broadcast(z, eta).shape, (nmax - nmin) // step + 1)``;
        complex, or real if both ``z`` and ``eta`` are real (like treams' real loop).

    Raises:
        ValueError: If an order or ``nterms`` is not a static integer or
            ``nmax < nmin``.
    """
    _check_order_range(nmin, nmax)
    nmin, nmax = int(nmin), int(nmax)
    nterms = _check_nterms(nterms)
    if step not in (1, 2) or (step == 2 and (nmax - nmin) % 2):
        raise ValueError(f"step must be 1, or 2 with nmax - nmin even, got {step}")
    z = jnp.asarray(z)
    eta = jnp.asarray(eta)
    real = not (
        jnp.issubdtype(z.dtype, jnp.complexfloating)
        or jnp.issubdtype(eta.dtype, jnp.complexfloating)
    )
    ct = jnp.result_type(z.dtype, eta.dtype, complex)
    out = _kambe_table(nmin, nmax, z.astype(ct), eta.astype(ct), nterms, step)
    return jnp.real(out) if real else out


def intkambe(
    n: ArrayLike, z: ArrayLike, eta: ArrayLike, nterms: int = _KAMBE_TERMS
) -> jnp.ndarray:
    r"""Kambe integral ``I_n(z, eta)`` (treams-compatible, elementwise).

    Port of ``treams.special.intkambe`` (``treams/special/_integrals.pyx:203-254``).
    Gathers from :func:`intkambe_table` over the static orders in ``n``.

    Args:
        n: Static integer order(s). Broadcasts with ``z`` and ``eta``.
        z: Real or complex argument.
        eta: Real or complex lower integration limit.
        nterms: Terms of the series for ``I_-3``, ``I_-1`` (static).

    Returns:
        ``I_n(z, eta)`` with the broadcast shape of ``n``, ``z`` and ``eta``.

    Raises:
        ValueError: If ``n`` is traced or not an integer.
    """
    if isinstance(n, jax.Array | jax.core.Tracer):
        raise ValueError("intkambe: the order n must be static (Python or NumPy)")
    n = np.asarray(n)
    if n.dtype.kind == "f" and np.all(n == np.round(n)):
        n = n.astype(np.int64)
    if n.dtype.kind not in "iu":
        raise ValueError(f"intkambe: n must be an integer, got {n!r}")
    z = jnp.asarray(z)
    eta = jnp.asarray(eta)
    shape = np.broadcast_shapes(n.shape, z.shape, eta.shape)
    nmin, nmax = int(n.min()), int(n.max())
    tab = intkambe_table(nmin, nmax, z, eta, nterms)
    tab = jnp.broadcast_to(tab, (*shape, nmax - nmin + 1))
    idx = jnp.asarray(np.broadcast_to(n - nmin, shape)[..., None])
    return jnp.take_along_axis(tab, idx, axis=-1)[..., 0]
