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

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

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


def incgamma_table(
    nmin: int, nmax: int, z: ArrayLike, half: bool = False
) -> jnp.ndarray:
    r"""Table of the upper incomplete gamma function ``Gamma(n, z)`` over orders.

    Order-table version (ADR-002) of ``treams.special.incgamma``
    (``treams/special/_integrals.pyx:18``). The orders are ``n = nmin, ..., nmax`` or,
    with ``half=True``, ``n = nmin + 1/2, ..., nmax + 1/2``. The lattice sums need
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


def incgamma(n: ArrayLike, z: ArrayLike) -> jnp.ndarray:
    r"""Upper incomplete gamma function ``Gamma(n, z)``, integer or half-integer ``n``.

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
