"""Reciprocal-space parts of the Ewald lattice sums (issue #40 [4.4], part 1).

Port of ``recsum{sw3d,sw2d,cw2d,sw1d,cw1d}`` with the summands ``_recsw3d``,
``_recsw2d``, ``_reccw2d``, ``_recsw1d``, ``_reccw1d`` and the reduced incomplete
gamma function ``_redincgamma`` (``treams/lattice/_esum.pyx:59-380, 926-1000``),
including treams' regularisation at Wood anomalies (``|beta| = 1``, where the
argument of ``_redincgamma`` vanishes). The shifted variants follow separately.

Conventions as in :mod:`treax.lattice._real`: all modes at once, ``k``/``eta``
broadcast with the leading axes of ``kpar``/``r``, a static shell count from a host
pre-pass (ADR-005) or ``nshells``. The reciprocal lattice points are
``q = kpar + n @ b`` (``b`` from :func:`reciprocal`) with the phase ``exp(-i q . r)``,
``beta = |q| / k``. Unlike the real-space sums the pre-pass may use more shells than
treams' cap (199, 19, 9), up to 199, 39, 24 in 1d, 2d, 3d: treams' 9 shells are not
enough for the 3d sum at ``k a`` of about 25 and more (D12).
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from treax import _config
from treax.special import angled_cpow, incgamma_table, intkambe_table, sph_harm_table

from . import _real as R
from ._ewald import zero2d, zero3d
from ._geometry import reciprocal, volume

__all__ = [
    "recsumcw1d_shift_table",
    "recsumcw1d_table",
    "recsumcw2d_table",
    "recsumsw1d_shift_table",
    "recsumsw1d_table",
    "recsumsw2d_shift_table",
    "recsumsw2d_table",
    "recsumsw3d_table",
]

#: largest shell index of the reciprocal pre-pass (D12: beyond treams' cap)
MAX_SHELLS_PREPASS = {1: 199, 2: 39, 3: 24}
_EULER = 0.5772156649015329


# ------------------------------------------------------ reduced incomplete gamma


def _redinc_at_zero(s):
    """Treams' regularised ``Gamma(s, z) / (-z)^s`` at ``z = 0`` (host).

    The value of the singularity is ``treax.config.SINGULARITY_REDINCGAMMA``
    (treaaams; treams' constant 1e-7).
    """
    singularity = _config.SINGULARITY_REDINCGAMMA
    twice = int(round(2 * s))
    if twice == 0:
        return -_EULER - math.log(singularity) + 0.5j * math.pi
    res = 0j
    if twice > 0 and (twice + 2) % 4 != 0:
        res = math.gamma(s) * (1 + np.exp(-1j * math.pi * s)) / (2 * singularity)
    return res - (-1j) ** twice / s


def _branch(val):
    """Complex ``val`` with a zero imaginary part replaced by -0.0 (as treams)."""
    val = val.astype(jnp.result_type(val.dtype, complex))
    im = jnp.where(jnp.imag(val) == 0, -0.0, jnp.imag(val))
    return jax.lax.complex(jnp.real(val), im)


def _redincgamma(orders, val):
    """``Gamma(s, val) / (-val)^s`` for the static orders ``s`` (last axis).

    ``orders`` are consecutive integers or half-integers ``<= 1``; ``val (...)``.
    Returns ``(..., len(orders))``. Port of ``_redincgamma`` (_esum.pyx:59-100),
    including its constant values for ``|val|^2`` below
    ``treax.config.SINGULARITY_THRESH_REDINCGAMMA``. As treaaams, the power
    ``(-val)^s`` has its cut along ``treax.config.BRANCH_CUT_CPOW`` (default: the
    principal branch, as treams).
    """
    orders = np.asarray(orders, float)
    small = jnp.abs(val) ** 2 < _config.SINGULARITY_THRESH_REDINCGAMMA
    z = _branch(jnp.where(small, 1.0, val))
    half = orders[0] != round(orders[0])
    lo, hi = orders.min(), orders.max()
    if hi == 1 and len(orders) == 1:
        g = (jnp.exp(-z) / (-z))[..., None]  # Gamma(1, z) / (-z)
    else:
        off = 0.5 if half else 0.0
        tab = incgamma_table(int(lo - off), int(hi - off), z, half=bool(half))
        g = tab / angled_cpow(-z[..., None], orders, _config.BRANCH_CUT_CPOW)
    const = np.array([_redinc_at_zero(s) for s in orders])
    return jnp.where(small[..., None], const, g)


# ------------------------------------------------------------------- pre-pass


def _rec_nshells(dim, lmax, k, kpar, a, eta, tol=R.TOL):
    """Host pre-pass: smallest reciprocal shell with a negligible tail (ADR-005).

    The summands decay like ``beta^l exp(-v) / (v eta^2)`` with
    ``v = (beta^2 - 1) / (2 eta^2)``; the n-sums of the 1d/2d sums add at most
    ``lmax`` powers of ``2 eta^2 / beta^2``. The distance of shell ``N`` from the
    origin is at least ``N`` reciprocal plane spacings (``2 pi / max |a_i|``) minus
    ``|kpar|``. Returns treams' cap if the inputs are traced.
    """
    cap = R.MAX_SHELLS[dim]
    vals = R._concrete(k, kpar, a, eta)
    if vals is None:
        return cap
    cap = MAX_SHELLS_PREPASS[dim]
    k, kpar, a, eta = vals
    k, eta = np.broadcast_arrays(k, eta)
    k, eta = np.ravel(k), np.ravel(eta)
    ea = np.abs(eta)
    if not (np.all(np.isfinite(k * eta)) and np.all(ea > 0) and np.all(k != 0)):
        return cap
    amax = abs(float(a)) if dim == 1 else np.linalg.norm(np.asarray(a), axis=1).max()
    gsp = 2 * np.pi / amax
    kp = np.linalg.norm(np.reshape(kpar, (-1, 1 if dim == 1 else dim)), axis=1).max()
    ns = np.arange(1, cap + 1)[:, None]
    q = np.maximum(ns * gsp - kp, 0)
    beta = q / np.abs(k)
    v = np.real(((q / k) ** 2 - 1) / (2 * eta**2))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        logt = (
            lmax * np.log(np.maximum(beta, 1e-300))
            - v
            - np.log(np.maximum(np.abs(v), 1e-300))
            - 2 * np.log(ea)
            + lmax * np.maximum(0, np.log(np.maximum(2 * ea**2 / beta**2, 1e-300)))
        )
    logt = np.where(v > 1, logt, np.inf)
    size = (2 * ns[:, 0] + 1) ** dim - (2 * ns[:, 0] - 1) ** dim
    scale = 2 * np.pi / (np.abs(k).min() ** dim)
    logb = logt.max(axis=1) + np.log(size) + np.log(scale)
    ok = logb < np.log(tol * 1e-3)
    tail = np.flip(np.logical_and.accumulate(np.flip(ok)))
    if not tail.any():
        return cap
    n = int(tail.argmax()) + 1
    for b in R.BUCKETS:
        if n <= b <= cap:
            return b
    return cap


def _nshells(nshells, dim, lmax, k, kpar, a, eta):
    if nshells is None:

        def prepass(k, kpar, a, eta):
            return _rec_nshells(dim, lmax, k, kpar, a, eta)

        return R._prepass("rec", prepass, R.MAX_SHELLS[dim], k, kpar, a, eta)
    return R._record("rec", R._check_nshells(nshells))


# ---------------------------------------------------------------- summation


def _sum(dim, n, b, k, kpar, r, terms_fn):
    """``sum_q terms_fn(q, beta_safe, is_zero) exp(-i q . r)`` over the cube."""

    def term(p, m):
        q = kpar[..., None, :] + p @ b if dim > 1 else kpar[..., None] + b * p[:, 0]
        if dim == 1:
            beta = q / k[..., None]
            qr = q * r[..., None]
            zero = q == 0
        else:
            qn2 = jnp.sum(q * q, axis=-1)
            zero = qn2 == 0
            qs = jnp.where(zero[..., None], 1.0, q)
            beta = jnp.sqrt(jnp.sum(qs * qs, axis=-1)) / k[..., None]
            qr = jnp.sum(q * r[..., None, :], axis=-1)
            q = qs
        t = terms_fn(q, jnp.where(zero, 1.0, beta), zero)
        return R._masked_sum(t, m & jnp.ones_like(zero), jnp.exp(-1j * qr))

    return R._block_sum(term, dim, n)


def _special_or_both(special, special_fn, general_fn, mask):
    """``where(mask(special), special_fn(), general_fn())``, skipping ``general_fn``.

    The shifted sums have a cheap special case (a shift in the lattice plane or on
    the lattice line, ``special``) and an expensive general one; computing both and
    selecting doubled the cost of in-plane arrays such as dimer metasurfaces. When
    every entry is special (``lax.cond`` on the values), only ``special_fn`` runs;
    otherwise both run and are selected, as before. Under ``vmap`` the predicate is
    batched and both run.
    """
    out = jax.eval_shape(general_fn)
    sp = special_fn()  # once, outside the branches: both would compile their own copy

    def only():
        return jnp.broadcast_to(sp, out.shape).astype(out.dtype)

    def both():
        return jnp.where(mask(special), sp, general_fn())

    return jax.lax.cond(jnp.all(special), only, both)


def _val(beta, eta):
    """``(beta^2 - 1) / (2 eta^2)``; ``eta (...)`` against ``beta (..., P)``."""
    return (beta * beta - 1) / (2 * eta[..., None] ** 2)


@R._core
def _core_rec_sw3d(lmax, n, k, eta, kpar, a, r):
    b = reciprocal(a)
    ls, _ = R._sw_modes(lmax)

    def terms(q, beta, zero):
        val = _val(beta, eta)
        g1 = _redincgamma([1.0], val)[..., 0]
        qn = jnp.sqrt(jnp.sum(q * q, axis=-1))
        theta = jnp.arccos(jnp.clip(q[..., 2] / qn, -1, 1))
        phi = jnp.arctan2(q[..., 1], q[..., 0])
        rad = (
            beta[..., None] ** np.arange(lmax + 1)
            * (g1 / eta[..., None] ** 2)[..., None]
        )
        t = rad[..., None] * sph_harm_table(lmax, phi, theta)
        t0 = jnp.exp(-_val(jnp.zeros_like(beta), eta)) / np.sqrt(np.pi)
        at0 = jnp.where((ls == 0) & (np.arange(-lmax, lmax + 1) == 0), 1.0, 0.0)
        return jnp.where(zero[..., None, None], t0[..., None, None] * at0, t)

    s = _sum(3, n, b, k, kpar, r, terms)
    s = s * (2j * (-1j) ** ls * np.pi) / (jnp.abs(volume(a)) * k**3)[..., None, None]
    z0 = jnp.where(jnp.all(r == 0, -1), zero3d(eta), 0)
    s = s.at[..., 0, lmax].add(z0)
    sym = jnp.all(kpar == 0, -1) & jnp.all(r == 0, -1)
    return jnp.where(sym[..., None, None] & (ls % 2 == 1), 0, s)


@R._core
def _core_rec_cw2d(lmax, n, k, eta, kpar, a, r):
    b = reciprocal(a)
    ls = np.arange(-lmax, lmax + 1)

    def terms(q, beta, zero):
        val = _val(beta, eta)
        g1 = _redincgamma([1.0], val)[..., 0] / eta[..., None] ** 2
        phi = jnp.arctan2(q[..., 1], q[..., 0])
        t = (
            beta[..., None] ** np.abs(ls)
            * g1[..., None]
            * jnp.exp(1j * ls * phi[..., None])
        )
        t0 = 2 * jnp.exp(-_val(jnp.zeros_like(beta), eta))
        return jnp.where(zero[..., None], jnp.where(ls == 0, t0[..., None], 0), t)

    s = _sum(2, n, b, k, kpar, r, terms)
    s = s * (2j * (-1j) ** ls) / (jnp.abs(volume(a)) * k**2)[..., None]
    s = s.at[..., lmax].add(jnp.where(jnp.all(r == 0, -1), zero2d(eta), 0))
    sym = jnp.all(kpar == 0, -1) & jnp.all(r == 0, -1)
    return jnp.where(sym[..., None] & (ls % 2 == 1), 0, s)


def _lgf(x):
    return math.lgamma(x + 1)


@R._core
def _core_rec_sw2d(lmax, n, k, eta, kpar, a, r):
    b = reciprocal(a)
    ls, ms = R._sw_modes(lmax)
    jmax = lmax // 2
    orders = 0.5 - np.arange(jmax, -1, -1)  # 1/2 - jmax .. 1/2
    # coefficient tables c[l, m, j] of the n-sum (macc without the beta/eta powers)
    coef = np.zeros((lmax + 1, 2 * lmax + 1, jmax + 1))
    for l in range(lmax + 1):  # noqa: E741
        for m in range(-l, l + 1):
            if (l + m) % 2:
                continue
            c = math.exp(-_lgf((l + m) // 2) - _lgf((l - m) // 2))
            for j in range((l - abs(m)) // 2 + 1):
                coef[l, m + lmax, j] = c
                c *= ((l + m) // 2 - j) * ((l - m) // 2 - j) / (j + 1)
    # beta = 0: sqrt(2) Gamma(1/2 - l/2, val) / (l/2)! for m = 0, even l
    c0 = np.zeros((lmax + 1, 2 * lmax + 1))
    for l in range(0, lmax + 1, 2):  # noqa: E741
        c0[l, lmax] = math.sqrt(2) / math.exp(_lgf(l // 2))
    pref = np.zeros((lmax + 1, 2 * lmax + 1), complex)
    for l in range(lmax + 1):  # noqa: E741
        for m in range(-l, l + 1):
            if (l + m) % 2 == 0:
                pref[l, m + lmax] = (
                    math.sqrt((2 * l + 1) * 0.5)
                    * 1j**m
                    * math.exp(0.5 * (_lgf(l + m) + _lgf(l - m)))
                    / 2**l
                )

    def terms(q, beta, zero):
        val = _val(beta, eta)
        g = _redincgamma(orders, val)[..., ::-1]  # (..., P, j): order 1/2 - j
        e = eta[..., None, None]
        j = np.arange(jmax + 1)
        # macc_j = beta^l / eta * (2 eta^2 / beta^2)^j * coef
        w = (2 * e**2 / beta[..., None] ** 2) ** j * g / e  # (..., P, j)
        bl = beta[..., None] ** np.arange(lmax + 1)  # (..., P, L)
        t = bl[..., None] * jnp.einsum("...j,lmj->...lm", w, coef)
        phi = jnp.arctan2(q[..., 1], q[..., 0])
        t = t * jnp.exp(1j * np.arange(-lmax, lmax + 1) * phi[..., None, None])
        val0 = _branch(_val(jnp.zeros_like(beta), eta))
        g0 = incgamma_table(-jmax, 0, val0, half=True)[..., ::-1]  # 1/2 - j
        t0 = jnp.einsum("...j,lmj->...lm", g0, _pick_l_half(lmax)) * c0
        return jnp.where(zero[..., None, None], t0, t)

    s = _sum(2, n, b, k, kpar, r, terms)
    s = s * pref / (jnp.abs(volume(a)) * k**2)[..., None, None]
    s = s.at[..., 0, lmax].add(jnp.where(jnp.all(r == 0, -1), zero3d(eta), 0))
    sym = jnp.all(kpar == 0, -1) & jnp.all(r == 0, -1)
    return jnp.where(sym[..., None, None] & (ms % 2 == 1), 0, s)


def _pick_l_half(lmax):
    """Selector ``[l, m, j] = 1`` for ``j = l // 2`` (the order ``1/2 - l/2``)."""
    out = np.zeros((lmax + 1, 2 * lmax + 1, lmax // 2 + 1))
    for l in range(0, lmax + 1, 2):  # noqa: E741
        out[l, :, l // 2] = 1
    return out


def _line_core(lmax, n, k, eta, kpar, a, r, cyl):
    """``recsumsw1d`` (``cyl=False``, l >= 0) and ``recsumcw1d`` (|l| <= lmax)."""
    b = 2 * np.pi / a
    lab = np.arange(lmax + 1)
    jmax = lmax // 2
    j = np.arange(jmax + 1)
    # coef[l, j]: prod_{i<j} (l - 2i)(l - 2i - 1) / (i + 1)
    coef = np.zeros((lmax + 1, jmax + 1))
    for l in lab:  # noqa: E741
        c = 1.0
        for jj in range(l // 2 + 1):
            coef[l, jj] = c
            c *= (l - 2 * jj) * (l - 2 * jj - 1) / (jj + 1)
    if cyl:
        orders = 0.5 - j[::-1]  # 1/2 - jmax .. 1/2
    else:
        orders = -j[::-1].astype(float)  # -jmax .. 0
    # beta = 0: Gamma(o_l, val) / 2^l * l! / (l/2)! (* sqrt 2 for cyl), even l
    c0 = np.array(
        [
            (math.sqrt(2) if cyl else 1.0) * math.exp(_lgf(l) - _lgf(l // 2)) / 2**l
            if l % 2 == 0
            else 0.0
            for l in lab  # noqa: E741
        ]
    )

    def terms(q, beta, zero):
        val = _val(beta, eta)
        g = _redincgamma(orders, val)[..., ::-1]  # order (1/2 or 0) - j
        e = eta[..., None, None]
        w = (e**2 / (2 * beta[..., None] ** 2)) ** j * g  # (..., P, j)
        if cyl:
            w = w / e
        t = beta[..., None] ** lab * jnp.einsum("...j,lj->...l", w, coef)
        val0 = _branch(_val(jnp.zeros_like(beta), eta))
        if cyl:
            g0 = incgamma_table(-jmax, 0, val0, half=True)[..., ::-1]
        else:
            g0 = incgamma_table(-jmax, 0, val0)[..., ::-1]
        t0 = g0[..., lab // 2] * c0
        return jnp.where(zero[..., None], t0, t)

    s = _sum(1, n, b, k, kpar, r, terms)  # (..., lmax + 1) in |l|
    z0 = jnp.where(r == 0, (zero2d if cyl else zero3d)(eta), 0)
    if cyl:
        ls = np.arange(-lmax, lmax + 1)
        s = s[..., np.abs(ls)] * ((-1j) ** ls * np.sqrt(2 / np.pi))
        s = s / (jnp.abs(a) * k)[..., None]
        s = s.at[..., lmax].add(z0)
    else:
        ls = lab
        s = s * ((-1j) ** (ls + 1) * np.sqrt((2 * ls + 1) / np.pi))
        s = s / (2 * jnp.abs(a) * k)[..., None]
        s = s.at[..., 0].add(z0)
    sym = (kpar == 0) & ((r == 0) | (jnp.abs(a * 0.5) == jnp.abs(r)))
    return jnp.where(sym[..., None] & (ls % 2 == 1), 0, s)


@R._core
def _core_rec_sw1d(lmax, n, k, eta, kpar, a, r):
    return _line_core(lmax, n, k, eta, kpar, a, r, cyl=False)


@R._core
def _core_rec_cw1d(lmax, n, k, eta, kpar, a, r):
    return _line_core(lmax, n, k, eta, kpar, a, r, cyl=True)


# ------------------------------------------------------------ shifted sums


def _fact(x):
    return math.exp(math.lgamma(x + 1))


def _redintkambe(nmax, val, kappa, odd):
    """``_redintkambe`` (_esum.pyx:102-125) for ``nu = 1/2 - n`` or ``nu = -n``.

    ``2 I_{2 nu - 1}(x, -i / kappa) kappa^(2 nu)``, ``x = sqrt(-2 val kappa^2)``, for
    ``n = 0 .. nmax`` (last axis); ``odd=False``: ``nu = 1/2 - n`` (orders ``-2n``),
    ``odd=True``: ``nu = -n`` (orders ``-2n - 1``). ``val (..., P)``, ``kappa (...)``
    (not 0: the shifted sums dispatch to the unshifted ones for a zero shift). For
    ``val = 0`` it is ``_redincgamma(nu, 0)``, as treams. The Kambe integrals with
    the imaginary lower limit ``-i / kappa`` are accurate here (#104).
    """
    kappa = jnp.where(jnp.real(kappa) < 0, -kappa, kappa)[..., None]
    zero = val == 0
    x = jnp.sqrt(-2 * jnp.where(zero, 1.0, val) * kappa**2 + 0j)
    ns = np.arange(nmax + 1)
    hi = -1 if odd else 0
    # one parity, highest first (order n)
    tab = intkambe_table(hi - 2 * nmax, hi, x, (-1j / kappa), step=2)[..., ::-1]
    nu = -ns if odd else 0.5 - ns
    out = 2 * tab * kappa[..., None] ** (2 * nu)
    at0 = np.array([_redinc_at_zero(v) for v in nu])
    return jnp.where(zero[..., None], at0, out)


def _poly_coef(lmax, kind):
    """Coefficients ``C[l, m, n, s]`` of treams' ``_s_sum_*`` as polynomials.

    ``_s_sum_sw2d(l, |m|, n, krz, beta) = sum_s C (-krz)^(2n-s) beta^(l-s)``,
    ``_s_sum_sw1d(l, |m|, n, krho, beta) = sum_s C krho^(2n-s) beta^(l-s)``,
    ``_s_sum_cw1d(l, n, ky, beta) = sum_s C ky^(2n-s) beta^(l-s)`` (``m`` unused).
    Closed forms of treams' recurrences; treams' separate ``beta = 0`` branches are
    the same polynomials at ``beta = 0``.
    """
    c = np.zeros((lmax + 1, 2 * lmax + 1, lmax + 1, lmax + 1))
    for l in range(lmax + 1):  # noqa: E741
        for m in range(-l, l + 1) if kind != "cw1d" else [0]:
            am = abs(m)
            for n in range(lmax + 1):
                for s in range(n, l + 1):
                    if kind == "sw2d":
                        ok = n <= l - am and s <= min(l - am, 2 * n)
                        ok = ok and (s - (l - am)) % 2 == 0
                        if ok:
                            den = _fact(2 * n - s) * _fact((l + am - s) // 2)
                            den *= _fact((l - am - s) // 2) * _fact(s - n)
                            c[l, m + lmax, n, s] = 1 / den
                    elif kind == "sw1d":
                        stop = l if (l - am) % 2 == 0 else l - 1
                        ok = am <= n <= stop and s <= min(2 * n - am, l)
                        ok = ok and (s - am) % 2 == 0
                        if ok:
                            den = _fact(n - (s + am) // 2) * _fact(n - (s - am) // 2)
                            den *= _fact(s - n) * _fact(l - s)
                            c[l, m + lmax, n, s] = 1 / den
                    elif s <= 2 * n and n <= l:
                        den = _fact(2 * n - s) * _fact(l - s) * _fact(s - n)
                        c[l, lmax, n, s] = _fact(l) * (-1) ** s / (2**s * den)
    return c


def _poly_terms(coef, w, u, beta, lmax):
    """``sum_{n,s} coef[l,m,n,s] u^(2n-s) beta^(l-s) w[..., p, n]`` -> (..., p, l, m).

    ``u (...)`` (per batch entry), ``beta (..., p)``, ``w (..., p, n)``.
    """
    ls, ns, ss = np.arange(lmax + 1), np.arange(lmax + 1), np.arange(lmax + 1)
    upow = u[..., None] ** np.arange(2 * lmax + 1)  # (..., e)
    bpow = beta[..., None] ** np.arange(lmax + 1)  # (..., p, e)
    ui = np.clip(2 * ns[:, None] - ss[None, :], 0, 2 * lmax)  # (n, s)
    bi = np.clip(ls[:, None] - ss[None, :], 0, lmax)  # (l, s)
    return jnp.einsum(
        "lmns,...ns,...pls,...pn->...plm", coef, upow[..., ui], bpow[..., bi], w
    )


@R._core
def _core_rec_sw2d_shift(lmax, n, k, eta, kpar, a, r):
    b = reciprocal(a)
    rz = r[..., 2]
    inplane = jnp.abs(rz) < 1e-100
    rz = jnp.where(inplane, 1.0, rz)
    krz = k * rz
    coef = _poly_coef(lmax, "sw2d")
    ms = np.arange(-lmax, lmax + 1)
    macc = (2 * eta[..., None] ** 2) ** np.arange(lmax + 1) / (
        eta[..., None] * np.sqrt(2)
    )

    def terms(q, beta, zero):
        beta = jnp.where(zero, 0.0, beta)
        phi = jnp.where(zero, 0.0, jnp.arctan2(q[..., 1], q[..., 0]))
        w = _redintkambe(lmax, _branch(_val(beta, eta)), krz * eta, odd=False)
        w = w * macc[..., None, :]
        t = _poly_terms(coef, w, -krz, beta, lmax)
        return t * jnp.exp(1j * ms * phi[..., None, None])

    pref = np.zeros((lmax + 1, 2 * lmax + 1), complex)
    for l in range(lmax + 1):  # noqa: E741
        for m in range(-l, l + 1):
            pref[l, m + lmax] = (
                math.sqrt(2 * l + 1)
                * (-1j) ** m
                * math.exp(0.5 * (math.lgamma(l + m + 1) + math.lgamma(l - m + 1)))
                / (-2) ** l
            )

    def general():
        s = _sum(2, n, b, k, kpar, r[..., :2], terms)
        return s * pref / (jnp.abs(volume(a)) * k**2)[..., None, None]

    def special():
        return R._CORES["rec_sw2d"](lmax, n, k, eta, kpar, a, r[..., :2])

    return _special_or_both(inplane, special, general, lambda c: c[..., None, None])


@R._core
def _core_rec_sw1d_shift(lmax, n, k, eta, kpar, a, r):
    b = 2 * np.pi / a
    rho = jnp.hypot(r[..., 0], r[..., 1])
    onaxis = (jnp.abs(r[..., 0]) < 1e-100) & (jnp.abs(r[..., 1]) < 1e-100)
    rho = jnp.where(onaxis, 1.0, rho)
    krho = k * rho
    coef = _poly_coef(lmax, "sw1d")
    macc = (0.5 * eta[..., None] ** 2) ** np.arange(lmax + 1)

    def terms(q, beta, zero):
        beta = jnp.where(zero, 0.0, beta)
        w = _redintkambe(lmax, _branch(_val(beta, eta)), krho * eta, odd=True)
        return _poly_terms(coef, w * macc[..., None, :], krho, beta, lmax)

    pref = np.zeros((lmax + 1, 2 * lmax + 1), complex)
    for l in range(lmax + 1):  # noqa: E741
        for m in range(-l, l + 1):
            pref[l, m + lmax] = (
                -1j
                * math.sqrt((2 * l + 1) / math.pi)
                * (-1j) ** (l - m)
                * math.exp(0.5 * (math.lgamma(l + m + 1) + math.lgamma(l - m + 1)))
                / 2
            )
    ms = np.arange(-lmax, lmax + 1)

    def general():
        s = _sum(1, n, b, k, kpar, r[..., 2], terms)
        phase = jnp.exp(1j * ms * jnp.arctan2(-r[..., 1], -r[..., 0])[..., None])
        return s * pref * phase[..., None, :] / (jnp.abs(a) * k)[..., None, None]

    def special():
        s1 = R._CORES["rec_sw1d"](lmax, n, k, eta, kpar, a, r[..., 2])
        return jnp.where(ms == 0, s1[..., None], 0)

    return _special_or_both(onaxis, special, general, lambda c: c[..., None, None])


@R._core
def _core_rec_cw1d_shift(lmax, n, k, eta, kpar, a, r):
    b = 2 * np.pi / a
    online = jnp.abs(r[..., 1]) < 1e-100
    ky = k * jnp.where(online, 1.0, r[..., 1])
    coef = _poly_coef(lmax, "cw1d")[:, lmax]  # (L, n, s)
    sign = (-1.0) ** np.arange(lmax + 1)  # ky -> -ky for l < 0
    coef = np.stack([coef, coef * sign], axis=1)  # (L, 2, n, s): l >= 0, l < 0
    macc = (2 * eta[..., None] ** 2) ** np.arange(lmax + 1) / (
        np.sqrt(2) * eta[..., None]
    )

    def terms(q, beta, zero):
        beta = jnp.where(zero, 0.0, beta)
        w = _redintkambe(lmax, _branch(_val(beta, eta)), ky * eta, odd=False)
        return _poly_terms(coef, w * macc[..., None, :], ky, beta, lmax)

    ls = np.arange(-lmax, lmax + 1)

    def general():
        s = _sum(1, n, b, k, kpar, r[..., 0], terms)  # (..., |l|, sign)
        s = s[..., np.abs(ls), (ls < 0).astype(int)]
        return 2 * (-1j) ** ls * s / (np.sqrt(np.pi) * jnp.abs(a) * k)[..., None]

    def special():
        return R._CORES["rec_cw1d"](lmax, n, k, eta, kpar, a, r[..., 0])

    return _special_or_both(online, special, general, lambda c: c[..., None])


# ------------------------------------------------------------------ public API


def _plane(name, dim, lmax, k, kpar, a, r, eta, nshells, rdim=None):
    a = R._lattice(a, dim)
    k, eta = R._prep(k, eta, a, dim)
    k, eta, (kpar, r) = R._batch(k, eta, R._vec(kpar, dim), R._vec(r, rdim or dim))
    n = _nshells(nshells, dim, lmax, k, kpar, a, eta)
    return R._run(name, lmax, n, k, eta, kpar, a, r)


def _line(name, lmax, k, kpar, a, r, eta, nshells):
    a = R._lattice(a, 1)
    k, eta = R._prep(k, eta, a, 1)
    k, eta, kpar, r = R._batch1d(k, eta, R._scalar(kpar), R._scalar(r))
    n = _nshells(nshells, 1, lmax, k, kpar, a, eta)
    return R._run(name, lmax, n, k, eta, kpar, a, r)


_ARGS_DOC = """
    Args:
        lmax: Static maximal degree (order for the cylindrical sums).
        k: Wave number(s), real or complex.
        kpar: Bloch wave vector ``(..., d)`` (a scalar per batch entry in 1d).
        a: Lattice vectors as rows ``(d, d)``, or the lattice constant in 1d.
        r: Shift ``(..., d)`` (scalar in 1d).
        eta: Ewald parameter, 0 for treams' automatic choice (:func:`ewald_eta`).
        nshells: Static shell count ``N`` (cube ``[-N, N]^d``); None: pre-pass.
"""


def recsumsw3d_table(
    lmax: int,
    k: ArrayLike,
    kpar: ArrayLike,
    a: ArrayLike,
    r: ArrayLike,
    eta: ArrayLike = 0,
    *,
    nshells: int | None = None,
) -> jnp.ndarray:
    """Reciprocal-space sum of a 3d lattice, spherical solutions (``recsumsw3d``).

    Port of ``recsumsw3d`` (``_esum.pyx:870-913``) with the summand ``_recsw3d``:
    ``2 i (-i)^l pi / (|V| k^3) sum_q Y_lm(q) beta^l Gamma(1, v) / (-v) / eta^2
    e^{-i q . r}``, ``v = (beta^2 - 1) / (2 eta^2)``, plus ``zero3d(eta)`` for
    ``l = 0`` at ``r = 0``.
    """
    return _plane("rec_sw3d", 3, lmax, k, kpar, a, r, eta, nshells)


def recsumsw2d_table(
    lmax: int,
    k: ArrayLike,
    kpar: ArrayLike,
    a: ArrayLike,
    r: ArrayLike,
    eta: ArrayLike = 0,
    *,
    nshells: int | None = None,
) -> jnp.ndarray:
    """Reciprocal-space sum of a 2d lattice, spherical solutions (``recsumsw2d``).

    Port of ``recsumsw2d`` (``_esum.pyx:612-660``) with the summand ``_recsw2d``
    (the n-sum over ``Gamma(1/2 - n, v) / (-v)^(1/2 - n)``), plus ``zero3d(eta)`` for
    ``l = 0`` at ``r = 0``. Exact zeros for odd ``l + m`` and, at ``kpar = r = 0``,
    odd ``m``.
    """
    return _plane("rec_sw2d", 2, lmax, k, kpar, a, r, eta, nshells)


def recsumcw2d_table(
    lmax: int,
    k: ArrayLike,
    kpar: ArrayLike,
    a: ArrayLike,
    r: ArrayLike,
    eta: ArrayLike = 0,
    *,
    nshells: int | None = None,
) -> jnp.ndarray:
    """Reciprocal-space sum of a 2d lattice, cylindrical solutions (``recsumcw2d``).

    Port of ``recsumcw2d`` (``_esum.pyx:545-560``) with the summand ``_reccw2d``,
    plus ``zero2d(eta)`` for ``l = 0`` at ``r = 0``; ``l = -lmax .. lmax``.
    """
    return _plane("rec_cw2d", 2, lmax, k, kpar, a, r, eta, nshells)


def recsumsw1d_table(
    lmax: int,
    k: ArrayLike,
    kpar: ArrayLike,
    a: ArrayLike,
    r: ArrayLike,
    eta: ArrayLike = 0,
    *,
    nshells: int | None = None,
) -> jnp.ndarray:
    """Reciprocal-space sum of a 1d lattice, spherical solutions (``recsumsw1d``).

    Port of ``recsumsw1d`` (``_esum.pyx:716-745``) with the summand ``_recsw1d``
    (n-sum over ``Gamma(-n, v) / (-v)^(-n)``), plus ``zero3d(eta)`` for ``l = 0`` at
    ``r = 0``. Returns ``(..., lmax + 1)``.
    """
    return _line("rec_sw1d", lmax, k, kpar, a, r, eta, nshells)


def recsumcw1d_table(
    lmax: int,
    k: ArrayLike,
    kpar: ArrayLike,
    a: ArrayLike,
    r: ArrayLike,
    eta: ArrayLike = 0,
    *,
    nshells: int | None = None,
) -> jnp.ndarray:
    """Reciprocal-space sum of a 1d lattice, cylindrical solutions (``recsumcw1d``).

    Port of ``recsumcw1d`` (``_esum.pyx:800-825``) with the summand ``_reccw1d``,
    plus ``zero2d(eta)`` for ``l = 0`` at ``r = 0``; ``l = -lmax .. lmax``.
    """
    return _line("rec_cw1d", lmax, k, kpar, a, r, eta, nshells)


def _shift1d(name, lmax, k, kpar, a, r, eta, nshells, nr):
    a = R._lattice(a, 1)
    k, eta = R._prep(k, eta, a, 1)
    r = R._vec(r, nr)
    k, eta, kpar, _ = R._batch1d(k, eta, R._scalar(kpar), r[..., 0])
    r = jnp.broadcast_to(r, k.shape + (nr,))
    n = _nshells(nshells, 1, lmax, k, kpar, a, eta)
    return R._run(name, lmax, n, k, eta, kpar, a, r)


def recsumsw2d_shift_table(
    lmax: int,
    k: ArrayLike,
    kpar: ArrayLike,
    a: ArrayLike,
    r: ArrayLike,
    eta: ArrayLike = 0,
    *,
    nshells: int | None = None,
) -> jnp.ndarray:
    """Reciprocal-space sum of a 2d lattice with an out-of-plane shift (sw).

    Port of ``recsumsw2d_shift`` (``_esum.pyx:1076-1143``) with ``_n_sum_sw2d``,
    ``_s_sum_sw2d`` and ``_redintkambe``; for ``|r_z| < 1e-100`` it is
    :func:`recsumsw2d_table` of ``(r_x, r_y)``. ``r`` has shape ``(..., 3)``.
    """
    return _plane("rec_sw2d_shift", 2, lmax, k, kpar, a, r, eta, nshells, rdim=3)


def recsumsw1d_shift_table(
    lmax: int,
    k: ArrayLike,
    kpar: ArrayLike,
    a: ArrayLike,
    r: ArrayLike,
    eta: ArrayLike = 0,
    *,
    nshells: int | None = None,
) -> jnp.ndarray:
    """Reciprocal-space sum of a 1d lattice (along z) with an off-axis shift (sw).

    Port of ``recsumsw1d_shift`` (``_esum.pyx:1264-1327``) with ``_n_sum_sw1d`` and
    ``_s_sum_sw1d``; on the axis it is :func:`recsumsw1d_table` at ``r_z`` for
    ``m = 0`` and 0 otherwise. ``r`` has shape ``(..., 3)``; returns
    ``(..., lmax + 1, 2 lmax + 1)``.
    """
    return _shift1d("rec_sw1d_shift", lmax, k, kpar, a, r, eta, nshells, 3)


def recsumcw1d_shift_table(
    lmax: int,
    k: ArrayLike,
    kpar: ArrayLike,
    a: ArrayLike,
    r: ArrayLike,
    eta: ArrayLike = 0,
    *,
    nshells: int | None = None,
) -> jnp.ndarray:
    """Reciprocal-space sum of a 1d lattice (along x) with an off-axis shift (cw).

    Port of ``recsumcw1d_shift`` (``_esum.pyx:1471-1519``) with ``_n_sum_cw1d`` and
    ``_s_sum_cw1d``; for ``|r_y| < 1e-100`` it is :func:`recsumcw1d_table` at
    ``r_x``. ``r`` has shape ``(..., 2)``; returns ``(..., 2 lmax + 1)``.
    """
    return _shift1d("rec_cw1d_shift", lmax, k, kpar, a, r, eta, nshells, 2)


for _f in (
    recsumsw2d_shift_table,
    recsumsw1d_shift_table,
    recsumcw1d_shift_table,
    recsumsw3d_table,
    recsumsw2d_table,
    recsumcw2d_table,
    recsumsw1d_table,
    recsumcw1d_table,
):
    _f.__doc__ += _ARGS_DOC
