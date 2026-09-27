"""Spike E1.1 (#14): evaluation strategies for order-dependent special functions.

Prototypes of `spherical_hankel1(n, z)` and integer-order `hankel1(m, z)` (complex z),
each returning the full order table `(*z.shape, nmax + 1)`:

(a) `*_loop`:     per element and order, a `while_loop` recurrence of length n, vmapped.
(b) `*_table`:    one fixed-length `lax.scan` recurrence for all orders, then gather.
(c) `*_callback`: `jax.pure_callback` into scipy (AMOS), like treams.
(d) `*_xsf`:      XLA FFI custom call into scipy's C++ `xsf` (see `xsf_ffi/`).

Also `spherical_jn_table_up` (upward j, unstable for |z| < n) and
`spherical_jn_table_miller` (downward ratio recurrence), to measure the stable-direction
problem. This is prototype code: no custom_jvp, no ±0j or z = 0 special cases.

treams reference: `treams/special/_bessel.pyx:34` computes
`spherical_hankel1(n, z) = sqrt(pi / (2 z)) * hankel1(n + 1/2, z)` with scipy/AMOS.
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

# --------------------------------------------------------------------------- spherical


def _sph_h1_seeds(z):
    e = jnp.exp(1j * z)
    h0 = -1j * e / z
    h1 = -e * (z + 1j) / (z * z)
    return h0, h1


def _sph_up(nmax, f0, f1, z):
    """Upward recurrence f_{n+1} = (2n+1)/z f_n - f_{n-1}; returns (..., nmax+1)."""
    if nmax == 0:
        return f0[..., None]

    def step(carry, n):
        fm, f = carry
        fp = (2 * n + 1) / z * f - fm
        return (f, fp), fp

    _, rest = lax.scan(step, (f0, f1), jnp.arange(1, nmax, dtype=z.real.dtype))
    return jnp.concatenate([f0[None], f1[None], rest], axis=0)[: nmax + 1].transpose(
        *range(1, z.ndim + 1), 0
    )


def spherical_hankel1_table(nmax, z):
    """(b) All orders 0..nmax of h1_n(z) by upward recurrence (stable for h)."""
    z = jnp.asarray(z, dtype=jnp.complex128)
    h0, h1 = _sph_h1_seeds(z)
    return _sph_up(nmax, h0, h1, z)


def spherical_jn_table_up(nmax, z):
    """Upward j_n: loses ~log10(|y_n/j_n|) digits once n > |z| (for comparison only)."""
    z = jnp.asarray(z, dtype=jnp.complex128)
    s, c = jnp.sin(z), jnp.cos(z)
    return _sph_up(nmax, s / z, s / (z * z) - c / z, z)


def spherical_jn_table_miller(nmax, z, extra=None):
    """Downward ratio recurrence (Miller) for j_n, static start order.

    r_n = j_n / j_{n-1} = 1 / ((2n+1)/z - r_{n+1}), started at r_{M+1} = 0 with the
    static M = 2 nmax + 30 (enough for |z| <= nmax). Normalised by j_0 or j_1,
    whichever is larger. For |z| > nmax all orders are in the oscillatory regime and
    the upward recurrence is used instead (select with jnp.where).
    """
    z = jnp.asarray(z, dtype=jnp.complex128)
    m = 2 * nmax + 30 if extra is None else nmax + extra
    s, c = jnp.sin(z), jnp.cos(z)
    j0 = s / z
    j1 = s / (z * z) - c / z

    def step(r, n):
        r = 1 / ((2 * n + 1) / z - r)
        return r, r

    _, rs = lax.scan(step, jnp.zeros_like(z), jnp.arange(m, 0, -1, dtype=z.real.dtype))
    rs = rs[::-1][:nmax]  # r_1 .. r_nmax, shape (nmax, ...)
    if nmax == 0:
        return j0[..., None]
    use0 = jnp.abs(j0) >= jnp.abs(j1)
    # from j0: j_n = j0 * r_1 ... r_n ; from j1: j_n = j1 * r_2 ... r_n (n >= 1)
    from0 = j0 * jnp.cumprod(rs, axis=0)
    from1 = j1 * jnp.concatenate(
        [jnp.ones_like(rs[:1]), jnp.cumprod(rs[1:], axis=0)], axis=0
    )
    rest = jnp.where(use0, from0, from1)
    jm = jnp.concatenate([j0[None], rest], axis=0).transpose(*range(1, z.ndim + 1), 0)
    ju = spherical_jn_table_up(nmax, z)
    return jnp.where((jnp.abs(z) > nmax)[..., None], ju, jm)


def _sph_h1_scalar(n, z):
    h0, h1 = _sph_h1_seeds(z)

    def body(i, carry):
        fm, f = carry
        return f, (2 * i + 1) / z * f - fm

    _, hn = lax.fori_loop(1, jnp.maximum(n, 1), body, (h0, h1))
    return jnp.where(n == 0, h0, hn)


def spherical_hankel1_loop(nmax, z):
    """(a) One while_loop per (element, order), vmapped (cost O(nmax^2) per element)."""
    z = jnp.asarray(z, dtype=jnp.complex128)
    n = jnp.arange(nmax + 1)
    zz, nn = jnp.broadcast_arrays(z[..., None], n)
    f = jax.vmap(_sph_h1_scalar)
    return f(nn.ravel(), zz.ravel()).reshape(zz.shape)


def _np_sph_h1(nmax, z):
    import scipy.special as sc

    z = np.asarray(z)[..., None]
    n = np.arange(nmax + 1)
    return np.sqrt(np.pi / (2 * z)) * sc.hankel1(n + 0.5, z)


def spherical_hankel1_callback(nmax, z):
    """(c) pure_callback into scipy (AMOS), exactly the treams formula."""
    z = jnp.asarray(z, dtype=jnp.complex128)
    out = jax.ShapeDtypeStruct((*z.shape, nmax + 1), jnp.complex128)
    return jax.pure_callback(
        lambda x: _np_sph_h1(nmax, x).astype(np.complex128),
        out,
        z,
        vmap_method="broadcast_all",
    )


# ------------------------------------------------------------------------- cylindrical

_EULER = 0.57721566490153286061
_NSER = 50
_NASY = 28
_R_SWITCH = 14.0


def _series_coeffs():
    k = np.arange(_NSER)
    fact = np.array([math.factorial(int(i)) for i in k], dtype=float)
    harm = np.concatenate([[0.0], np.cumsum(1.0 / np.arange(1, _NSER))])  # H_k
    sgn = (-1.0) ** k
    cj0 = sgn / fact**2
    cj1 = sgn / (fact * fact * (k + 1))  # 1/(k!(k+1)!)
    cy0 = -sgn * harm / fact**2  # (-1)^{k+1} H_k/(k!)^2
    psi = -2 * _EULER + harm + (harm + 1.0 / (k + 1))  # psi(k+1) + psi(k+2)
    cy1 = sgn * psi / (fact * fact * (k + 1))
    return [c[::-1].copy() for c in (cj0, cj1, cy0, cy1)]  # highest first (Horner)


_CJ0, _CJ1, _CY0, _CY1 = _series_coeffs()


def _asy_coeffs(nu):
    a = [1.0]
    for k in range(1, _NASY):
        a.append(a[-1] * (4 * nu * nu - (2 * k - 1) ** 2) / (k * 8))
    return np.array(a) * (1j ** np.arange(_NASY))


_A0, _A1 = _asy_coeffs(0.0), _asy_coeffs(1.0)


def _horner(c, w):
    return lax.fori_loop(
        1, len(c), lambda i, acc: acc * w + jnp.asarray(c)[i], jnp.full_like(w, c[0])
    )


def _cyl_h1_seeds(z):
    """H1_0(z), H1_1(z): power series for |z| < 14, Hankel asymptotics otherwise.

    Prototype seed only (~1e-12 near |z| = 14, worse for large Im z < 14); the
    production seed is an E2 task (see docs/benchmarks/e1.1.md).
    """
    small = jnp.abs(z) < _R_SWITCH
    zs = jnp.where(small, z, 1.0)
    w = zs * zs / 4
    lg = (2 / jnp.pi) * (jnp.log(zs / 2) + _EULER)
    j0 = _horner(_CJ0, w)
    j1 = zs / 2 * _horner(_CJ1, w)
    y0 = lg * j0 + (2 / jnp.pi) * _horner(_CY0, w)
    y1 = -2 / (jnp.pi * zs) + (2 / jnp.pi) * jnp.log(zs / 2) * j1
    y1 = y1 - zs / (2 * jnp.pi) * _horner(_CY1, w)
    zl = jnp.where(small, 1.0 + _R_SWITCH, z)
    iz = 1 / zl
    pre = jnp.sqrt(2 / (jnp.pi * zl))
    a0 = pre * jnp.exp(1j * (zl - jnp.pi / 4)) * _horner(_A0[::-1], iz)
    a1 = pre * jnp.exp(1j * (zl - 3 * jnp.pi / 4)) * _horner(_A1[::-1], iz)
    return jnp.where(small, j0 + 1j * y0, a0), jnp.where(small, j1 + 1j * y1, a1)


def _cyl_up(mmax, f0, f1, z):
    if mmax == 0:
        return f0[..., None]

    def step(carry, m):
        fm, f = carry
        fp = (2 * m) / z * f - fm
        return (f, fp), fp

    _, rest = lax.scan(step, (f0, f1), jnp.arange(1, mmax, dtype=z.real.dtype))
    return jnp.concatenate([f0[None], f1[None], rest], axis=0)[: mmax + 1].transpose(
        *range(1, z.ndim + 1), 0
    )


def hankel1_table(mmax, z):
    """(b) H1_m(z) for m = 0..mmax by upward recurrence from the seeds."""
    z = jnp.asarray(z, dtype=jnp.complex128)
    h0, h1 = _cyl_h1_seeds(z)
    return _cyl_up(mmax, h0, h1, z)


def _cyl_h1_scalar(m, z):
    h0, h1 = _cyl_h1_seeds(z)

    def body(i, carry):
        fm, f = carry
        return f, (2 * i) / z * f - fm

    _, hm = lax.fori_loop(1, jnp.maximum(m, 1), body, (h0, h1))
    return jnp.where(m == 0, h0, hm)


def hankel1_loop(mmax, z):
    """(a) One while_loop per (element, order), vmapped."""
    z = jnp.asarray(z, dtype=jnp.complex128)
    m = jnp.arange(mmax + 1)
    zz, mm = jnp.broadcast_arrays(z[..., None], m)
    return jax.vmap(_cyl_h1_scalar)(mm.ravel(), zz.ravel()).reshape(zz.shape)


def _np_h1(mmax, z):
    import scipy.special as sc

    return sc.hankel1(np.arange(mmax + 1), np.asarray(z)[..., None])


def hankel1_callback(mmax, z):
    """(c) pure_callback into scipy.special.hankel1 (AMOS)."""
    z = jnp.asarray(z, dtype=jnp.complex128)
    out = jax.ShapeDtypeStruct((*z.shape, mmax + 1), jnp.complex128)
    return jax.pure_callback(
        lambda x: _np_h1(mmax, x).astype(np.complex128),
        out,
        z,
        vmap_method="broadcast_all",
    )
