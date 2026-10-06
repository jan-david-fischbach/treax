"""Scattering coefficients (port of treams/coeffs.pyx). Issues E5.5-E5.7.

Available: ``mie``/``mie_table`` (multilayer chiral sphere, #48),
``mie_cyl``/``mie_cyl_table`` (multilayer chiral cylinder, #49) and ``fresnel``
(#50). Batched over the leading ``K`` axis; the per-layer transfer matrices are small
dense blocks, so batching uses batched matrix products and solves over ``(K, ...)``.
"""

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from treax import _config
from treax.special import (
    angled_sqrt,
    hankel1_d_table,
    hankel1_table,
    jv_d_table,
    jv_table,
    spherical_hankel1_d_table,
    spherical_hankel1_table,
    spherical_jn_d_table,
    spherical_jn_table,
)
from treax.special._gather import take_static

__all__ = ["fresnel", "mie", "mie_cyl", "mie_cyl_table", "mie_table"]


def _riccati(lmax, x):
    """``j, h, psi = j' + j/x, chi = h' + h/x`` for all ``l <= lmax`` (last axis)."""
    j = spherical_jn_table(lmax, x)
    h = spherical_hankel1_table(lmax, x)
    xs = x[..., None]
    return (
        j,
        h,
        spherical_jn_d_table(lmax, x) + j / xs,
        spherical_hankel1_d_table(lmax, x) + h / xs,
    )


def _interface(lmax, xn, z, innermost):
    """Transfer matrix ``(..., L, 4, ncol)`` of one interface (``coeffs.pyx:34-128``).

    ``xn[..., i, p]``: size parameter times the wave number of helicity ``p`` in the
    medium inside (``i = 0``) and outside (``i = 1``); ``z (..., 2)`` impedances.
    Columns: the inner coefficients (regular, then outgoing; helicity 0, 1), rows the
    outer ones. treams fills the transposed (column-major) array; entries are the same.
    """
    sb, sh, psi, chi = _riccati(lmax, xn)  # each (..., 2, 2, L)
    zs = ((z[..., 1] + z[..., 0]) / (2j * z[..., 0]))[..., None]
    zd = ((z[..., 1] - z[..., 0]) / (2j * z[..., 0]))[..., None]
    ncol = 2 if innermost else 4
    rows = []
    for b in range(4):
        ho = b % 2  # helicity of the outer coefficient
        x2 = xn[..., 1, ho, None] ** 2
        if b < 2:  # incident (regular) outer coefficients
            p, q, sgn_same = chi[..., 1, ho, :], sh[..., 1, ho, :], -1
        else:  # scattered (outgoing) outer coefficients
            p, q, sgn_same = -psi[..., 1, ho, :], sb[..., 1, ho, :], 1
        row = []
        for a in range(ncol):
            hi = a % 2
            f, g = (sb, psi) if a < 2 else (sh, chi)
            same = hi == ho
            sgn = sgn_same if same else -sgn_same
            val = p * f[..., 0, hi, :] + sgn * q * g[..., 0, hi, :]
            row.append(val * (zs if same else zd) * x2)
        rows.append(jnp.stack(row, -1))
    return jnp.stack(rows, -2)  # (..., L, 4, ncol)


def mie_table(
    lmax: int, x: ArrayLike, epsilon: ArrayLike, mu: ArrayLike, kappa: ArrayLike
) -> jnp.ndarray:
    """Mie coefficients of a multilayer chiral sphere, all degrees ``l <= lmax``.

    Port of ``treams.coeffs.mie`` (``coeffs.pyx:129-163``) in the helicity basis:
    the transfer matrices of all interfaces, from the core outwards, are chained with
    batched 2x2/4x4 products over the leading axes and ``l``.

    Args:
        lmax: Static maximal degree.
        x: Size parameters ``k0 r`` of the layers, ascending, ``(..., n)``.
        epsilon: Relative permittivities, inside to outside, ``(..., n + 1)``.
        mu: Relative permeabilities ``(..., n + 1)``.
        kappa: Chirality parameters ``(..., n + 1)``.

    Returns:
        Complex ``(..., lmax + 1, 2, 2)``: ``[l, scattered helicity, incident
        helicity]`` (helicity index 0 negative, 1 positive), as treams.
    """
    return _mie_table_jit(lmax, x, epsilon, mu, kappa, *_mie_cuts())


def _mie_cuts():
    """Branch cuts of ``sqrt(eps mu)`` and ``sqrt(mu / eps)`` (treaaams' config)."""
    return _config.BRANCH_CUT_SQRT_MIE_N, _config.BRANCH_CUT_SQRT_MIE_Z


def _mie_table_core(lmax, x, epsilon, mu, kappa, cut_n=-np.pi, cut_z=-np.pi):
    x, epsilon, mu, kappa = (jnp.asarray(v) for v in (x, epsilon, mu, kappa))
    dtype = jnp.result_type(x.dtype, epsilon.dtype, mu.dtype, kappa.dtype, complex)
    n = x.shape[-1]
    if epsilon.shape[-1] != n + 1 or mu.shape[-1] != n + 1 or kappa.shape[-1] != n + 1:
        raise ValueError("epsilon, mu and kappa need one entry more than x")
    batch = jnp.broadcast_shapes(
        x.shape[:-1], epsilon.shape[:-1], mu.shape[:-1], kappa.shape[:-1]
    )
    x = jnp.broadcast_to(x, batch + (n,)).astype(dtype)
    eps, mu, kap = (
        jnp.broadcast_to(v, batch + (n + 1,)).astype(dtype)
        for v in (epsilon, mu, kappa)
    )
    # treaaams: configurable cuts (``BRANCH_CUT_SQRT_MIE_N/Z``), complex size parameters
    nr = angled_sqrt(eps * mu, cut_n)
    z = angled_sqrt(mu / eps, cut_z)
    m = None
    for i in range(n):
        xi = x[..., i]
        k_in = jnp.stack([nr[..., i] - kap[..., i], nr[..., i] + kap[..., i]], -1)
        k_out = jnp.stack(
            [nr[..., i + 1] - kap[..., i + 1], nr[..., i + 1] + kap[..., i + 1]], -1
        )
        xn = xi[..., None, None] * jnp.stack([k_in, k_out], -2)  # (..., 2, 2)
        zz = jnp.stack([z[..., i], z[..., i + 1]], -1)
        t = _interface(lmax, xn, zz, innermost=(i == 0))
        m = t if m is None else t @ m
    a, b = m[..., :2, :], m[..., 2:, :]  # incident rows, scattered rows
    # res = b a^-1  (treams' explicit 2x2 inverse)
    det = a[..., 0, 0] * a[..., 1, 1] - a[..., 0, 1] * a[..., 1, 0]
    inv = (
        jnp.stack(
            [
                jnp.stack([a[..., 1, 1], -a[..., 0, 1]], -1),
                jnp.stack([-a[..., 1, 0], a[..., 0, 0]], -1),
            ],
            -2,
        )
        / det[..., None, None]
    )
    return b @ inv


def mie(
    l: ArrayLike,  # noqa: E741
    x: ArrayLike,
    epsilon: ArrayLike,
    mu: ArrayLike,
    kappa: ArrayLike,
) -> jnp.ndarray:
    """treams-compatible ``mie(l, x, epsilon, mu, kappa)`` (gufunc ``(),(a),(b)...``).

    Static integer degree(s) ``l`` broadcast with the leading axes of the other
    arguments; evaluated through :func:`mie_table`.

    Args:
        l: Static integer degree(s) ``l >= 0``.
        x: Size parameters ``(..., n)``.
        epsilon: Relative permittivities ``(..., n + 1)``.
        mu: Relative permeabilities ``(..., n + 1)``.
        kappa: Chirality parameters ``(..., n + 1)``.

    Returns:
        Complex ``(..., 2, 2)``.
    """
    l = np.asarray(l)  # noqa: E741
    if not np.all(l == np.round(l)) or np.any(l < 0):
        raise ValueError("l must be a non-negative integer")
    l = l.astype(np.int64)  # noqa: E741
    tab = _mie_table_jit(
        int(np.max(l)) if l.size else 0, x, epsilon, mu, kappa, *_mie_cuts()
    )
    shape = jnp.broadcast_shapes(l.shape, tab.shape[:-3])
    tab = jnp.broadcast_to(tab, shape + tab.shape[-3:])
    idx = np.broadcast_to(l, shape)[..., None, None, None]
    return take_static(tab, idx, axis=-3)[..., 0, :, :]


# one compiled program per (lmax, shapes) instead of op-by-op dispatch
_mie_table_jit = jax.jit(_mie_table_core, static_argnums=(0, 5, 6))


def fresnel(ks: ArrayLike, kzs: ArrayLike, zs: ArrayLike) -> jnp.ndarray:
    """Fresnel coefficients of a planar interface between two (chiral) media.

    Port of ``treams.coeffs.fresnel`` (``treams/coeffs.pyx:296-418``, ``_fresnel``),
    in the helicity basis: medium ``i`` (0 below, 1 above the interface) has the
    wave numbers ``ks[i, p]`` and z components ``kzs[i, p]`` for the two helicities
    ``p`` and the relative impedance ``zs[i]``.

    Args:
        ks: Wave numbers ``(..., 2, 2)`` (side, helicity), real or complex.
        kzs: z components of the wave vectors ``(..., 2, 2)``.
        zs: Relative impedances ``(..., 2)``.

    Returns:
        ``(..., 2, 2, 2, 2)``: ``[out side, in side, out helicity, in helicity]``, the
        transmission (``[i, i]``) and reflection (``[1 - i, i]``) coefficients for
        incidence from side ``i``, as treams. Leading axes (e.g. ``K``) broadcast.
    """
    ks, kzs, zs = jnp.asarray(ks), jnp.asarray(kzs), jnp.asarray(zs)
    dtype = jnp.result_type(ks.dtype, kzs.dtype, zs.dtype, float)
    ks, kzs, zs = ks.astype(dtype), kzs.astype(dtype), zs.astype(dtype)
    shape = jnp.broadcast_shapes(ks.shape[:-2], kzs.shape[:-2], zs.shape[:-1])
    k = jnp.broadcast_to(ks, shape + (2, 2))
    kz = jnp.broadcast_to(kzs, shape + (2, 2))
    z = jnp.broadcast_to(zs, shape + (2,))

    def K(i, p):  # noqa: N802
        return k[..., i, p]

    def KZ(i, p):  # noqa: N802
        return kz[..., i, p]

    def Z(i):  # noqa: N802
        return z[..., i]

    ap = [K(i, 0) * KZ(i, 1) + K(i, 1) * KZ(i, 0) for i in (0, 1)]
    am = [K(i, 0) * KZ(i, 1) - K(i, 1) * KZ(i, 0) for i in (0, 1)]
    bp = K(0, 1) * KZ(1, 1) + K(1, 1) * KZ(0, 1)
    cp = K(0, 0) * KZ(1, 0) + K(1, 0) * KZ(0, 0)
    zd = Z(0) - Z(1)
    zp = 4 * Z(0) * Z(1)
    pref = 1 / (zd * zd * ap[0] * ap[1] + zp * bp * cp)
    res = [[[[None] * 2 for _ in range(2)] for _ in range(2)] for _ in range(2)]
    for i in (0, 1):
        j = 1 - i
        t = Z(j) * 4 * pref
        res[i][i][0][0] = (Z(0) + Z(1)) * K(j, 0) * KZ(i, 0) * bp * t
        res[i][i][0][1] = (
            -(
                (Z(i) - Z(j))
                * K(j, 0)
                * KZ(i, 1)
                * (K(j, 1) * KZ(i, 0) - K(i, 0) * KZ(j, 1))
            )
            * t
        )
        res[i][i][1][0] = (
            -(
                (Z(i) - Z(j))
                * K(j, 1)
                * KZ(i, 0)
                * (K(j, 0) * KZ(i, 1) - K(i, 1) * KZ(j, 0))
            )
            * t
        )
        res[i][i][1][1] = (Z(0) + Z(1)) * K(j, 1) * KZ(i, 1) * cp * t
        res[j][i][0][0] = (
            -zd * zd * am[i] * ap[j]
            - zp * bp * (K(i, 0) * KZ(j, 0) - K(j, 0) * KZ(i, 0))
        ) * pref
        zz = 2 * (Z(j) * Z(j) - Z(i) * Z(i))
        res[j][i][0][1] = -(zz * K(i, 0) * KZ(i, 1) * ap[j]) * pref
        res[j][i][1][0] = -(zz * K(i, 1) * KZ(i, 0) * ap[j]) * pref
        res[j][i][1][1] = (
            zd * zd * am[i] * ap[j]
            - zp * cp * (K(i, 1) * KZ(j, 1) - K(j, 1) * KZ(i, 1))
        ) * pref
    return jnp.stack(
        [
            jnp.stack(
                [
                    jnp.stack([jnp.stack(res[a][b][c], -1) for c in (0, 1)], -2)
                    for b in (0, 1)
                ],
                -3,
            )
            for a in (0, 1)
        ],
        -4,
    )


def _fill_cyl(mmax, kz, ks, rho, z, innermost, cut=-np.pi):
    """Field matrix ``(..., M, 4, ncol)`` of one medium at radius ``rho``.

    Port of ``_fill_cyl``/``_fill_cyl_init`` (``coeffs.pyx:451-494``): rows are the
    tangential field components (``E_phi, E_z, Z H_phi, Z H_z`` up to treams'
    factors), columns the regular (and, unless ``innermost``, outgoing) cylindrical
    waves of helicity 0 and 1. ``ks (..., 2)``, ``kz``, ``rho``, ``z (...)``.
    """
    ms = np.arange(-mmax, mmax + 1)
    # treaaams: cut of k_rho along ``BRANCH_CUT_SQRT_MIE_N`` (treams: csqrt)
    krho = angled_sqrt(ks * ks - kz[..., None] ** 2 + 0j, cut)  # (..., 2)
    x = krho * rho[..., None]
    cols_j, cols_h = [], []
    for i in (0, 1):
        xi, ki, kr = x[..., i], ks[..., i, None], krho[..., i, None]
        sign = 1 - 2 * i
        for fn, dfn, cols in (
            (jv_table, jv_d_table, cols_j),
            (hankel1_table, hankel1_d_table, cols_h),
        ):  # noqa: E501
            f, df = fn(mmax, xi), dfn(mmax, xi)
            phi = -kr * f / ki
            zc = -kz[..., None] * ms * f / (ki * xi[..., None]) + df * sign
            pm = (2 * i - 1) / z[..., None]
            cols.append(jnp.stack([phi, zc, phi * pm, zc * pm], -1))  # (..., M, 4)
    cols = cols_j if innermost else cols_j + cols_h
    return jnp.stack(cols, -1)  # (..., M, 4, ncol)


def mie_cyl_table(
    mmax: int,
    kz: ArrayLike,
    k0: ArrayLike,
    radii: ArrayLike,
    epsilon: ArrayLike,
    mu: ArrayLike,
    kappa: ArrayLike,
) -> jnp.ndarray:
    """Mie coefficients of a multilayer chiral cylinder, all orders ``|m| <= mmax``.

    Port of ``treams.coeffs.mie_cyl`` (``coeffs.pyx:495-526``): the field matrices
    of the layers are matched at every interface (a batched 4x4 solve in place of
    ``zgesv``), from the core outwards, for all orders at once.

    Args:
        mmax: Static maximal order.
        kz: z component of the wave vector.
        k0: Vacuum wave number.
        radii: Radii of the layers, ascending, ``(..., n)``.
        epsilon: Relative permittivities, inside to outside, ``(..., n + 1)``.
        mu: Relative permeabilities ``(..., n + 1)``.
        kappa: Chirality parameters ``(..., n + 1)``.

    Returns:
        Complex ``(..., 2 mmax + 1, 2, 2)``: ``[m + mmax, scattered helicity,
        incident helicity]``, as treams.
    """
    return _mie_cyl_table_jit(
        mmax, kz, k0, radii, epsilon, mu, kappa, _config.BRANCH_CUT_SQRT_MIE_N
    )


def _mie_cyl_table_core(mmax, kz, k0, radii, epsilon, mu, kappa, cut=-np.pi):
    radii, epsilon, mu, kappa = (jnp.asarray(v) for v in (radii, epsilon, mu, kappa))
    kz, k0 = jnp.asarray(kz), jnp.asarray(k0)
    n = radii.shape[-1]
    if epsilon.shape[-1] != n + 1 or mu.shape[-1] != n + 1 or kappa.shape[-1] != n + 1:
        raise ValueError("epsilon, mu and kappa need one entry more than radii")
    batch = jnp.broadcast_shapes(
        kz.shape, k0.shape, radii.shape[:-1], epsilon.shape[:-1], mu.shape[:-1],
        kappa.shape[:-1],
    )  # fmt: skip
    dtype = complex
    kz = jnp.broadcast_to(kz, batch).astype(dtype)
    k0 = jnp.broadcast_to(k0, batch).astype(dtype)
    radii = jnp.broadcast_to(radii, batch + (n,)).astype(dtype)
    eps, mu, kap = (
        jnp.broadcast_to(v, batch + (n + 1,)).astype(dtype)
        for v in (epsilon, mu, kappa)
    )
    nr = jnp.sqrt(eps * mu)
    ks = k0[..., None, None] * jnp.stack([nr - kap, nr + kap], -1)  # (..., n+1, 2)
    zs = jnp.sqrt(mu / eps)
    res = _fill_cyl(mmax, kz, ks[..., 0, :], radii[..., 0], zs[..., 0], True, cut)
    for i in range(n):
        if i:
            inner = _fill_cyl(
                mmax, kz, ks[..., i, :], radii[..., i], zs[..., i], False, cut
            )
            res = inner @ res
        outer = _fill_cyl(
            mmax, kz, ks[..., i + 1, :], radii[..., i], zs[..., i + 1], False, cut
        )
        res = jnp.linalg.solve(outer, res)
    a, b = res[..., :2, :], res[..., 2:, :]
    det = a[..., 0, 0] * a[..., 1, 1] - a[..., 0, 1] * a[..., 1, 0]
    inv = (
        jnp.stack(
            [
                jnp.stack([a[..., 1, 1], -a[..., 0, 1]], -1),
                jnp.stack([-a[..., 1, 0], a[..., 0, 0]], -1),
            ],
            -2,
        )
        / det[..., None, None]
    )
    return b @ inv


# one compiled program per (lmax, shapes) instead of op-by-op dispatch
_mie_cyl_table_jit = jax.jit(_mie_cyl_table_core, static_argnums=(0, 7))


def mie_cyl(
    kz: ArrayLike,
    m: ArrayLike,
    k0: ArrayLike,
    radii: ArrayLike,
    epsilon: ArrayLike,
    mu: ArrayLike,
    kappa: ArrayLike,
) -> jnp.ndarray:
    """treams-compatible ``mie_cyl(kz, m, k0, radii, epsilon, mu, kappa)``.

    Static integer order(s) ``m`` broadcast with the other (leading) axes; evaluated
    through :func:`mie_cyl_table`.

    Args:
        kz: z component of the wave vector.
        m: Static integer order(s).
        k0: Vacuum wave number.
        radii: Radii ``(..., n)``.
        epsilon: Relative permittivities ``(..., n + 1)``.
        mu: Relative permeabilities ``(..., n + 1)``.
        kappa: Chirality parameters ``(..., n + 1)``.

    Returns:
        Complex ``(..., 2, 2)``.
    """
    m = np.asarray(m)
    if not np.all(m == np.round(m)):
        raise ValueError("m must be integer")
    m = m.astype(np.int64)
    mmax = int(np.max(np.abs(m))) if m.size else 0
    tab = _mie_cyl_table_jit(
        mmax, kz, k0, radii, epsilon, mu, kappa, _config.BRANCH_CUT_SQRT_MIE_N
    )
    shape = jnp.broadcast_shapes(m.shape, tab.shape[:-3])
    tab = jnp.broadcast_to(tab, shape + tab.shape[-3:])
    idx = np.broadcast_to(m + mmax, shape)[..., None, None, None]
    return take_static(tab, idx, axis=-3)[..., 0, :, :]
