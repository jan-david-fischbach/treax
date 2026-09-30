"""Cylindrical-wave kernels (port of treams/cw.pyx). Issue #46 [5.3].

``translate``, ``rotate``, ``to_sw``, ``periodic_to_pw`` with treams' elementwise
signatures (``kz`` values and polarizations broadcast, for example with a leading
``K`` axis; the orders ``m``, ``mu`` and degrees ``l`` are static integers), and
``translate_periodic`` (lattice sums of cylindrical waves over static mode sets).
"""

import math

import numpy as np
from jax import numpy as jnp
from jax.typing import ArrayLike

from treax import _config, lattice
from treax import special as sp

__all__ = ["periodic_to_pw", "rotate", "to_sw", "translate", "translate_periodic"]


def translate(
    kz: ArrayLike,
    mu: ArrayLike,
    pol: ArrayLike,
    qz: ArrayLike,
    m: ArrayLike,
    qol: ArrayLike,
    krr: ArrayLike,
    phi: ArrayLike,
    z: ArrayLike,
    singular: bool = True,
) -> jnp.ndarray:
    """Translation coefficient of cylindrical waves.

    Port of ``treams.cw.translate`` (``cw.pyx:39-56, 197``): ``tl_vcw`` (singular) or
    ``tl_vcw_r`` (regular) for equal polarizations, 0 otherwise; singular waves give
    0 at ``|krr| < 1e-16`` and ``|z| < 1e-16``, as treams.

    Args:
        kz: z component of the destination modes.
        mu: Static order(s) of the destination modes.
        pol: Polarization(s) of the destination modes (0 or 1).
        qz: z component of the source modes.
        m: Static order(s) of the source modes.
        qol: Polarization(s) of the source modes.
        krr: Radial distance times the radial wave number.
        phi: Azimuth of the translation.
        z: z component of the translation.
        singular: Static; singular (True) or regular (False) waves.

    Returns:
        Complex array with the broadcast shape of all arguments.
    """
    krr, z = jnp.asarray(krr), jnp.asarray(z)
    same = jnp.asarray(pol) == jnp.asarray(qol)
    if singular:
        small = (jnp.abs(krr) < 1e-16) & (jnp.abs(z) < 1e-16)
        val = sp.tl_vcw(kz, mu, qz, m, jnp.where(small, 1.0, krr), phi, z)
        return jnp.where(same & ~small, val, 0j)
    return jnp.where(same, sp.tl_vcw_r(kz, mu, qz, m, krr, phi, z), 0j)


def rotate(
    kz: ArrayLike,
    mu: ArrayLike,
    pol: ArrayLike,
    qz: ArrayLike,
    m: ArrayLike,
    qol: ArrayLike,
    phi: ArrayLike,
) -> jnp.ndarray:
    """Rotation coefficient of cylindrical waves about the z axis.

    Port of ``treams.cw.rotate`` (``cw.pyx:229-240``): ``exp(-i m phi)`` for equal
    ``kz``, orders and polarizations, 0 otherwise (treams' condition
    ``pol == 0 or qol == 1`` is always true for equal valid polarizations, D2).

    Args:
        kz: z component of the destination modes.
        mu: Order(s) of the destination modes.
        pol: Polarization(s) of the destination modes.
        qz: z component of the source modes.
        m: Order(s) of the source modes.
        qol: Polarization(s) of the source modes.
        phi: Rotation angle.

    Returns:
        Complex array with the broadcast shape of all arguments.
    """
    kz, qz, mu, m = (jnp.asarray(v) for v in (kz, qz, mu, m))
    same = (kz == qz) & (m == mu) & (jnp.asarray(pol) == jnp.asarray(qol))
    return jnp.where(same, jnp.exp(-1j * m * jnp.asarray(phi)), 0j)


def periodic_to_pw(
    kx: ArrayLike,
    ky: ArrayLike,
    kzpw: ArrayLike,
    polpw: ArrayLike,
    kzcw: ArrayLike,
    m: ArrayLike,
    polcw: ArrayLike,
    a: ArrayLike,
) -> jnp.ndarray:
    """Coefficient of a 1d periodic array of cylindrical waves as plane waves.

    Port of ``treams.cw.periodic_to_pw`` (``cw.pyx:318-335``):
    ``2 ((-i kx + ky) / k_rho)^m / (|a| ky)`` (``(-i)^m`` for ``k_rho = 0``) for equal
    polarizations and ``kz``, 0 otherwise. As treams, ``ky = 0`` is replaced by
    ``1e-20 + 1e-20 i`` and ``ky`` is taken with ``Im ky >= 0`` (``Re ky > 0`` if
    real).

    Args:
        kx: x component of the plane wave.
        ky: y component of the plane wave (real or complex).
        kzpw: z component of the plane wave.
        polpw: Polarization of the plane wave.
        kzcw: z component of the cylindrical waves.
        m: Static order(s).
        polcw: Polarization of the cylindrical waves.
        a: Lattice constant.

    Returns:
        Complex array with the broadcast shape of all arguments.
    """
    m = np.asarray(m)
    kx = jnp.asarray(kx)
    ky = jnp.asarray(ky).astype(complex)
    krho = jnp.sqrt(kx * kx + ky * ky)
    kys = jnp.where(ky == 0, 1e-20 + 1e-20j, ky)
    flip = (jnp.imag(kys) < 0) | ((jnp.imag(kys) == 0) & (jnp.real(kys) < 0))
    kys = jnp.where(flip, -kys, kys)
    zero = krho == 0
    phase = jnp.where(
        zero, (-1j) ** m, ((-1j * kx + ky) / jnp.where(zero, 1, krho)) ** m
    )
    val = 2 * phase / (jnp.abs(jnp.asarray(a)) * kys)
    same = (jnp.asarray(polcw) == jnp.asarray(polpw)) & (
        jnp.asarray(kzcw) == jnp.asarray(kzpw)
    )
    return jnp.where(same, val, 0j)


def _half_lgamma_ratio(l, m):  # noqa: E741
    if abs(m) > l:
        return np.nan
    return 0.5 * (math.lgamma(l - m + 1) - math.lgamma(l + m + 1))


def to_sw(
    l: ArrayLike,  # noqa: E741
    m: ArrayLike,
    polsw: ArrayLike,
    kz: ArrayLike,
    mu: ArrayLike,
    polcw: ArrayLike,
    k: ArrayLike,
    poltype: str | None = None,
) -> jnp.ndarray:
    """Coefficient of the expansion of a cylindrical wave in spherical waves.

    Port of ``treams.cw.to_sw`` (``cw.pyx:470-510, 588``): for ``m == mu``
    ``i^(l-m) sqrt(4 pi (2l+1) / (l (l+1))) sqrt((l-m)!/(l+m)!)`` times
    ``tau + (2 pol - 1) pi`` (helicity, equal polarizations) or ``tau`` / ``pi``
    (parity, equal / opposite polarizations) at ``cos theta = kz / k``; 0 otherwise.

    Args:
        l: Static degree(s) of the spherical waves.
        m: Static order(s) of the spherical waves.
        polsw: Polarization of the spherical waves.
        kz: z component of the cylindrical waves.
        mu: Static order(s) of the cylindrical waves.
        polcw: Polarization of the cylindrical waves.
        k: Wave number.
        poltype: ``"helicity"`` or ``"parity"``; default ``treax._config.POLTYPE``.

    Returns:
        Complex array with the broadcast shape of all arguments.
    """
    poltype = _config.POLTYPE if poltype is None else poltype
    if poltype not in ("helicity", "parity"):
        raise ValueError(f"invalid poltype '{poltype}'")
    l, m, mu = (np.asarray(v).astype(np.int64) for v in (l, m, mu))  # noqa: E741
    costheta = jnp.asarray(kz) / jnp.asarray(k)
    costheta = costheta.astype(jnp.result_type(costheta.dtype, complex))
    lmax = int(max(np.max(l), np.max(np.abs(m)), 1))
    shape = jnp.broadcast_shapes(l.shape, m.shape, costheta.shape)
    idx = np.broadcast_to(
        np.clip(l, 0, lmax) * (2 * lmax + 1) + np.clip(m, -lmax, lmax) + lmax, shape
    )  # noqa: E501

    def gather(t):
        flat = t.reshape(t.shape[:-2] + (-1,))
        flat = jnp.broadcast_to(flat, shape + flat.shape[-1:])
        return jnp.take_along_axis(flat, jnp.asarray(idx)[..., None], -1)[..., 0]

    tau = gather(sp.tau_fun_table(lmax, costheta))
    pi = gather(sp.pi_fun_table(lmax, costheta))
    with np.errstate(all="ignore"):
        lf = l.astype(float)
        pref = (
            (1j ** (l - m))
            * np.sqrt(4 * np.pi * (2 * lf + 1) / (lf * (lf + 1)))
            * np.exp(np.vectorize(_half_lgamma_ratio)(l, m))
        )
    same = jnp.asarray(polsw) == jnp.asarray(polcw)
    if poltype == "helicity":
        val = jnp.where(same, pref * (tau + (2 * jnp.asarray(polsw) - 1) * pi), 0j)
    else:
        val = pref * jnp.where(same, tau, pi)
    return jnp.where(m == mu, val, 0j)


def translate_periodic(ks, kpar, a, rs, out, in_=None, rsin=None, eta=0) -> jnp.ndarray:
    """Translation of cylindrical waves in a 1d or 2d periodic arrangement.

    Port of ``treams.cw.translate_periodic`` (``cw.pyx:622-696``): the lattice sums
    ``lsumcw1d_shift`` (1d, ``kpar`` scalar) or ``lsumcw2d`` (2d) of the mode
    difference ``m_in - m_out`` at ``k_rho = sqrt(k^2 - kz^2)`` (``Im k_rho >= 0``)
    for pairs with equal ``kz`` and polarization, times ``exp(-i kz dz)``.

    Args:
        ks: Wave number, or one per polarization ``(2,)``.
        kpar: Bloch wave number (1d) or vector ``(2,)`` (2d).
        a: Lattice constant (1d) or lattice vectors ``(2, 2)`` (2d).
        rs: Positions ``(n_pos, 3)`` of the destination modes' origins.
        out: Static destination modes ``([pos,] kz, m, pol)``.
        in_: Static source modes (default ``out``).
        rsin: Positions of the source modes' origins (default ``rs``).
        eta: Ewald parameter (0: automatic).

    Returns:
        Complex ``(n_out, n_in)``.
    """
    in_ = out if in_ is None else in_
    out = tuple(np.asarray(o) for o in out)
    in_ = tuple(np.asarray(i) for i in in_)
    for name, modes in (("output", out), ("input", in_)):
        if len(modes) not in (3, 4):
            raise ValueError(
                f"invalid length of {name} modes {len(modes)}, must be 3 or 4"
            )
    if len(out) == 3:
        out = (np.zeros_like(out[0], int), *out)
    if len(in_) == 3:
        in_ = (np.zeros_like(in_[0], int), *in_)
    rsin = rs if rsin is None else rsin
    modes = -out[2][:, None] + in_[2]
    ks = jnp.reshape(jnp.asarray(ks), (-1,))
    kin = ks[in_[3]] if ks.shape[0] == 2 else jnp.broadcast_to(ks[0], in_[3].shape)
    krhos = jnp.sqrt((kin * kin - out[1][:, None] * in_[1]).astype(complex))
    krhos = jnp.where(jnp.imag(krhos) < 0, -krhos, krhos)
    compute = (out[1][:, None] == in_[1]) & (out[3][:, None] == in_[3])
    rs = jnp.atleast_2d(jnp.asarray(rs, float))
    rsin = jnp.atleast_2d(jnp.asarray(rsin, float))
    rsdiff = -rs[out[0], None, :] + rsin[in_[0], :]  # (n_out, n_in, 3)
    kpar = np.asarray(kpar)
    ci = np.nonzero(compute)
    if kpar.ndim == 0 or kpar.shape[-1] == 1:
        dlms = lattice.lsumcw1d_shift(
            modes[ci], krhos[ci], float(np.ravel(kpar)[0]), a, rsdiff[ci][:, :2], eta
        )
    else:
        dlms = lattice.lsumcw2d(modes[ci], krhos[ci], kpar, a, rsdiff[ci][:, :2], eta)
    res = jnp.zeros(compute.shape, complex).at[ci].set(dlms)
    return res * jnp.exp(-1j * in_[1] * rsdiff[:, :, 2])
