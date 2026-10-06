"""Cylindrical-wave kernels (port of treams/cw.pyx). Issue #46 [5.3].

``translate``, ``rotate``, ``to_sw``, ``periodic_to_pw`` with treams' elementwise
signatures (``kz`` values and polarizations broadcast, for example with a leading
``K`` axis; the orders ``m``, ``mu`` and degrees ``l`` are static integers), and
``translate_periodic`` (lattice sums of cylindrical waves over static mode sets).
"""

import math

import jax
import numpy as np
from jax import numpy as jnp
from jax.typing import ArrayLike

from treax import _config, lattice
from treax import special as sp
from treax.special._gather import take_static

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
    direction: int | None = None,
) -> jnp.ndarray:
    """Coefficient of a 1d periodic array of cylindrical waves as plane waves.

    Port of ``treams.cw.periodic_to_pw`` (``cw.pyx:318-335``):
    ``2 ((-i kx + ky) / k_rho)^m / (|a| ky)`` (``(-i)^m`` for ``k_rho = 0``) for equal
    polarizations and ``kz``, 0 otherwise. As treams, ``ky = 0`` is replaced by
    ``1e-20 + 1e-20 i``. In the denominator ``ky`` is taken with ``Im ky >= 0``
    (``Re ky > 0`` if real), as treams, or, with ``direction`` given, as
    ``direction * ky``: treaaams drops that flip (``030-cw-kys-noflip``) so that the
    coefficients continue analytically to complex frequencies; the direction (1 for up,
    -1 for down going plane waves, as treaaams' ``sw.periodic_to_pw``) keeps treams'
    values on the real axis (D45).

    Args:
        kx: x component of the plane wave.
        ky: y component of the plane wave (real or complex).
        kzpw: z component of the plane wave.
        polpw: Polarization of the plane wave.
        kzcw: z component of the cylindrical waves.
        m: Static order(s).
        polcw: Polarization of the cylindrical waves.
        a: Lattice constant.
        direction: ``None`` (treams' flip), 1 (up) or -1 (down).

    Returns:
        Complex array with the broadcast shape of all arguments.
    """
    m = np.asarray(m)
    kx = jnp.asarray(kx)
    ky = jnp.asarray(ky).astype(complex)
    krho = jnp.sqrt(kx * kx + ky * ky)
    if direction is None:
        kys = jnp.where(ky == 0, 1e-20 + 1e-20j, ky)
        flip = (jnp.imag(kys) < 0) | ((jnp.imag(kys) == 0) & (jnp.real(kys) < 0))
        kys = jnp.where(flip, -kys, kys)
    else:
        kys = jnp.where(ky == 0, 1e-20 + 1e-20j, ky * direction)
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
        return take_static(flat, np.asarray(idx)[..., None], -1)[..., 0]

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


def _host_or_traced(x):
    """Host NumPy for concrete mode columns, else the (traced) JAX array."""
    try:
        return np.asarray(x)
    except (jax.errors.TracerArrayConversionError, jax.errors.ConcretizationTypeError):
        return jnp.asarray(x)


def _modes4(modes, name):
    modes = tuple(_host_or_traced(v) for v in modes)
    if len(modes) not in (3, 4):
        raise ValueError(f"invalid length of {name} modes {len(modes)}, must be 3 or 4")
    if len(modes) == 3:
        modes = (np.zeros(np.shape(modes[1])[-1:], int), *modes)
    return modes


def translate_periodic(
    ks, kpar, a, rs, out, in_=None, rsin=None, eta=0, *, nshells=None
) -> jnp.ndarray:
    """Translation of cylindrical waves in a 1d or 2d periodic arrangement.

    Port of ``treams.cw.translate_periodic`` (``cw.pyx:622-696``): the lattice sums
    ``lsumcw1d_shift`` (1d, ``kpar`` scalar) or ``lsumcw2d`` (2d) of the mode
    difference ``m_in - m_out`` at ``k_rho = sqrt(k^2 - kz^2)`` (``Im k_rho >= 0``)
    for pairs with equal ``kz`` and polarization, times ``exp(-i kz dz)``.

    Args:
        ks: Wave number, or one per polarization ``(2,)``; a ``(K, 1)`` or
            ``(K, 2)`` array evaluates all wave numbers in one call.
        kpar: Bloch wave number (1d) or vector ``(2,)`` (2d); with batched ``ks``
            also one per wave number, ``(K,)`` or ``(K, 2)``.
        a: Lattice constant (1d) or lattice vectors ``(2, 2)`` (2d).
        rs: Positions ``(n_pos, 3)`` of the destination modes' origins.
        out: Destination modes ``([pos,] kz, m, pol)``; ``pos``, ``m``, ``pol``
            static, ``kz`` static or a (traced) array ``(N,)`` or ``(K, N)``.
        in_: Source modes (default ``out``).
        rsin: Positions of the source modes' origins (default ``rs``).
        eta: Ewald parameter (0: automatic).
        nshells: Static shell counts ``(n_real, n_rec)`` (or one for both) of the
            lattice sums; None: host pre-pass, or treams' cap for traced inputs (see
            :func:`treax.lattice.estimate_nshells`).

    ``kpar``, ``a``, the origins and ``kz`` may be traced. Concrete ``kz`` select the
    pairs with equal ``kz`` on the host and evaluate one lattice sum per distinct
    ``(kz, pol, origins)``; traced (or K-dependent) ``kz`` evaluate one per source
    mode and origin of the destination and mask the pairs with unequal ``kz``.

    Returns:
        Complex ``(n_out, n_in)``.
    """
    in_ = out if in_ is None else in_
    out, in_ = _modes4(out, "output"), _modes4(in_, "input")
    host_kz = all(isinstance(m[1], np.ndarray) and m[1].ndim == 1 for m in (out, in_))
    rsin = rs if rsin is None else rsin
    modes = -out[2][:, None] + in_[2]
    ks = jnp.asarray(ks)
    batched = ks.ndim == 2  # (K, 1|2): one lattice sum call for all wave numbers
    ks = ks if batched else jnp.reshape(ks, (1, -1))
    if ks.shape[-1] == 2:
        kin = ks[:, in_[3]]
    else:
        kin = jnp.broadcast_to(ks[:, :1], (ks.shape[0], in_[3].size))
    rs = jnp.atleast_2d(jnp.asarray(rs, float))
    rsin = jnp.atleast_2d(jnp.asarray(rsin, float))
    rsdiff = -rs[out[0], None, :] + rsin[in_[0], :]  # (n_out, n_in, 3)
    kpar = jnp.asarray(kpar, float)  # may be traced (#131)
    one_d = np.ndim(a) == 0
    if kpar.ndim > (0 if one_d else 1):  # one kpar per wave number
        kpar = kpar.reshape(kpar.shape[:1] + (1,) + kpar.shape[1:])
    samepol = out[3][:, None] == in_[3]
    if host_kz:
        compute = (out[1][:, None] == in_[1]) & samepol
        ci = np.nonzero(compute)
        krhos = jnp.sqrt((kin[:, ci[1]] ** 2 - in_[1][ci[1]] ** 2).astype(complex))
        # the sums depend on the pair only through (k_rho, shift): evaluate the order
        # table once per group (kz, pol, origins) and gather the order differences
        keys = np.stack(
            [in_[1][ci[1]], in_[3][ci[1]], out[0][ci[0]], in_[0][ci[1]]], -1
        )
    else:
        ci = np.nonzero(samepol)
        kz_in = jnp.atleast_2d(in_[1])  # (1 | K, n_in)
        krhos = jnp.sqrt((kin**2 - kz_in**2).astype(complex))[:, ci[1]]
        # kz unknown on the host: one group per source mode and destination origin
        keys = np.stack([ci[1], out[0][ci[0]]], -1)
    krhos = jnp.where(jnp.imag(krhos) < 0, -krhos, krhos)  # (K, npairs)
    _, first, group = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    kr = krhos[:, first]  # (K, G)
    shift = rsdiff[ci[0][first], ci[1][first], :2]  # (G, 2)
    diffs = modes[ci]
    lmax = lattice._lsum._lmax_bucket(int(np.abs(diffs).max()) if diffs.size else 0)
    if one_d:
        table = lattice.lsumcw1d_shift_table(
            lmax, kr, kpar, a, shift, eta, nshells=nshells
        )
    else:
        table = lattice.lsumcw2d_table(lmax, kr, kpar, a, shift, eta, nshells=nshells)
    dlms = table[:, group.ravel(), diffs + lmax]  # (K, npairs)
    if not host_kz:
        kz_out = jnp.atleast_2d(out[1])
        dlms = jnp.where(kz_out[:, ci[0]] == kz_in[:, ci[1]], dlms, 0)
    nk = max(ks.shape[0], dlms.shape[0])
    res = (
        jnp.zeros((nk, *samepol.shape), complex)
        .at[(slice(None), *ci)]
        .set(jnp.broadcast_to(dlms, (nk, dlms.shape[1])))
    )
    res = res * jnp.exp(-1j * jnp.atleast_2d(in_[1])[:, None, :] * rsdiff[:, :, 2])
    return res if batched else res[0]
