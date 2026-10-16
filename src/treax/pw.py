"""Plane-wave kernels (port of treams/pw.pyx). Issue #47 [5.4].

``translate``, ``to_sw``, ``to_cw`` and ``permute_xyz`` with treams' signatures. The
wave vector components and polarizations are arrays that broadcast (for example
with a leading ``K`` axis); the multipole degrees and orders ``l``, ``m`` of
``to_sw``/``to_cw`` are static integers (host values). treams' special cases (such
as ``k_xy = 0``) are selected per element with ``where``.
"""

import math

import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from treax import _config
from treax.special import pi_fun_table, tau_fun_table
from treax.special._legendre import _pi_tau_fun_tables

__all__ = ["permute_xyz", "to_cw", "to_sw", "translate"]


def _cx(*xs):
    dtype = jnp.result_type(*[jnp.asarray(x).dtype for x in xs], float)
    return [jnp.asarray(x).astype(dtype) for x in xs]


def _sqrt(x):
    """Treams' ``sqrt`` for ``number_t``: real for real input, principal otherwise."""
    return jnp.sqrt(x)


def _safe_div(num, den):
    zero = den == 0
    return jnp.where(zero, 0, num / jnp.where(zero, 1, den)), zero


def _poltype(poltype):
    poltype = _config.POLTYPE if poltype is None else poltype
    if poltype not in ("helicity", "parity"):
        raise ValueError(f"invalid poltype '{poltype}'")
    return poltype


def translate(kx, ky, kz, x, y, z) -> jnp.ndarray:
    """Plane-wave translation ``exp(i (kx x + ky y + kz z))``.

    Port of ``treams.pw.translate`` (``pw.pyx:42``); all arguments broadcast.
    """
    kx, ky, kz, x, y, z = (jnp.asarray(v) for v in (kx, ky, kz, x, y, z))
    return jnp.exp(1j * (kx * x + ky * y + kz * z))


def _static_int(v, name):
    v = np.asarray(v)
    if not np.all(v == np.round(v)):
        raise ValueError(f"{name} must be integer")
    return v.astype(np.int64)


def _half_lgamma_ratio(l, m):  # noqa: E741
    """``log sqrt((l - m)! / (l + m)!)``; NaN for ``|m| > l`` (treams' NaN there)."""
    if abs(m) > l:
        return np.nan
    return 0.5 * (math.lgamma(l - m + 1) - math.lgamma(l + m + 1))


def to_sw(
    l: ArrayLike,  # noqa: E741
    m: ArrayLike,
    polsw: ArrayLike,
    kx: ArrayLike,
    ky: ArrayLike,
    kz: ArrayLike,
    polpw: ArrayLike,
    poltype: str | None = None,
) -> jnp.ndarray:
    """Coefficient of the expansion of a plane wave in regular spherical waves.

    Port of ``treams.pw.to_sw`` (``pw.pyx:60-100, 218``): for helicity
    ``2 sqrt(pi (2l+1) / (l (l+1))) sqrt((l-m)!/(l+m)!) i^l e^{-i m phi}
    (tau_lm + (2 pol - 1) pi_lm)(cos theta)`` if the polarizations agree, 0
    otherwise; for parity ``tau_lm`` (same polarization) or ``pi_lm`` (opposite).
    ``e^{-i m phi} = ((kx - i ky) / k_xy)^m``, 1 for ``k_xy = 0``.

    Args:
        l: Static integer degree(s), ``l >= 1``.
        m: Static integer order(s).
        polsw: Polarization of the spherical wave (0 or 1).
        kx: x component of the wave vector, real or complex.
        ky: y component of the wave vector.
        kz: z component of the wave vector.
        polpw: Polarization of the plane wave (0 or 1).
        poltype: ``"helicity"`` or ``"parity"``; default ``treax._config.POLTYPE``.

    Returns:
        Complex array with the broadcast shape of all arguments; NaN for ``|m| > l``
        (as treams).
    """
    poltype = _poltype(poltype)
    l = _static_int(l, "l")  # noqa: E741
    m = _static_int(m, "m")
    kx, ky, kz = _cx(kx, ky, kz)
    polsw, polpw = jnp.asarray(polsw), jnp.asarray(polpw)
    kxy = _sqrt(kx * kx + ky * ky)
    k = _sqrt(kx * kx + ky * ky + kz * kz)
    phase, zero_xy = _safe_div(kx - 1j * ky, kxy)
    costheta = kz / k
    sintheta = kxy / k
    if not jnp.issubdtype(costheta.dtype, jnp.complexfloating):
        # |kz / k| <= 1 exactly, but XLA may evaluate it as kz * rsqrt(k^2) and land
        # 1 ulp outside, where the real Legendre tables return NaN (#147)
        costheta = jnp.clip(costheta, -1, 1)
    lmax = int(max(np.max(np.abs(l)), np.max(np.abs(m)), 1))
    if jnp.issubdtype(costheta.dtype, jnp.complexfloating):
        tau = tau_fun_table(lmax, costheta)
        pi = pi_fun_table(lmax, costheta)
    else:
        pi, tau = _pi_tau_fun_tables(lmax, costheta, sintheta)
    shape = jnp.broadcast_shapes(l.shape, m.shape, costheta.shape)
    lc, mc = np.clip(l, 0, lmax), np.clip(m, -lmax, lmax)
    idx = np.broadcast_to(lc * (2 * lmax + 1) + mc + lmax, shape)

    def gather(t):
        flat = t.reshape(t.shape[:-2] + (-1,))
        flat = jnp.broadcast_to(flat, shape + flat.shape[-1:])
        return jnp.take_along_axis(flat, jnp.asarray(idx)[..., None], -1)[..., 0]

    tau, pi = gather(tau), gather(pi)
    with np.errstate(all="ignore"):
        lf, mf = l.astype(float), m.astype(float)
        norm = 2 * np.sqrt(np.pi * (2 * lf + 1) / (lf * (lf + 1)))
        lg = np.vectorize(_half_lgamma_ratio)(lf, mf)
        pref = norm * np.exp(lg) * (1j**l)
    pref = pref * jnp.where(zero_xy, 1.0, phase) ** m
    if poltype == "helicity":
        out = pref * (tau + (2 * polpw - 1) * pi)
        return jnp.where(polsw == polpw, out, 0)
    return pref * jnp.where(polsw == polpw, tau, pi)


def to_cw(
    kzcw: ArrayLike,
    m: ArrayLike,
    polcw: ArrayLike,
    kx: ArrayLike,
    ky: ArrayLike,
    kzpw: ArrayLike,
    polpw: ArrayLike,
) -> jnp.ndarray:
    """Coefficient of the expansion of a plane wave in regular cylindrical waves.

    Port of ``treams.pw.to_cw`` (``pw.pyx:252-265``): ``((i kx + ky) / k_rho)^m``
    (``i^m`` for ``k_rho = 0``, 1 for ``m = 0``) if the polarizations and ``kz`` agree,
    0 otherwise.

    Args:
        kzcw: z component of the cylindrical wave.
        m: Static integer order(s).
        polcw: Polarization of the cylindrical wave (0 or 1).
        kx: x component of the plane wave.
        ky: y component of the plane wave (may be complex).
        kzpw: z component of the plane wave.
        polpw: Polarization of the plane wave (0 or 1).

    Returns:
        Complex array with the broadcast shape of all arguments.
    """
    m = _static_int(m, "m")
    kx, ky = _cx(kx, ky)
    krho = _sqrt(kx * kx + ky * ky)
    phase, zero = _safe_div(1j * kx + ky, krho)
    val = jnp.where(zero, 1j**m, phase**m)
    val = jnp.where(m == 0, 1.0 + 0j, val)
    same = (jnp.asarray(polcw) == jnp.asarray(polpw)) & (
        jnp.asarray(kzcw) == jnp.asarray(kzpw)
    )
    return jnp.where(same, val, 0j)


def _rot(ka, kb, kc, polout, polin, helicity, sign):
    """Common form of the four permutation kernels (``pw.pyx:392-452``).

    With ``kab = sqrt(ka^2 + kb^2)`` and ``kac = sqrt(ka^2 + kc^2)``: diagonal
    ``-kb kc / (kab kac)``, off-diagonal ``sign i k ka / (kab kac)`` (parity), or the
    helicity combination; the ``kab = 0`` and ``kac = 0`` limits as treams.
    """
    kab = _sqrt(ka * ka + kb * kb)
    kac = _sqrt(ka * ka + kc * kc)
    k = _sqrt(ka * ka + kb * kb + kc * kc)
    den = kab * kac
    z_ab, z_ac = kab == 0, kac == 0
    safe = jnp.where(den == 0, 1, den)
    same = polout == polin
    pm = 2 * polin - 1
    lim_ac = jnp.where(jnp.real(kb) > 0, -1.0 + 0j, 1.0 + 0j)
    if helicity:
        val = (-kb * kc + sign * pm * 1j * k * ka) / safe
        val = jnp.where(z_ac, lim_ac, val)
        val = jnp.where(z_ab, sign * pm * 1j + 0 * val, val)
        return jnp.where(same, val, 0j)
    diag = jnp.where(z_ac, lim_ac, -kb * kc / safe)
    off = jnp.where(z_ac, 0j, sign * 1j * k * ka / safe)
    val = jnp.where(same, diag, off)
    return jnp.where(z_ab, jnp.where(same, 0j, sign * 1j + 0j), val)


def permute_xyz(
    kx: ArrayLike,
    ky: ArrayLike,
    kz: ArrayLike,
    p: ArrayLike,
    q: ArrayLike,
    poltype: str | None = None,
    inverse: bool = False,
) -> jnp.ndarray:
    """Change of the plane-wave polarization basis under a cyclic axis permutation.

    Port of ``treams.pw.permute_xyz`` (``pw.pyx:392-452, 586``): ``xyz -> yzx``, or
    ``xyz -> zxy`` for ``inverse=True``, between polarizations ``p`` (out) and ``q``
    (in) in the helicity or parity basis.

    Args:
        kx: x component of the wave vector (real or complex).
        ky: y component of the wave vector.
        kz: z component of the wave vector.
        p: Polarization of the result (0 or 1), broadcasts with the others.
        q: Polarization of the input (0 or 1).
        poltype: ``"helicity"`` or ``"parity"``; default ``treax._config.POLTYPE``.
        inverse: Static; the inverse permutation.

    Returns:
        Complex array with the broadcast shape of all arguments.
    """
    helicity = _poltype(poltype) == "helicity"
    kx, ky, kz = _cx(kx, ky, kz)
    p, q = jnp.asarray(p), jnp.asarray(q)
    if inverse:  # xyz -> zxy
        return _rot_zxy(kx, ky, kz, p, q, helicity)
    # xyz -> yzx: kab = kxy, kac = kxz; diag -ky kz, off -i k kx
    return _rot(kx, ky, kz, p, q, helicity, -1)


def _rot_zxy(kx, ky, kz, polout, polin, helicity):
    """``_cxyz_to_zxy_{h,p}`` (``pw.pyx:392-421``): kyz, kxy in place of kxy, kxz."""
    kyz = _sqrt(ky * ky + kz * kz)
    kxy = _sqrt(kx * kx + ky * ky)
    k = _sqrt(kx * kx + ky * ky + kz * kz)
    den = kxy * kyz
    safe = jnp.where(den == 0, 1, den)
    same = polout == polin
    pm = 2 * polin - 1
    lim_xy = jnp.where(jnp.real(kz) > 0, -1.0 + 0j, 1.0 + 0j)
    if helicity:
        val = (-kx * kz + pm * 1j * k * ky) / safe
        val = jnp.where(kxy == 0, lim_xy, val)
        val = jnp.where(kyz == 0, pm * 1j + 0 * val, val)
        return jnp.where(same, val, 0j)
    diag = jnp.where(kxy == 0, lim_xy, -kx * kz / safe)
    off = jnp.where(kxy == 0, 0j, 1j * k * ky / safe)
    val = jnp.where(same, diag, off)
    return jnp.where(kyz == 0, jnp.where(same, 0j, 1j + 0j), val)
