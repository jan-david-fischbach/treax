"""Vector spherical harmonics and vector spherical, cylindrical and plane waves.

Issues #30 [3.1], #31 [3.2], #32 [3.3] and #33 [3.4].

Port of ``treams/special/_waves.pyx:158-197`` (``vsh_X``, ``vsh_Y``, ``vsh_Z``). In
the spherical basis ``(r, theta, phi)``:

* ``X_lm = [0, i c pi_l^m(cos theta), -c tau_l^m(cos theta)]``,
* ``Y_lm = [0, c tau_l^m(cos theta), i c pi_l^m(cos theta)]``,
* ``Z_lm = [i Y_l^m(theta, phi), 0, 0]``,

with ``c = i N_l^m e^{i m phi} / sqrt(l (l + 1))`` and the spherical-harmonic
normalisation ``N_l^m = sqrt((2l + 1) / (4 pi) (l - m)! / (l + m)!)``. The tables are
built from the normalised ``pi_fun_table``/``tau_fun_table`` and ``sph_harm_table``
of #24 (order tables, ADR-002); ``X`` and ``Y`` vanish at ``l = 0``.

Vector spherical waves (``_waves.pyx:200-293``), with ``z_l`` the spherical Hankel
function ``h_l^(1)`` (singular) or ``j_l`` (regular, prefix ``r``):

* ``M_lm = z_l(kr) X_lm``,
* ``N_lm = sqrt(l (l + 1)) (z_l / kr) Z_lm + (z_l / kr + z_l'(kr)) Y_lm``,
* ``A_lm^(+-) = (N_lm +- M_lm) / sqrt(2)`` (helicity; ``pol = 1`` is ``+``),

where ``z_l / x = (z_{l-1} + z_{l+1}) / (2 l + 1)`` (DLMF 10.51.1), which is finite
at ``kr = 0`` for the regular waves. All ``l = 0`` waves are 0 (treams returns NaN
for ``vsw_rN``, D1). The tables share the Bessel tables over all ``(l, m)`` and the
angular tables over the ``kr`` axis: ``kr`` of shape ``(K, P)`` and angles of shape
``(P,)`` give ``(K, P, lmax + 1, 2 lmax + 1, 3)``.
"""

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from treax.special._bessel_cyl import hankel1_table, jv_table
from treax.special._bessel_sph import (
    _derivative,
    _j_at_zero,
    spherical_hankel1_table,
    spherical_jn_table,
)
from treax.special._gather import compact, take_static
from treax.special._legendre import (
    _pi_from,
    _tau_from,
    _w,
    azimuthal_phase,
    sph_harm_table,
)
from treax.special._legendre import _table as _legendre_table
from treax.special._misc import csqrt
from treax.special._recurrence import check_order

__all__ = [
    "vcw_A",
    "vcw_A_table",
    "vcw_M",
    "vcw_M_table",
    "vcw_N",
    "vcw_N_table",
    "vcw_rA",
    "vcw_rA_table",
    "vcw_rM",
    "vcw_rM_table",
    "vcw_rN",
    "vcw_rN_table",
    "vpw_A",
    "vpw_M",
    "vpw_N",
    "vsw_A",
    "vsw_A_table",
    "vsw_M",
    "vsw_M_table",
    "vsw_N",
    "vsw_N_table",
    "vsw_rA",
    "vsw_rA_table",
    "vsw_rM",
    "vsw_rM_table",
    "vsw_rN",
    "vsw_rN_table",
    "vsh_X",
    "vsh_X_table",
    "vsh_Y",
    "vsh_Y_table",
    "vsh_Z",
    "vsh_Z_table",
]


def _float(x):
    x = jnp.asarray(x)
    return x.astype(jnp.result_type(x.dtype, float))


def _pref(lmax, phi):
    """``c / N_l^m = i e^{i m phi} / sqrt(l (l + 1))`` (0 at l = 0)."""
    l = np.arange(lmax + 1)  # noqa: E741
    with np.errstate(divide="ignore"):
        inv = np.where(l > 0, 1 / np.sqrt(l * (l + 1.0)), 0.0)[:, None]
    return 1j * jnp.asarray(inv) * azimuthal_phase(lmax, phi)[..., None, :]


def _pi_tau(lmax, theta, phi):
    theta, phi = jnp.broadcast_arrays(_float(theta), _float(phi))
    x = jnp.cos(theta)
    w = _w(x)
    p = _legendre_table(lmax, x, w, True)  # one recurrence for pi and tau
    pref = _pref(lmax, phi)
    return pref * _pi_from(p, x, w, True), pref * _tau_from(p, x, True)


def vsh_X_table(lmax: int, theta: ArrayLike, phi: ArrayLike) -> jnp.ndarray:
    """Vector spherical harmonic ``X_lm`` for all ``l <= lmax``, ``|m| <= l``.

    Table version of ``treams.special.vsh_X`` (_waves.pyx:158-173).

    Args:
        lmax: Static maximal degree, ``>= 0``.
        theta: Polar angle, real or complex. Broadcasts with ``phi``.
        phi: Azimuth (real).

    Returns:
        Complex array ``(*shape, lmax + 1, 2 lmax + 1, 3)`` of spherical components
        ``(r, theta, phi)``; ``[..., l, m + lmax, :]``; 0 for ``|m| > l`` and ``l = 0``.
    """
    lmax = check_order(lmax, "lmax")
    cpi, ctau = _pi_tau(lmax, theta, phi)
    return jnp.stack([jnp.zeros_like(cpi), 1j * cpi, -ctau], -1)


def vsh_Y_table(lmax: int, theta: ArrayLike, phi: ArrayLike) -> jnp.ndarray:
    """Vector spherical harmonic ``Y_lm`` for all ``l <= lmax``, ``|m| <= l``.

    Table version of ``treams.special.vsh_Y`` (_waves.pyx:176-191).

    Args:
        lmax: Static maximal degree, ``>= 0``.
        theta: Polar angle, real or complex. Broadcasts with ``phi``.
        phi: Azimuth (real).

    Returns:
        Complex array ``(*shape, lmax + 1, 2 lmax + 1, 3)``, indexed like
        :func:`vsh_X_table`.
    """
    lmax = check_order(lmax, "lmax")
    cpi, ctau = _pi_tau(lmax, theta, phi)
    return jnp.stack([jnp.zeros_like(cpi), ctau, 1j * cpi], -1)


def vsh_Z_table(lmax: int, theta: ArrayLike, phi: ArrayLike) -> jnp.ndarray:
    """Vector spherical harmonic ``Z_lm = [i Y_l^m, 0, 0]`` for all ``l <= lmax``.

    Table version of ``treams.special.vsh_Z`` (_waves.pyx:194-197).

    Args:
        lmax: Static maximal degree, ``>= 0``.
        theta: Polar angle, real or complex. Broadcasts with ``phi``.
        phi: Azimuth (real).

    Returns:
        Complex array ``(*shape, lmax + 1, 2 lmax + 1, 3)``, indexed like
        :func:`vsh_X_table`.
    """
    lmax = check_order(lmax, "lmax")
    theta, phi = jnp.broadcast_arrays(_float(theta), _float(phi))
    y = 1j * sph_harm_table(lmax, phi, theta)
    zero = jnp.zeros_like(y)
    return jnp.stack([y, zero, zero], -1)


# ------------------------------------------------------------- elementwise API


def _static_lm(l, m):  # noqa: E741
    out = []
    for name, v in (("l", l), ("m", m)):
        if isinstance(v, jax.core.Tracer):
            raise TypeError(
                f"{name} must be static (a Python int or NumPy integer array); for "
                "traced indices gather from the *_table functions"
            )
        a = np.asarray(v)
        if a.dtype.kind == "f" and np.all(a == np.round(a)):
            a = a.astype(np.int64)
        if a.dtype.kind not in "iu":
            raise ValueError(f"{name} must be integers, got {v!r}")
        out.append(a.astype(np.int64))
    if np.any(out[0] < 0):
        raise ValueError("l must be non-negative")
    return out


def _elementwise(table_fn, l, m, *args):  # noqa: E741
    """Gather ``table_fn(lmax, *args)[..., l, m + lmax, :]`` (static ``l``, ``m``)."""
    l, m = _static_lm(l, m)  # noqa: E741
    args = [_float(a) for a in args]
    shape = np.broadcast_shapes(l.shape, m.shape, *(a.shape for a in args))
    lmax = int(l.max()) if l.size else 0
    tab = table_fn(lmax, *(jnp.broadcast_to(a, shape) for a in args))
    lb, mb = np.broadcast_to(l, shape), np.broadcast_to(m, shape)
    inside = np.abs(mb) <= lb
    li = np.where(inside, lb, 0)
    mi = np.where(inside, mb + lmax, lmax)
    flat = tab.reshape((*shape, -1, 3))
    idx = (li * (2 * lmax + 1) + mi)[..., None, None]
    g = take_static(flat, idx, axis=-2)[..., 0, :]
    return jnp.where(compact(inside)[..., None], g, jnp.zeros((), g.dtype))


def vsh_X(l: ArrayLike, m: ArrayLike, theta: ArrayLike, phi: ArrayLike):  # noqa: E741
    """Vector spherical harmonic ``X_lm(theta, phi)``, elementwise (treams API).

    Port of ``treams.special.vsh_X`` (_waves.pyx:158). Returns shape
    ``(*broadcast, 3)``; 0 for ``l = 0`` or ``|m| > l``.

    Args:
        l: Static non-negative integer degree(s).
        m: Static integer order(s).
        theta: Polar angle, real or complex.
        phi: Azimuth (real).

    Returns:
        Complex array ``(*broadcast(l, m, theta, phi).shape, 3)``.
    """
    return _elementwise(vsh_X_table, l, m, theta, phi)


def vsh_Y(l: ArrayLike, m: ArrayLike, theta: ArrayLike, phi: ArrayLike):  # noqa: E741
    """Vector spherical harmonic ``Y_lm(theta, phi)``, elementwise (treams API).

    Port of ``treams.special.vsh_Y`` (_waves.pyx:176).

    Args:
        l: Static non-negative integer degree(s).
        m: Static integer order(s).
        theta: Polar angle, real or complex.
        phi: Azimuth (real).

    Returns:
        Complex array ``(*broadcast(l, m, theta, phi).shape, 3)``.
    """
    return _elementwise(vsh_Y_table, l, m, theta, phi)


def vsh_Z(l: ArrayLike, m: ArrayLike, theta: ArrayLike, phi: ArrayLike):  # noqa: E741
    """Vector spherical harmonic ``Z_lm(theta, phi)``, elementwise (treams API).

    Port of ``treams.special.vsh_Z`` (_waves.pyx:194).

    Args:
        l: Static non-negative integer degree(s).
        m: Static integer order(s).
        theta: Polar angle, real or complex.
        phi: Azimuth (real).

    Returns:
        Complex array ``(*broadcast(l, m, theta, phi).shape, 3)``.
    """
    return _elementwise(vsh_Z_table, l, m, theta, phi)


# ------------------------------------------------------- vector spherical waves


def _radial(lmax, kr, regular):
    """``z_l``, ``z_l / kr`` and ``z_l / kr + z_l'`` for ``l = 0 .. lmax``."""
    kr = jnp.asarray(kr)
    # the derivative comes from the same table (DLMF 10.51.2), not a second one
    if regular:
        kr = kr.astype(jnp.result_type(kr.dtype, float))
        z = spherical_jn_table(lmax + 1, kr)
        zd = _derivative(z, kr, _j_at_zero(lmax + 2, z.dtype))[..., : lmax + 1]
    else:
        kr = kr.astype(jnp.result_type(kr.dtype, complex))
        z = spherical_hankel1_table(lmax + 1, kr)
        zd = _derivative(z, kr, None)[..., : lmax + 1]
    l = np.arange(1, lmax + 1)  # noqa: E741
    zx = (z[..., : lmax - 1 + 1] + z[..., 2 : lmax + 2]) / (2 * l + 1.0)
    zx = jnp.concatenate([jnp.zeros_like(z[..., :1]), zx], -1)  # l = 0: unused
    return z[..., : lmax + 1], zx, zx + zd


def _wave_tables(lmax, kr, theta, phi, regular):
    """``M`` and ``N`` tables sharing one radial and one angular evaluation."""
    lmax = check_order(lmax, "lmax")
    kr, theta, phi = (jnp.asarray(a) for a in (kr, theta, phi))
    return _wave_tables_jit(lmax, kr, theta, phi, regular)


def _wave_parts(lmax, kr, theta, phi, regular):
    """Factors of the ``M`` and ``N`` tables, each evaluated once.

    Returns the radial tables ``z, zx, zn`` (``(*kr.shape, lmax + 1)``, see
    :func:`_radial`) and the angular tables ``c pi``, ``c tau`` and ``i Y`` (``(*shape,
    lmax + 1, 2 lmax + 1)``, from one Legendre recurrence for ``pi`` and ``tau``), so
    that ``X = [0, i c pi, -c tau]``, ``Y = [0, c tau, i c pi]``, ``Z = [i Y, 0, 0]``.
    """
    theta, phi = jnp.broadcast_arrays(_float(theta), _float(phi))
    z, zx, zn = _radial(lmax, kr, regular)
    cpi, ctau = _pi_tau(lmax, theta, phi)
    iy = 1j * sph_harm_table(lmax, phi, theta)  # Z_lm[0] (vsh_Z_table)
    return z, zx, zn, cpi, ctau, iy


def _wave_core(lmax, kr, theta, phi, regular):
    z, zx, zn, cpi, ctau, iy = _wave_parts(lmax, kr, theta, phi, regular)
    z, zx, zn = (t[..., :, None, None] for t in (z, zx, zn))
    zero = jnp.zeros_like(cpi)
    x = jnp.stack([zero, 1j * cpi, -ctau], -1)
    y = jnp.stack([zero, ctau, 1j * cpi], -1)
    zz = jnp.stack([iy, jnp.zeros_like(iy), jnp.zeros_like(iy)], -1)
    ll = np.arange(lmax + 1)
    root = jnp.asarray(np.sqrt(ll * (ll + 1.0)))[:, None, None]
    return z * x, root * zx * zz + zn * y


#: one fused program per (lmax, shapes): the eager (treams-style) calls would otherwise
#: dispatch the Bessel and Legendre recurrences primitive by primitive
_wave_tables_jit = jax.jit(_wave_core, static_argnums=(0, 4))


def _helicity(n, m):
    """``(N -+ M) / sqrt(2)`` stacked on a new axis: index 0 = ``-``, 1 = ``+``."""
    return jnp.stack([n - m, n + m], -4) * np.sqrt(0.5)


def vsw_M_table(lmax: int, kr: ArrayLike, theta: ArrayLike, phi: ArrayLike):
    """Singular vector spherical wave ``M_lm = h_l^(1)(kr) X_lm(theta, phi)``.

    Table version of ``treams.special.vsw_M`` (_waves.pyx:200-209).

    Args:
        lmax: Static maximal degree, ``>= 0``.
        kr: Real or complex radial argument, for example with a leading ``K`` axis;
            broadcasts with the angles.
        theta: Polar angle, real or complex.
        phi: Azimuth (real).

    Returns:
        Complex array ``(*shape, lmax + 1, 2 lmax + 1, 3)`` in spherical components.
    """
    return _wave_tables(lmax, kr, theta, phi, False)[0]


def vsw_rM_table(lmax: int, kr: ArrayLike, theta: ArrayLike, phi: ArrayLike):
    """Regular vector spherical wave ``M_lm = j_l(kr) X_lm(theta, phi)``.

    Table version of ``treams.special.vsw_rM`` (_waves.pyx:212-221).

    Args:
        lmax: Static maximal degree, ``>= 0``.
        kr: Real or complex radial argument; broadcasts with the angles.
        theta: Polar angle, real or complex.
        phi: Azimuth (real).

    Returns:
        Complex array ``(*shape, lmax + 1, 2 lmax + 1, 3)``.
    """
    return _wave_tables(lmax, kr, theta, phi, True)[0]


def vsw_N_table(lmax: int, kr: ArrayLike, theta: ArrayLike, phi: ArrayLike):
    """Singular vector spherical wave ``N_lm`` (module docstring).

    Table version of ``treams.special.vsw_N`` (_waves.pyx:236-248).

    Args:
        lmax: Static maximal degree, ``>= 0``.
        kr: Real or complex radial argument; broadcasts with the angles.
        theta: Polar angle, real or complex.
        phi: Azimuth (real).

    Returns:
        Complex array ``(*shape, lmax + 1, 2 lmax + 1, 3)``.
    """
    return _wave_tables(lmax, kr, theta, phi, False)[1]


def vsw_rN_table(lmax: int, kr: ArrayLike, theta: ArrayLike, phi: ArrayLike):
    """Regular vector spherical wave ``N_lm`` (finite at ``kr = 0``).

    Table version of ``treams.special.vsw_rN`` (_waves.pyx:251-263); 0 at
    ``l = 0`` (treams: NaN, D1).

    Args:
        lmax: Static maximal degree, ``>= 0``.
        kr: Real or complex radial argument; broadcasts with the angles.
        theta: Polar angle, real or complex.
        phi: Azimuth (real).

    Returns:
        Complex array ``(*shape, lmax + 1, 2 lmax + 1, 3)``.
    """
    return _wave_tables(lmax, kr, theta, phi, True)[1]


def vsw_A_table(lmax: int, kr: ArrayLike, theta: ArrayLike, phi: ArrayLike):
    """Singular helical vector spherical waves ``(N_lm +- M_lm) / sqrt(2)``.

    Table version of ``treams.special.vsw_A`` (_waves.pyx:266-279).

    Args:
        lmax: Static maximal degree, ``>= 0``.
        kr: Real or complex radial argument; broadcasts with the angles.
        theta: Polar angle, real or complex.
        phi: Azimuth (real).

    Returns:
        Complex array ``(*shape, 2, lmax + 1, 2 lmax + 1, 3)``; the polarization axis
        is treams' ``pol``: index 0 is negative, 1 positive helicity.
    """
    m, n = _wave_tables(lmax, kr, theta, phi, False)
    return _helicity(n, m)


def vsw_rA_table(lmax: int, kr: ArrayLike, theta: ArrayLike, phi: ArrayLike):
    """Regular helical vector spherical waves ``(N_lm +- M_lm) / sqrt(2)``.

    Table version of ``treams.special.vsw_rA`` (_waves.pyx:282-293).

    Args:
        lmax: Static maximal degree, ``>= 0``.
        kr: Real or complex radial argument; broadcasts with the angles.
        theta: Polar angle, real or complex.
        phi: Azimuth (real).

    Returns:
        Complex array ``(*shape, 2, lmax + 1, 2 lmax + 1, 3)``, indexed like
        :func:`vsw_A_table`.
    """
    m, n = _wave_tables(lmax, kr, theta, phi, True)
    return _helicity(n, m)


def _wave_doc(name, line):
    return f"""{name}, elementwise (treams API).

    Port of ``treams.special.{line}``. Gathers from the corresponding table.

    Args:
        l: Static non-negative integer degree(s).
        m: Static integer order(s).
        kr: Real or complex radial argument.
        theta: Polar angle, real or complex.
        phi: Azimuth (real).

    Returns:
        Complex array ``(*broadcast.shape, 3)``.
    """


def vsw_M(l, m, kr, theta, phi):  # noqa: D103, E741
    return _elementwise(vsw_M_table, l, m, kr, theta, phi)


def vsw_rM(l, m, kr, theta, phi):  # noqa: D103, E741
    return _elementwise(vsw_rM_table, l, m, kr, theta, phi)


def vsw_N(l, m, kr, theta, phi):  # noqa: D103, E741
    return _elementwise(vsw_N_table, l, m, kr, theta, phi)


def vsw_rN(l, m, kr, theta, phi):  # noqa: D103, E741
    return _elementwise(vsw_rN_table, l, m, kr, theta, phi)


def _static_pol(pol):
    if isinstance(pol, jax.core.Tracer):
        raise TypeError("pol must be static (0 or 1)")
    return np.where(np.asarray(pol) > 0, 1.0, -1.0)


def vsw_A(l, m, kr, theta, phi, pol):  # noqa: D103, E741
    sign = _static_pol(pol)
    n = vsw_N(l, m, kr, theta, phi)
    mm = vsw_M(l, m, kr, theta, phi)
    return (n + jnp.asarray(sign)[..., None] * mm) * np.sqrt(0.5)


def vsw_rA(l, m, kr, theta, phi, pol):  # noqa: D103, E741
    sign = _static_pol(pol)
    n = vsw_rN(l, m, kr, theta, phi)
    mm = vsw_rM(l, m, kr, theta, phi)
    return (n + jnp.asarray(sign)[..., None] * mm) * np.sqrt(0.5)


vsw_M.__doc__ = _wave_doc("Singular vector spherical wave M", "vsw_M (_waves.pyx:200)")
vsw_rM.__doc__ = _wave_doc("Regular vector spherical wave M", "vsw_rM (_waves.pyx:212)")
vsw_N.__doc__ = _wave_doc("Singular vector spherical wave N", "vsw_N (_waves.pyx:236)")
vsw_rN.__doc__ = _wave_doc("Regular vector spherical wave N", "vsw_rN (_waves.pyx:251)")
vsw_A.__doc__ = _wave_doc(
    "Singular helical vector spherical wave (pol: 1 = +, 0 = -)",
    "vsw_A (_waves.pyx:266)",
)
vsw_rA.__doc__ = _wave_doc(
    "Regular helical vector spherical wave (pol: 1 = +, 0 = -)",
    "vsw_rA (_waves.pyx:282)",
)


# ----------------------------------------------------- vector cylindrical waves
#
# treams/special/_waves.pyx:296-390, in cylindrical components (rho, phi, z), with
# Z_m the Hankel function H_m^(1) (singular) or J_m (regular, prefix r),
# e = exp(i (m phi + kz z)) and k_rho = csqrt(k^2 - kz^2):
#
#   M = [i m Z_m(x) / x, -Z_m'(x), 0] e
#   N = [i kz Z_m'(x), -kz m Z_m(x) / x, k_rho Z_m(x)] e / k
#
# m Z_m(x) / x = (Z_{m-1} + Z_{m+1}) / 2 (DLMF 10.6.1) is finite at x = 0 for J_m,
# which gives treams' origin limits of _m_jv_div_x (_waves.pyx:308) without cases.


def _cyl_radial(mmax, krr, regular):
    """``Z_m``, ``m Z_m / x`` and ``Z_m'`` for ``m = -mmax .. mmax``."""
    krr = jnp.asarray(krr)
    if regular:
        t = jv_table(mmax + 1, _float(krr))
    else:
        t = hankel1_table(mmax + 1, krr.astype(jnp.result_type(krr.dtype, complex)))
    lo, mid, hi = t[..., :-2], t[..., 1:-1], t[..., 2:]
    return mid, (lo + hi) / 2, (lo - hi) / 2


def _cyl_core(mmax, kz, krr, phi, z, k, regular):
    zm, mzx, zd = _cyl_radial(mmax, krr, regular)
    m = np.arange(-mmax, mmax + 1)
    kz = _float(kz)[..., None]
    e = jnp.exp(1j * (m * _float(phi)[..., None] + kz * _float(z)[..., None]))
    zero = jnp.zeros_like(zm * e)
    mw = jnp.stack(jnp.broadcast_arrays(1j * mzx * e, -zd * e, zero), -1)
    if k is None:
        return mw, None
    k = jnp.asarray(k)
    k = k.astype(jnp.result_type(k.dtype, complex))[..., None]
    krho = csqrt(k * k - kz * kz)
    pref = e / k
    nw = jnp.stack(
        jnp.broadcast_arrays(1j * kz * zd * pref, -kz * mzx * pref, krho * zm * pref),
        -1,
    )
    return mw, nw


_cyl_core_jit = jax.jit(_cyl_core, static_argnums=(0, 6))


def _cyl(mmax, kz, krr, phi, z, k, regular):
    mmax = check_order(mmax, "mmax")
    args = [jnp.asarray(a) for a in (kz, krr, phi, z)]
    kk = None if k is None else jnp.asarray(k)
    return _cyl_core_jit(mmax, *args, kk, regular)


def vcw_M_table(mmax: int, kz: ArrayLike, krr: ArrayLike, phi: ArrayLike, z: ArrayLike):
    """Singular vector cylindrical wave ``M`` for all ``m = -mmax .. mmax``.

    Table version of ``treams.special.vcw_M`` (_waves.pyx:296-304).

    Args:
        mmax: Static maximal order ``>= 0``.
        kz: Real wave vector component along z. All arguments broadcast.
        krr: Radial argument ``k_rho rho`` (complex).
        phi: Azimuth.
        z: Position along z.

    Returns:
        Complex array ``(*shape, 2 mmax + 1, 3)`` in cylindrical components.
    """
    return _cyl(mmax, kz, krr, phi, z, None, False)[0]


def vcw_rM_table(
    mmax: int, kz: ArrayLike, krr: ArrayLike, phi: ArrayLike, z: ArrayLike
):
    """Regular vector cylindrical wave ``M`` for all ``m = -mmax .. mmax``.

    Table version of ``treams.special.vcw_rM`` (_waves.pyx:320-328); finite at
    ``krr = 0`` (``[i/2, -1/2, 0] e`` for ``m = 1``, 0 for ``|m| > 1``).

    Args:
        mmax: Static maximal order ``>= 0``.
        kz: Real wave vector component along z. All arguments broadcast.
        krr: Radial argument ``k_rho rho`` (real or complex).
        phi: Azimuth.
        z: Position along z.

    Returns:
        Complex array ``(*shape, 2 mmax + 1, 3)``.
    """
    return _cyl(mmax, kz, krr, phi, z, None, True)[0]


def vcw_N_table(mmax, kz, krr, phi, z, k):  # noqa: D417
    """Singular vector cylindrical wave ``N`` for all ``m = -mmax .. mmax``.

    Table version of ``treams.special.vcw_N`` (_waves.pyx:331-343);
    ``k_rho = csqrt(k^2 - kz^2)``.

    Args:
        mmax: Static maximal order ``>= 0``.
        kz: Real wave vector component along z. All arguments broadcast.
        krr: Radial argument ``k_rho rho`` (complex).
        phi: Azimuth.
        z: Position along z.
        k: Wave number (real or complex).

    Returns:
        Complex array ``(*shape, 2 mmax + 1, 3)``.
    """
    return _cyl(mmax, kz, krr, phi, z, k, False)[1]


def vcw_rN_table(mmax, kz, krr, phi, z, k):  # noqa: D417
    """Regular vector cylindrical wave ``N`` for all ``m = -mmax .. mmax``.

    Table version of ``treams.special.vcw_rN`` (_waves.pyx:346-358).

    Args:
        mmax: Static maximal order ``>= 0``.
        kz: Real wave vector component along z. All arguments broadcast.
        krr: Radial argument ``k_rho rho`` (real or complex).
        phi: Azimuth.
        z: Position along z.
        k: Wave number (real or complex).

    Returns:
        Complex array ``(*shape, 2 mmax + 1, 3)``.
    """
    return _cyl(mmax, kz, krr, phi, z, k, True)[1]


def vcw_A_table(mmax, kz, krr, phi, z, k):  # noqa: D417
    """Singular helical vector cylindrical waves ``(N +- M) / sqrt(2)``.

    Table version of ``treams.special.vcw_A`` (_waves.pyx:361-375).

    Args:
        mmax: Static maximal order ``>= 0``.
        kz: Real wave vector component along z. All arguments broadcast.
        krr: Radial argument ``k_rho rho`` (complex).
        phi: Azimuth.
        z: Position along z.
        k: Wave number (real or complex).

    Returns:
        Complex array ``(*shape, 2, 2 mmax + 1, 3)``; polarization index 0 is
        negative, 1 positive helicity (treams' ``pol``).
    """
    mw, nw = _cyl(mmax, kz, krr, phi, z, k, False)
    return jnp.stack([nw - mw, nw + mw], -3) * np.sqrt(0.5)


def vcw_rA_table(mmax, kz, krr, phi, z, k):  # noqa: D417
    """Regular helical vector cylindrical waves ``(N +- M) / sqrt(2)``.

    Table version of ``treams.special.vcw_rA`` (_waves.pyx:378-390).

    Args:
        mmax: Static maximal order ``>= 0``.
        kz: Real wave vector component along z. All arguments broadcast.
        krr: Radial argument ``k_rho rho`` (real or complex).
        phi: Azimuth.
        z: Position along z.
        k: Wave number (real or complex).

    Returns:
        Complex array ``(*shape, 2, 2 mmax + 1, 3)``, indexed like
        :func:`vcw_A_table`.
    """
    mw, nw = _cyl(mmax, kz, krr, phi, z, k, True)
    return jnp.stack([nw - mw, nw + mw], -3) * np.sqrt(0.5)


def _static_m(m):
    if isinstance(m, jax.core.Tracer):
        raise TypeError("m must be static (a Python int or NumPy integer array)")
    a = np.asarray(m)
    if a.dtype.kind == "f" and np.all(a == np.round(a)):
        a = a.astype(np.int64)
    if a.dtype.kind not in "iu":
        raise ValueError(f"m must be integers, got {m!r}")
    return a.astype(np.int64)


def _cyl_elementwise(kind, m, kz, krr, phi, z, k=None, pol=None):
    m = _static_m(m)
    args = [jnp.asarray(a) for a in (kz, krr, phi, z) + (() if k is None else (k,))]
    shape = np.broadcast_shapes(m.shape, *(a.shape for a in args))
    mmax = int(np.abs(m).max()) if m.size else 0
    regular = kind.startswith("r")
    kk = None if k is None else jnp.broadcast_to(args[4], shape)
    mw, nw = _cyl(mmax, *(jnp.broadcast_to(a, shape) for a in args[:4]), kk, regular)
    idx = np.broadcast_to(m + mmax, shape)[..., None, None]

    def take(t):
        return take_static(t, idx, axis=-2)[..., 0, :]

    if kind.endswith("M"):
        return take(mw)
    if kind.endswith("N"):
        return take(nw)
    sign = jnp.asarray(np.where(np.asarray(pol) > 0, 1.0, -1.0))[..., None]
    return (take(nw) + sign * take(mw)) * np.sqrt(0.5)


def vcw_M(kz, m, krr, phi, z):  # noqa: D103
    return _cyl_elementwise("M", m, kz, krr, phi, z)


def vcw_rM(kz, m, krr, phi, z):  # noqa: D103
    return _cyl_elementwise("rM", m, kz, krr, phi, z)


def vcw_N(kz, m, krr, phi, z, k):  # noqa: D103
    return _cyl_elementwise("N", m, kz, krr, phi, z, k)


def vcw_rN(kz, m, krr, phi, z, k):  # noqa: D103
    return _cyl_elementwise("rN", m, kz, krr, phi, z, k)


def vcw_A(kz, m, krr, phi, z, k, pol):  # noqa: D103
    return _cyl_elementwise("A", m, kz, krr, phi, z, k, _static_pol_int(pol))


def vcw_rA(kz, m, krr, phi, z, k, pol):  # noqa: D103
    return _cyl_elementwise("rA", m, kz, krr, phi, z, k, _static_pol_int(pol))


def _static_pol_int(pol):
    if isinstance(pol, jax.core.Tracer):
        raise TypeError("pol must be static (0 or 1)")
    return np.asarray(pol)


def _cyl_doc(name, src, extra=""):
    return f"""{name}, elementwise (treams API).

    Port of ``treams.special.{src}``; gathers from the ``*_table`` version. ``m`` (and
    ``pol``) are static integers.{extra}

    Returns:
        Complex array ``(*broadcast.shape, 3)`` in cylindrical components.
    """


vcw_M.__doc__ = _cyl_doc("Singular vector cylindrical wave M", "vcw_M (_waves.pyx:296)")
vcw_rM.__doc__ = _cyl_doc(
    "Regular vector cylindrical wave M", "vcw_rM (_waves.pyx:320)"
)
vcw_N.__doc__ = _cyl_doc("Singular vector cylindrical wave N", "vcw_N (_waves.pyx:331)")
vcw_rN.__doc__ = _cyl_doc(
    "Regular vector cylindrical wave N", "vcw_rN (_waves.pyx:346)"
)
vcw_A.__doc__ = _cyl_doc("Singular helical cylindrical wave", "vcw_A (_waves.pyx:361)")
vcw_rA.__doc__ = _cyl_doc("Regular helical cylindrical wave", "vcw_rA (_waves.pyx:378)")


# ------------------------------------------------------------ vector plane waves
#
# treams/special/_waves.pyx:587-650, cartesian components, phase exp(i k . r):
#   M = i [ky, -kx, 0] / k_par e,   N = [-kx kz, -ky kz, k_par^2] / (k k_par) e
# with k_par = sqrt(kx^2 + ky^2). k = 0 gives NaN; for k_par = 0 (propagation along
# z), M = [0, -i, 0] e and N = [-s, 0, 0] e with s the sign of Re kz (of Im kz if
# kz is not real).


def _pw(kx, ky, kz, x, y, z):
    kx, ky, kz = jnp.broadcast_arrays(*(jnp.asarray(a) for a in (kx, ky, kz)))
    ct = jnp.result_type(kx.dtype, float)
    real = not jnp.issubdtype(ct, jnp.complexfloating)
    kx, ky, kz = (a.astype(jnp.result_type(ct, complex)) for a in (kx, ky, kz))
    k2 = kx * kx + ky * ky + kz * kz
    p2 = kx * kx + ky * ky
    # treams' fused sqrt: real sqrt for real input, csqrt otherwise
    k = jnp.sqrt(jnp.real(k2)) + 0j if real else csqrt(k2)
    kpar = jnp.sqrt(jnp.real(p2)) + 0j if real else csqrt(p2)
    phase = jnp.exp(1j * (kx * _float(x) + ky * _float(y) + kz * _float(z)))
    one = jnp.ones((), kpar.dtype)
    kz0 = kpar == 0
    k0 = k == 0
    kp = jnp.where(kz0, one, kpar)  # double where (ADR-004)
    kk = jnp.where(k0, one, k)
    sgn = jnp.where(
        jnp.imag(kz) == 0,
        jnp.where(jnp.real(kz) >= 0, 1.0, -1.0),
        jnp.where(jnp.imag(kz) >= 0, 1.0, -1.0),
    )
    zero = jnp.zeros_like(phase)
    m_gen = jnp.stack([1j * ky / kp * phase, -1j * kx / kp * phase, zero], -1)
    m_par = jnp.stack([zero, -1j * phase, zero], -1)
    n_gen = jnp.stack(
        [-kx * kz / (kk * kp) * phase, -ky * kz / (kk * kp) * phase, kp / kk * phase],
        -1,
    )
    n_par = jnp.stack([-sgn * phase, zero, zero], -1)
    nan = jnp.asarray(complex(np.nan, np.nan), phase.dtype)
    mw = jnp.where(kz0[..., None], m_par, m_gen)
    nw = jnp.where(kz0[..., None], n_par, n_gen)
    return jnp.where(k0[..., None], nan, mw), jnp.where(k0[..., None], nan, nw)


def vpw_M(kx: ArrayLike, ky: ArrayLike, kz: ArrayLike, x, y, z) -> jnp.ndarray:
    """Vector plane wave ``M`` (treams API, elementwise, broadcasting).

    Port of ``treams.special.vpw_M`` (_waves.pyx:587-607).

    Args:
        kx: Wave vector x component (real or complex). All arguments broadcast (for
            example a leading ``K`` axis on the wave vector).
        ky: Wave vector y component.
        kz: Wave vector z component.
        x: Real position x.
        y: Real position y.
        z: Real position z.

    Returns:
        Complex array ``(*shape, 3)`` in cartesian components.
    """
    return _pw(kx, ky, kz, x, y, z)[0]


def vpw_N(kx: ArrayLike, ky: ArrayLike, kz: ArrayLike, x, y, z) -> jnp.ndarray:
    """Vector plane wave ``N`` (treams API, elementwise, broadcasting).

    Port of ``treams.special.vpw_N`` (_waves.pyx:610-636).

    Args:
        kx: Wave vector x component (real or complex). All arguments broadcast.
        ky: Wave vector y component.
        kz: Wave vector z component.
        x: Real position x.
        y: Real position y.
        z: Real position z.

    Returns:
        Complex array ``(*shape, 3)`` in cartesian components.
    """
    return _pw(kx, ky, kz, x, y, z)[1]


def vpw_A(kx, ky, kz, x, y, z, pol) -> jnp.ndarray:
    """Helical vector plane wave ``(N +- M) / sqrt(2)`` (treams API).

    Port of ``treams.special.vpw_A`` (_waves.pyx:639-650).

    Args:
        kx: Wave vector x component (real or complex). All arguments broadcast.
        ky: Wave vector y component.
        kz: Wave vector z component.
        x: Real position x.
        y: Real position y.
        z: Real position z.
        pol: Static polarization(s), 1 for positive and 0 for negative helicity.

    Returns:
        Complex array ``(*shape, 3)`` in cartesian components.
    """
    mw, nw = _pw(kx, ky, kz, x, y, z)
    sign = jnp.asarray(np.where(_static_pol_int(pol) > 0, 1.0, -1.0))[..., None]
    return (nw + sign * mw) * np.sqrt(0.5)
