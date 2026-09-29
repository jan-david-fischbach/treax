"""Vector spherical harmonics (#30 [3.1]) and vector spherical waves (#31 [3.2]).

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

from treax.special._bessel_sph import (
    spherical_hankel1_d_table,
    spherical_hankel1_table,
    spherical_jn_d_table,
    spherical_jn_table,
)
from treax.special._legendre import pi_fun_table, sph_harm_table, tau_fun_table
from treax.special._recurrence import check_order

__all__ = [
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
    m = np.arange(-lmax, lmax + 1)
    return 1j * jnp.asarray(inv) * jnp.exp(1j * m * phi[..., None])[..., None, :]


def _pi_tau(lmax, theta, phi):
    theta, phi = jnp.broadcast_arrays(_float(theta), _float(phi))
    x = jnp.cos(theta)
    pi = pi_fun_table(lmax, x, normalized=True)
    tau = tau_fun_table(lmax, x, normalized=True)
    return _pref(lmax, phi) * pi, _pref(lmax, phi) * tau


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
    idx = jnp.asarray(li * (2 * lmax + 1) + mi)[..., None, None]
    g = jnp.take_along_axis(flat, idx, axis=-2)[..., 0, :]
    return jnp.where(jnp.asarray(inside)[..., None], g, jnp.zeros((), g.dtype))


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
    if regular:
        z = spherical_jn_table(lmax + 1, kr)
        zd = spherical_jn_d_table(lmax, kr)
    else:
        kr = kr.astype(jnp.result_type(kr.dtype, complex))
        z = spherical_hankel1_table(lmax + 1, kr)
        zd = spherical_hankel1_d_table(lmax, kr)
    l = np.arange(1, lmax + 1)  # noqa: E741
    zx = (z[..., : lmax - 1 + 1] + z[..., 2 : lmax + 2]) / (2 * l + 1.0)
    zx = jnp.concatenate([jnp.zeros_like(z[..., :1]), zx], -1)  # l = 0: unused
    return z[..., : lmax + 1], zx, zx + zd


def _wave_tables(lmax, kr, theta, phi, regular):
    """``M`` and ``N`` tables sharing one radial and one angular evaluation."""
    lmax = check_order(lmax, "lmax")
    kr, theta, phi = (jnp.asarray(a) for a in (kr, theta, phi))
    return _wave_tables_jit(lmax, kr, theta, phi, regular)


def _wave_core(lmax, kr, theta, phi, regular):
    theta, phi = jnp.broadcast_arrays(_float(theta), _float(phi))
    z, zx, zn = (t[..., :, None, None] for t in _radial(lmax, kr, regular))
    x = vsh_X_table(lmax, theta, phi)
    y = vsh_Y_table(lmax, theta, phi)
    zz = vsh_Z_table(lmax, theta, phi)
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
