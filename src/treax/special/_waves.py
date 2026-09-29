"""Vector spherical harmonics (issue #30 [3.1]); vector waves follow in #31-#33.

Port of ``treams/special/_waves.pyx:158-197`` (``vsh_X``, ``vsh_Y``, ``vsh_Z``). In
the spherical basis ``(r, theta, phi)``:

* ``X_lm = [0, i c pi_l^m(cos theta), -c tau_l^m(cos theta)]``,
* ``Y_lm = [0, c tau_l^m(cos theta), i c pi_l^m(cos theta)]``,
* ``Z_lm = [i Y_l^m(theta, phi), 0, 0]``,

with ``c = i N_l^m e^{i m phi} / sqrt(l (l + 1))`` and the spherical-harmonic
normalisation ``N_l^m = sqrt((2l + 1) / (4 pi) (l - m)! / (l + m)!)``. The tables are
built from the normalised ``pi_fun_table``/``tau_fun_table`` and ``sph_harm_table``
of #24 (order tables, ADR-002); ``X`` and ``Y`` vanish at ``l = 0``.
"""

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from treax.special._legendre import pi_fun_table, sph_harm_table, tau_fun_table
from treax.special._recurrence import check_order

__all__ = [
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


def _elementwise(table_fn, l, m, theta, phi):  # noqa: E741
    l, m = _static_lm(l, m)  # noqa: E741
    theta, phi = _float(theta), _float(phi)
    shape = np.broadcast_shapes(l.shape, m.shape, theta.shape, phi.shape)
    lmax = int(l.max()) if l.size else 0
    tab = table_fn(lmax, jnp.broadcast_to(theta, shape), jnp.broadcast_to(phi, shape))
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
