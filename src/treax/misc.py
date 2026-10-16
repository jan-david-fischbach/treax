"""Miscellaneous helpers (port of ``treams.misc``, used by layer 3).

Elementwise and broadcasting over all leading axes, so a ``K`` axis needs no special
handling. Only the functions the high-level API needs are ported so far
(``docs/PORTING_MAP.md``).
"""

from __future__ import annotations

import jax.numpy as jnp
from jax.typing import ArrayLike

from treax import _config
from treax.special._misc import csqrt

__all__ = ["angled_sqrt", "refractive_index", "wave_vec_z"]


def _flip_lower(z):
    """Negate entries with negative imaginary part (treams' ``res[imag < 0] *= -1``)."""
    return jnp.where(jnp.imag(z) < 0, -z, z)


def refractive_index(
    epsilon: ArrayLike = 1, mu: ArrayLike = 1, kappa: ArrayLike = 0
) -> jnp.ndarray:
    r"""Refractive indices :math:`\sqrt{\epsilon\mu} \mp \kappa` of a chiral medium.

    Port of ``treams.misc.refractive_index`` (misc.py:20). Negative helicity comes
    first. Entries with a negative imaginary part are negated.

    Args:
        epsilon: Relative permittivity.
        mu: Relative permeability.
        kappa: Chirality parameter.

    Returns:
        Array of shape ``(*broadcast_shape, 2)``.
    """
    epsilon, mu, kappa = (jnp.asarray(x) for x in (epsilon, mu, kappa))
    n = jnp.sqrt(epsilon * mu)
    n, kappa = jnp.broadcast_arrays(n, kappa)
    return _flip_lower(jnp.stack((n - kappa, n + kappa), axis=-1))


def angled_sqrt(
    x: ArrayLike, bc_angle: float = -0.5 * jnp.pi, nan_tolerance: float = 0
) -> jnp.ndarray:
    """Square root with its branch cut along ``arg = bc_angle`` of ``x``.

    Port of treaaams' ``misc.angled_sqrt`` (``misc.py``): the branch contains the
    positive real axis, i.e. ``arg x`` is taken in ``(bc_angle - 2 pi, bc_angle]`` for
    ``bc_angle >= 0`` and in ``(bc_angle, bc_angle + 2 pi]`` otherwise. ``bc_angle =
    +-pi`` is the principal root, and the default ``-pi / 2`` puts the cut on the
    negative imaginary axis. Arguments within ``nan_tolerance`` of the cut give NaN.

    Args:
        x: Complex array.
        bc_angle: Static angle (see above).
        nan_tolerance: Angular distance from the cut that gives NaN.

    Returns:
        Complex array of the shape of ``x``.
    """
    x = jnp.asarray(x)
    x = x.astype(jnp.result_type(x, 1j))
    # the principal root, negated beyond the cut (exact where the principal root is)
    phase = jnp.angle(x)
    beyond = phase > bc_angle if bc_angle >= 0 else phase <= bc_angle
    root = csqrt(x)
    res = jnp.where(beyond, -root, root)
    dist = jnp.abs(jnp.angle(x * jnp.exp(-1j * bc_angle)))
    return jnp.where(dist < nan_tolerance, jnp.nan, res)


def wave_vec_z(kx: ArrayLike, ky: ArrayLike, k: ArrayLike) -> jnp.ndarray:
    r"""z-component :math:`\sqrt{k^2 - k_x^2 - k_y^2}`.

    Port of ``treams.misc.wave_vec_z`` (misc.py:106): by default the complex square
    root, negated where its imaginary part is negative. With
    ``treax.config.BRANCH_CUT_SQRT_KZ`` set (treaaams: ``-pi / 2``) it is
    :func:`angled_sqrt` with that angle, which equals treams' value for real ``k`` and
    continues analytically to complex ``k`` (resonances). Unlike treaaams, the result is
    then not negated to ``Im >= 0``: that would flip propagating waves below the real
    axis and make the T-matrices of clusters discontinuous across it (D44).

    Args:
        kx: x-component of the wave vector.
        ky: y-component of the wave vector.
        k: Wave number (real or complex).

    Returns:
        Complex array of the broadcast shape.
    """
    k = jnp.asarray(k)
    k = k.astype(jnp.result_type(k.dtype, complex))
    kx, ky = jnp.asarray(kx), jnp.asarray(ky)
    angle = _config.BRANCH_CUT_SQRT_KZ
    if angle is not None:
        return angled_sqrt(k * k - kx * kx - ky * ky, angle)
    return _flip_lower(jnp.sqrt(k * k - kx * kx - ky * ky))
