"""Miscellaneous helpers (port of ``treams.misc``, used by layer 3).

Elementwise and broadcasting over all leading axes, so a ``K`` axis needs no special
handling. Only the functions the high-level API needs are ported so far
(``docs/PORTING_MAP.md``).
"""

from __future__ import annotations

import jax.numpy as jnp
from jax.typing import ArrayLike

__all__ = ["refractive_index", "wave_vec_z"]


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


def wave_vec_z(kx: ArrayLike, ky: ArrayLike, k: ArrayLike) -> jnp.ndarray:
    r"""z-component :math:`\sqrt{k^2 - k_x^2 - k_y^2}` with non-negative imaginary part.

    Port of ``treams.misc.wave_vec_z`` (misc.py:106): the complex square root, negated
    where its imaginary part is negative.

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
    return _flip_lower(jnp.sqrt(k * k - kx * kx - ky * ky))
