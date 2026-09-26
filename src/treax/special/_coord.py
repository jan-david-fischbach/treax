"""Coordinate transformations (port of treams/special/_coord.pyx).

Issue: E2.12. ``car2sph`` and ``sph2car`` are implemented as bootstrap examples; the
remaining transforms (``car2cyl``, ``cyl2car``, ``car2pol``, ``pol2car``, ``cyl2sph``,
``sph2cyl``) and the vector transforms (``vcar2sph`` ...) are part of E2.12.

All functions act on the last axis (size 3 or 2), like the treams gufuncs with
signature ``(3)->(3)``, and broadcast over all leading axes.
"""

import jax.numpy as jnp
from jax.typing import ArrayLike


def car2sph(r: ArrayLike) -> jnp.ndarray:
    """Convert cartesian ``(x, y, z)`` to spherical ``(r, theta, phi)``.

    Port of ``treams.special.car2sph`` (_coord.pyx:28). ``theta`` is the polar angle
    measured from +z, ``phi`` the azimuth in ``(-pi, pi]``.

    Args:
        r: Real array with trailing axis of size 3.

    Returns:
        Array of the same shape holding ``(r, theta, phi)``.
    """
    r = jnp.asarray(r)
    x, y, z = r[..., 0], r[..., 1], r[..., 2]
    xy = jnp.hypot(x, y)
    return jnp.stack([jnp.hypot(xy, z), jnp.arctan2(xy, z), jnp.arctan2(y, x)], -1)


def sph2car(r: ArrayLike) -> jnp.ndarray:
    """Convert spherical ``(r, theta, phi)`` to cartesian ``(x, y, z)``.

    Port of ``treams.special.sph2car`` (_coord.pyx).

    Args:
        r: Real array with trailing axis of size 3.

    Returns:
        Array of the same shape holding ``(x, y, z)``.
    """
    r = jnp.asarray(r)
    rad, theta, phi = r[..., 0], r[..., 1], r[..., 2]
    rho = rad * jnp.sin(theta)
    return jnp.stack([rho * jnp.cos(phi), rho * jnp.sin(phi), rad * jnp.cos(theta)], -1)
