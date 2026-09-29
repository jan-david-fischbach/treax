"""Coordinate and vector-basis transformations (issue #29 [2.12]).

Port of ``treams/special/_coord.pyx`` (the point and vector transforms behind the
generalized ufuncs of ``treams/special/_gufuncs.pyx:485-1091``).

All functions act on the last axis (size 3, or 2 for the polar ones), like the treams
gufuncs with signature ``(3)->(3)`` or ``(3),(3)->(3)``, and broadcast over all
leading axes (for example a leading ``K`` axis). Conventions:

* cartesian ``(x, y, z)``; cylindrical ``(rho, phi, z)``; spherical
  ``(r, theta, phi)`` with the polar angle ``theta`` from +z; polar ``(rho, phi)``;
  angles from ``atan2``, so ``phi`` is in ``(-pi, pi]``;
* the vector transforms ``v<a>2<b>(v, r)`` take the vector components ``v`` in the
  basis ``a`` (real or complex) and the position ``r`` **in the coordinates of
  ``a``** (cartesian for ``vcar2*``, cylindrical for ``vcyl2*``, spherical for
  ``vsph2*``, polar for ``vpol2car``), as treams does.
"""

import jax.numpy as jnp
from jax.typing import ArrayLike

__all__ = [
    "car2cyl",
    "car2pol",
    "car2sph",
    "cyl2car",
    "cyl2sph",
    "pol2car",
    "sph2car",
    "sph2cyl",
    "vcar2cyl",
    "vcar2pol",
    "vcar2sph",
    "vcyl2car",
    "vcyl2sph",
    "vpol2car",
    "vsph2car",
    "vsph2cyl",
]


def _split(r):
    r = jnp.asarray(r)
    return tuple(r[..., i] for i in range(r.shape[-1]))


def _real(r):
    r = jnp.asarray(r)
    return r.astype(jnp.result_type(r.dtype, float))


# --------------------------------------------------------------------------- points


def car2cyl(r: ArrayLike) -> jnp.ndarray:
    """Convert cartesian ``(x, y, z)`` to cylindrical ``(rho, phi, z)``.

    Port of ``treams.special.car2cyl`` (_coord.pyx:11-16).

    Args:
        r: Real array with trailing axis of size 3.

    Returns:
        Array of the same shape holding ``(rho, phi, z)``.
    """
    x, y, z = _split(_real(r))
    return jnp.stack([jnp.hypot(x, y), jnp.arctan2(y, x), z], -1)


def car2pol(r: ArrayLike) -> jnp.ndarray:
    """Convert cartesian ``(x, y)`` to polar ``(rho, phi)``.

    Port of ``treams.special.car2pol`` (_coord.pyx:19-23).

    Args:
        r: Real array with trailing axis of size 2.

    Returns:
        Array of the same shape holding ``(rho, phi)``.
    """
    x, y = _split(_real(r))
    return jnp.stack([jnp.hypot(x, y), jnp.arctan2(y, x)], -1)


def car2sph(r: ArrayLike) -> jnp.ndarray:
    """Convert cartesian ``(x, y, z)`` to spherical ``(r, theta, phi)``.

    Port of ``treams.special.car2sph`` (_coord.pyx:26-32). ``theta`` is the polar angle
    measured from +z, ``phi`` the azimuth in ``(-pi, pi]``.

    Args:
        r: Real array with trailing axis of size 3.

    Returns:
        Array of the same shape holding ``(r, theta, phi)``.
    """
    x, y, z = _split(_real(r))
    xy = jnp.hypot(x, y)
    return jnp.stack([jnp.hypot(xy, z), jnp.arctan2(xy, z), jnp.arctan2(y, x)], -1)


def cyl2car(r: ArrayLike) -> jnp.ndarray:
    """Convert cylindrical ``(rho, phi, z)`` to cartesian ``(x, y, z)``.

    Port of ``treams.special.cyl2car`` (_coord.pyx:35-40).

    Args:
        r: Real array with trailing axis of size 3.

    Returns:
        Array of the same shape holding ``(x, y, z)``.
    """
    rho, phi, z = _split(_real(r))
    return jnp.stack([rho * jnp.cos(phi), rho * jnp.sin(phi), z], -1)


def cyl2sph(r: ArrayLike) -> jnp.ndarray:
    """Convert cylindrical ``(rho, phi, z)`` to spherical ``(r, theta, phi)``.

    Port of ``treams.special.cyl2sph`` (_coord.pyx:43-49).

    Args:
        r: Real array with trailing axis of size 3.

    Returns:
        Array of the same shape holding ``(r, theta, phi)``.
    """
    rho, phi, z = _split(_real(r))
    return jnp.stack([jnp.hypot(rho, z), jnp.arctan2(rho, z), phi], -1)


def pol2car(r: ArrayLike) -> jnp.ndarray:
    """Convert polar ``(rho, phi)`` to cartesian ``(x, y)``.

    Port of ``treams.special.pol2car`` (_coord.pyx:52-56).

    Args:
        r: Real array with trailing axis of size 2.

    Returns:
        Array of the same shape holding ``(x, y)``.
    """
    rho, phi = _split(_real(r))
    return jnp.stack([rho * jnp.cos(phi), rho * jnp.sin(phi)], -1)


def sph2car(r: ArrayLike) -> jnp.ndarray:
    """Convert spherical ``(r, theta, phi)`` to cartesian ``(x, y, z)``.

    Port of ``treams.special.sph2car`` (_coord.pyx:59-64).

    Args:
        r: Real array with trailing axis of size 3.

    Returns:
        Array of the same shape holding ``(x, y, z)``.
    """
    rad, theta, phi = _split(_real(r))
    rho = rad * jnp.sin(theta)
    return jnp.stack([rho * jnp.cos(phi), rho * jnp.sin(phi), rad * jnp.cos(theta)], -1)


def sph2cyl(r: ArrayLike) -> jnp.ndarray:
    """Convert spherical ``(r, theta, phi)`` to cylindrical ``(rho, phi, z)``.

    Port of ``treams.special.sph2cyl`` (_coord.pyx:67-72).

    Args:
        r: Real array with trailing axis of size 3.

    Returns:
        Array of the same shape holding ``(rho, phi, z)``.
    """
    rad, theta, phi = _split(_real(r))
    return jnp.stack([rad * jnp.sin(theta), phi, rad * jnp.cos(theta)], -1)


# -------------------------------------------------------------------------- vectors


def _vec(v, r):
    v = jnp.asarray(v)
    v = v.astype(jnp.result_type(v.dtype, float))
    return _split(v), _split(_real(r))


def vcar2pol(v: ArrayLike, r: ArrayLike) -> jnp.ndarray:
    """Convert a vector from the cartesian to the polar basis (2d).

    Port of ``treams.special.vcar2pol`` (_coord.pyx:81-87):
    ``v_rho = cos(phi) v_x + sin(phi) v_y``, ``v_phi = -sin(phi) v_x + cos(phi) v_y``.

    Args:
        v: Real or complex vector ``(v_x, v_y)`` (trailing axis 2).
        r: Real cartesian position ``(x, y)``. Broadcasts with ``v``.

    Returns:
        ``(v_rho, v_phi)`` with the broadcast shape.
    """
    (vx, vy), (x, y) = _vec(v, r)
    phi = jnp.arctan2(y, x)
    c, s = jnp.cos(phi), jnp.sin(phi)
    return jnp.stack([c * vx + s * vy, c * vy - s * vx], -1)


def vcar2cyl(v: ArrayLike, r: ArrayLike) -> jnp.ndarray:
    """Convert a vector from the cartesian to the cylindrical basis.

    Port of ``treams.special.vcar2cyl`` (_coord.pyx:75-78).

    Args:
        v: Real or complex vector ``(v_x, v_y, v_z)`` (trailing axis 3).
        r: Real cartesian position ``(x, y, z)``. Broadcasts with ``v``.

    Returns:
        ``(v_rho, v_phi, v_z)`` with the broadcast shape.
    """
    (vx, vy, vz), (x, y, _) = _vec(v, r)
    phi = jnp.arctan2(y, x)
    c, s = jnp.cos(phi), jnp.sin(phi)
    return jnp.stack(jnp.broadcast_arrays(c * vx + s * vy, c * vy - s * vx, vz), -1)


def vcar2sph(v: ArrayLike, r: ArrayLike) -> jnp.ndarray:
    """Convert a vector from the cartesian to the spherical basis.

    Port of ``treams.special.vcar2sph`` (_coord.pyx:90-99).

    Args:
        v: Real or complex vector ``(v_x, v_y, v_z)`` (trailing axis 3).
        r: Real cartesian position ``(x, y, z)``. Broadcasts with ``v``.

    Returns:
        ``(v_r, v_theta, v_phi)`` with the broadcast shape.
    """
    (vx, vy, vz), (x, y, z) = _vec(v, r)
    xy = jnp.hypot(x, y)
    theta, phi = jnp.arctan2(xy, z), jnp.arctan2(y, x)
    ct, st, cp, sp = jnp.cos(theta), jnp.sin(theta), jnp.cos(phi), jnp.sin(phi)
    hor = vx * cp + vy * sp
    return jnp.stack([st * hor + vz * ct, ct * hor - vz * st, vy * cp - vx * sp], -1)


def vcyl2car(v: ArrayLike, r: ArrayLike) -> jnp.ndarray:
    """Convert a vector from the cylindrical to the cartesian basis.

    Port of ``treams.special.vcyl2car`` (_coord.pyx:102-105).

    Args:
        v: Real or complex vector ``(v_rho, v_phi, v_z)`` (trailing axis 3).
        r: Real cylindrical position ``(rho, phi, z)``. Broadcasts with ``v``.

    Returns:
        ``(v_x, v_y, v_z)`` with the broadcast shape.
    """
    (vr, vp, vz), (_, phi, _) = _vec(v, r)
    c, s = jnp.cos(phi), jnp.sin(phi)
    return jnp.stack(jnp.broadcast_arrays(c * vr - s * vp, c * vp + s * vr, vz), -1)


def vcyl2sph(v: ArrayLike, r: ArrayLike) -> jnp.ndarray:
    """Convert a vector from the cylindrical to the spherical basis.

    Port of ``treams.special.vcyl2sph`` (_coord.pyx:108-115).

    Args:
        v: Real or complex vector ``(v_rho, v_phi, v_z)`` (trailing axis 3).
        r: Real cylindrical position ``(rho, phi, z)``. Broadcasts with ``v``.

    Returns:
        ``(v_r, v_theta, v_phi)`` with the broadcast shape.
    """
    (vr, vp, vz), (rho, _, z) = _vec(v, r)
    theta = jnp.arctan2(rho, z)
    c, s = jnp.cos(theta), jnp.sin(theta)
    return jnp.stack(jnp.broadcast_arrays(s * vr + c * vz, c * vr - s * vz, vp), -1)


def vpol2car(v: ArrayLike, r: ArrayLike) -> jnp.ndarray:
    """Convert a vector from the polar to the cartesian basis (2d).

    Port of ``treams.special.vpol2car`` (_coord.pyx:118-122).

    Args:
        v: Real or complex vector ``(v_rho, v_phi)`` (trailing axis 2).
        r: Real polar position ``(rho, phi)``. Broadcasts with ``v``.

    Returns:
        ``(v_x, v_y)`` with the broadcast shape.
    """
    (vr, vp), (_, phi) = _vec(v, r)
    c, s = jnp.cos(phi), jnp.sin(phi)
    return jnp.stack([c * vr - s * vp, c * vp + s * vr], -1)


def vsph2car(v: ArrayLike, r: ArrayLike) -> jnp.ndarray:
    """Convert a vector from the spherical to the cartesian basis.

    Port of ``treams.special.vsph2car`` (_coord.pyx:125-131).

    Args:
        v: Real or complex vector ``(v_r, v_theta, v_phi)`` (trailing axis 3).
        r: Real spherical position ``(r, theta, phi)``. Broadcasts with ``v``.

    Returns:
        ``(v_x, v_y, v_z)`` with the broadcast shape.
    """
    (vr, vt, vp), (_, theta, phi) = _vec(v, r)
    ct, st, cp, sp = jnp.cos(theta), jnp.sin(theta), jnp.cos(phi), jnp.sin(phi)
    hor = st * vr + ct * vt
    return jnp.stack([cp * hor - sp * vp, sp * hor + cp * vp, ct * vr - st * vt], -1)


def vsph2cyl(v: ArrayLike, r: ArrayLike) -> jnp.ndarray:
    """Convert a vector from the spherical to the cylindrical basis.

    Port of ``treams.special.vsph2cyl`` (_coord.pyx:134-139).

    Args:
        v: Real or complex vector ``(v_r, v_theta, v_phi)`` (trailing axis 3).
        r: Real spherical position ``(r, theta, phi)``. Broadcasts with ``v``.

    Returns:
        ``(v_rho, v_phi, v_z)`` with the broadcast shape.
    """
    (vr, vt, vp), (_, theta, _) = _vec(v, r)
    c, s = jnp.cos(theta), jnp.sin(theta)
    return jnp.stack(jnp.broadcast_arrays(s * vr + c * vt, vp, c * vr - s * vt), -1)
