"""Scattering coefficients (port of treams/coeffs.pyx). Issues E5.5-E5.7.

Planned: ``mie`` (multilayer sphere), ``mie_cyl`` (multilayer cylinder). Available:
``fresnel`` (#50). Batched over the leading ``K`` axis; the per-layer transfer
matrices are small dense blocks, so batching uses ``jnp.einsum``/``jnp.linalg.solve``
over ``(K, ...)``.
"""

import jax.numpy as jnp
from jax.typing import ArrayLike

__all__ = ["fresnel"]


def fresnel(ks: ArrayLike, kzs: ArrayLike, zs: ArrayLike) -> jnp.ndarray:
    """Fresnel coefficients of a planar interface between two (chiral) media.

    Port of ``treams.coeffs.fresnel`` (``treams/coeffs.pyx:296-418``, ``_fresnel``),
    in the helicity basis: medium ``i`` (0 below, 1 above the interface) has the
    wave numbers ``ks[i, p]`` and z components ``kzs[i, p]`` for the two helicities
    ``p`` and the relative impedance ``zs[i]``.

    Args:
        ks: Wave numbers ``(..., 2, 2)`` (side, helicity), real or complex.
        kzs: z components of the wave vectors ``(..., 2, 2)``.
        zs: Relative impedances ``(..., 2)``.

    Returns:
        ``(..., 2, 2, 2, 2)``: ``[out side, in side, out helicity, in helicity]``, the
        transmission (``[i, i]``) and reflection (``[1 - i, i]``) coefficients for
        incidence from side ``i``, as treams. Leading axes (e.g. ``K``) broadcast.
    """
    ks, kzs, zs = jnp.asarray(ks), jnp.asarray(kzs), jnp.asarray(zs)
    dtype = jnp.result_type(ks.dtype, kzs.dtype, zs.dtype, float)
    ks, kzs, zs = ks.astype(dtype), kzs.astype(dtype), zs.astype(dtype)
    shape = jnp.broadcast_shapes(ks.shape[:-2], kzs.shape[:-2], zs.shape[:-1])
    k = jnp.broadcast_to(ks, shape + (2, 2))
    kz = jnp.broadcast_to(kzs, shape + (2, 2))
    z = jnp.broadcast_to(zs, shape + (2,))

    def K(i, p):  # noqa: N802
        return k[..., i, p]

    def KZ(i, p):  # noqa: N802
        return kz[..., i, p]

    def Z(i):  # noqa: N802
        return z[..., i]

    ap = [K(i, 0) * KZ(i, 1) + K(i, 1) * KZ(i, 0) for i in (0, 1)]
    am = [K(i, 0) * KZ(i, 1) - K(i, 1) * KZ(i, 0) for i in (0, 1)]
    bp = K(0, 1) * KZ(1, 1) + K(1, 1) * KZ(0, 1)
    cp = K(0, 0) * KZ(1, 0) + K(1, 0) * KZ(0, 0)
    zd = Z(0) - Z(1)
    zp = 4 * Z(0) * Z(1)
    pref = 1 / (zd * zd * ap[0] * ap[1] + zp * bp * cp)
    res = [[[[None] * 2 for _ in range(2)] for _ in range(2)] for _ in range(2)]
    for i in (0, 1):
        j = 1 - i
        t = Z(j) * 4 * pref
        res[i][i][0][0] = (Z(0) + Z(1)) * K(j, 0) * KZ(i, 0) * bp * t
        res[i][i][0][1] = (
            -(
                (Z(i) - Z(j))
                * K(j, 0)
                * KZ(i, 1)
                * (K(j, 1) * KZ(i, 0) - K(i, 0) * KZ(j, 1))
            )
            * t
        )
        res[i][i][1][0] = (
            -(
                (Z(i) - Z(j))
                * K(j, 1)
                * KZ(i, 0)
                * (K(j, 0) * KZ(i, 1) - K(i, 1) * KZ(j, 0))
            )
            * t
        )
        res[i][i][1][1] = (Z(0) + Z(1)) * K(j, 1) * KZ(i, 1) * cp * t
        res[j][i][0][0] = (
            -zd * zd * am[i] * ap[j]
            - zp * bp * (K(i, 0) * KZ(j, 0) - K(j, 0) * KZ(i, 0))
        ) * pref
        zz = 2 * (Z(j) * Z(j) - Z(i) * Z(i))
        res[j][i][0][1] = -(zz * K(i, 0) * KZ(i, 1) * ap[j]) * pref
        res[j][i][1][0] = -(zz * K(i, 1) * KZ(i, 0) * ap[j]) * pref
        res[j][i][1][1] = (
            zd * zd * am[i] * ap[j]
            - zp * cp * (K(i, 1) * KZ(j, 1) - K(j, 1) * KZ(i, 1))
        ) * pref
    return jnp.stack(
        [
            jnp.stack(
                [
                    jnp.stack([jnp.stack(res[a][b][c], -1) for c in (0, 1)], -2)
                    for b in (0, 1)
                ],
                -3,
            )
            for a in (0, 1)
        ],
        -4,
    )
