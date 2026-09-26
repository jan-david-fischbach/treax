"""Scattering coefficients (port of treams/coeffs.pyx). Issues E5.5-E5.7.

Planned: ``mie`` (multilayer sphere), ``mie_cyl`` (multilayer cylinder), ``fresnel``.
Batched over the leading ``K`` axis; the per-layer transfer matrices are small dense
blocks, so batching uses ``jnp.einsum``/``jnp.linalg.solve`` over ``(K, ...)``.
"""
