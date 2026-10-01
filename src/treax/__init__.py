"""treax: JAX port of treams.

T-matrix based scattering computations in JAX with GPU support, automatic
differentiation and a low-level wavenumber batch axis (see docs/ARCHITECTURE.md).

Importing treax enables 64-bit precision in JAX (``jax_enable_x64``), because all
kernels are validated against treams in float64/complex128 (see ADR-004).
"""

import jax

jax.config.update("jax_enable_x64", True)

from treax import misc, special  # noqa: E402
from treax.core import (  # noqa: E402
    BasisSet,
    CylindricalWaveBasis,
    Lattice,
    Material,
    PlaneWaveBasis,
    PlaneWaveBasisByComp,
    PlaneWaveBasisByUnitVector,
    SphericalWaveBasis,
    WaveVector,
)

__all__ = [
    "BasisSet",
    "CylindricalWaveBasis",
    "Lattice",
    "Material",
    "PlaneWaveBasis",
    "PlaneWaveBasisByComp",
    "PlaneWaveBasisByUnitVector",
    "SphericalWaveBasis",
    "WaveVector",
    "misc",
    "special",
]
