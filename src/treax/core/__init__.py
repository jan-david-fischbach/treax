"""High-level, treams-compatible API (epic E6).

All objects are ``equinox.Module`` PyTrees: mode indices and alignments are static,
``k0`` (shape ``(K,)``), positions, lattice vectors and material parameters are
dynamic (ADR-003). Planned next: field operators, ``expand``/``expandlattice``,
``TMatrix``, ``TMatrixC``, ``SMatrix``, ``SMatrices``.
"""

from treax.core._bases import (
    BasisSet,
    CylindricalWaveBasis,
    PlaneWaveBasis,
    PlaneWaveBasisByComp,
    PlaneWaveBasisByUnitVector,
    SphericalWaveBasis,
)
from treax.core._lattice import Lattice, WaveVector
from treax.core._material import Material
from treax.core._operators import (
    ChangePoltype,
    Expand,
    ExpandLattice,
    Operator,
    OperatorAttribute,
    Permute,
    Rotate,
    Translate,
    changepoltype,
    expand,
    expandlattice,
    permute,
    rotate,
    translate,
)
from treax.core._physicsarray import PhysicsArray, solve

__all__ = [
    "ChangePoltype",
    "Expand",
    "ExpandLattice",
    "Operator",
    "OperatorAttribute",
    "Permute",
    "PhysicsArray",
    "Rotate",
    "Translate",
    "changepoltype",
    "expand",
    "expandlattice",
    "permute",
    "rotate",
    "solve",
    "translate",
    "BasisSet",
    "CylindricalWaveBasis",
    "Lattice",
    "Material",
    "PlaneWaveBasis",
    "PlaneWaveBasisByComp",
    "PlaneWaveBasisByUnitVector",
    "SphericalWaveBasis",
    "WaveVector",
]
