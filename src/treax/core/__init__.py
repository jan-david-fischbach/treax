"""High-level, treams-compatible API (epic E6).

All objects are ``equinox.Module`` PyTrees: mode indices and alignments are static,
``k0`` (shape ``(K,)``), positions, lattice vectors and material parameters are
dynamic (ADR-003).
"""

from treax.core._bases import (
    BasisSet,
    CylindricalWaveBasis,
    PlaneWaveBasis,
    PlaneWaveBasisByComp,
    PlaneWaveBasisByUnitVector,
    SphericalWaveBasis,
)
from treax.core._fields import (
    BField,
    DField,
    EField,
    FField,
    FieldOperator,
    GField,
    HField,
    bfield,
    dfield,
    efield,
    ffield,
    gfield,
    hfield,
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
from treax.core._smatrix import (
    SMatrices,
    SMatrix,
    chirality_density,
    poynting_avg_z,
)
from treax.core._tmatrix import (
    TMatrix,
    TMatrixC,
    cylindrical_wave,
    plane_wave,
    plane_wave_angle,
    spherical_wave,
)

__all__ = [
    "BField",
    "DField",
    "EField",
    "FField",
    "FieldOperator",
    "GField",
    "HField",
    "bfield",
    "dfield",
    "efield",
    "ffield",
    "gfield",
    "hfield",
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
    "chirality_density",
    "cylindrical_wave",
    "expand",
    "expandlattice",
    "permute",
    "plane_wave",
    "plane_wave_angle",
    "poynting_avg_z",
    "rotate",
    "solve",
    "spherical_wave",
    "translate",
    "BasisSet",
    "CylindricalWaveBasis",
    "Lattice",
    "Material",
    "PlaneWaveBasis",
    "PlaneWaveBasisByComp",
    "PlaneWaveBasisByUnitVector",
    "SMatrices",
    "SMatrix",
    "SphericalWaveBasis",
    "TMatrix",
    "TMatrixC",
    "WaveVector",
]
