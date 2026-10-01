"""High-level, treams-compatible API (epic E6).

All objects are ``equinox.Module`` PyTrees: mode indices and alignments are static,
``k0`` (shape ``(K,)``), positions, lattice vectors and material parameters are
dynamic (ADR-003). Planned next: bases, the ``PhysicsArray`` replacement, operators,
``TMatrix``, ``TMatrixC``, ``SMatrix``, ``SMatrices``.
"""

from treax.core._lattice import Lattice, WaveVector
from treax.core._material import Material

__all__ = ["Lattice", "Material", "WaveVector"]
