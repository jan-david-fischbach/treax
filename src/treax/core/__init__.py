"""High-level, treams-compatible API (epic E6).

Planned: ``Material``, ``Lattice``, ``WaveVector``, bases (``SphericalWaveBasis`` ...),
the ``PhysicsArray`` replacement, operators, ``TMatrix``, ``TMatrixC``, ``SMatrix``,
``SMatrices``. All objects are ``equinox.Module`` PyTrees: mode indices are static,
``k0`` (shape ``(K,)``), positions and material parameters are dynamic (ADR-003).
"""
