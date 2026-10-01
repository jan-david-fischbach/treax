"""Skeleton of the layer-3 PyTree types (ADR-003, spike E1.2 / issue #15).

This module fixed the *design* of the high-level data structures. The bases now live
in ``core/_bases.py`` (#53) and ``PhysicsArray`` in ``core/_physicsarray.py`` (#54);
they are re-exported here. The toy ``TMatrix`` below is kept for the E1.2 spike
(``benchmarks/spikes/e1_2_pytrees``); the port is ``treax.TMatrix``
(``core/_tmatrix.py``, #57).

Design (see ``docs/adr/003-pytrees.md``):

* Every type is an ``equinox.Module``, hence a PyTree usable with plain ``jax.jit``,
  ``jax.grad`` and ``jax.vmap``.
* Everything that fixes shapes or index structure is **static** (part of the treedef,
  compared at trace time): mode indices (``HashableArray``), ``poltype``,
  ``modetype``.
* Everything continuous is **dynamic** (a leaf, differentiable): ``k0`` of shape
  ``(K,)``, the positions of a basis and the matrix data ``(K, N, N)``.
* Positions live inside the basis (as in treams), as a dynamic field. Metadata checks
  on ``@``/``solve`` compare only the static part of a basis (its modes); positions
  are data and are not compared (they may be tracers).
* Static mode indices are wrapped in :class:`HashableArray`, a read-only NumPy array
  with a hash computed once at construction. Hashing is O(1) per ``jit`` dispatch;
  equality has an identity fast path and is otherwise one ``np.array_equal``.

treams references: ``util.py:484`` (AnnotatedArray), ``_core.py:76`` (bases),
``_core.py:1129`` (PhysicsDict), ``_core.py:1198`` (PhysicsArray),
``_operators.py:72`` (Operator).
"""

from __future__ import annotations

import jax.numpy as jnp

from treax.core._bases import SphericalWaveBasis
from treax.core._physicsarray import PhysicsArray, solve
from treax.core._util import HashableArray

__all__ = [
    "HashableArray",
    "PhysicsArray",
    "SphericalWaveBasis",
    "TMatrix",
    "solve",
]


class TMatrix(PhysicsArray):
    """Toy T-matrix on top of :class:`PhysicsArray` (full port in #57).

    Axis 0 holds singular (scattered) modes, axis 1 regular (incident) modes, as in
    treams (``_tmatrix.py:87``).
    """

    @classmethod
    def from_diagonal(cls, coeffs, k0, basis, poltype="helicity") -> TMatrix:
        """Diagonal T-matrix from per-mode coefficients.

        Args:
            coeffs: ``(K, N)`` coefficients (e.g. Mie coefficients per mode).
            k0: ``(K,)`` wave numbers.
            basis: Spherical wave basis of length ``N``.
            poltype: Polarization type.
        """
        coeffs = jnp.asarray(coeffs)
        data = coeffs[..., :, None] * jnp.eye(coeffs.shape[-1], dtype=coeffs.dtype)
        return cls(data, k0, basis, poltype, ("singular", "regular"))

    def interacted(self, coupling: PhysicsArray) -> PhysicsArray:
        """Solve the multiple scattering problem ``(1 - T C)^{-1} T``.

        Args:
            coupling: ``(K, N, N)`` translation of singular into regular modes between
                different origins (annotated ``("regular", "singular")``). A real
                implementation computes it from the basis positions (#55).
        """
        tc = self @ coupling
        eye = jnp.eye(tc.shape[-1], dtype=tc.data.dtype)
        return solve(tc._with(eye - tc.data, [tc._axes(0), tc._axes(1)]), self)
