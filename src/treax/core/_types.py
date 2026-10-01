"""Skeleton of the layer-3 PyTree types (ADR-003, spike E1.2 / issue #15).

This module fixes the *design* of the high-level data structures; it is a minimal
working skeleton, not the full port. The full implementations belong to
#53 (bases, ``core/_bases.py``), #54 (PhysicsArray, ``core/_physicsarray.py``) and
#57 (TMatrix, ``core/_tmatrix.py``), which should move the code out of this file.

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

import equinox as eqx
import jax
import jax.numpy as jnp

from treax.core._bases import BasisSet, SphericalWaveBasis
from treax.core._util import HashableArray

__all__ = [
    "HashableArray",
    "PhysicsArray",
    "SphericalWaveBasis",
    "TMatrix",
    "solve",
]


def _as_float_array(x):
    """Convert to a JAX array with an inexact dtype, keeping tracers and dtypes."""
    x = jnp.asarray(x)
    if not jnp.issubdtype(x.dtype, jnp.inexact):
        x = x.astype(jnp.result_type(float))
    return x


def _merge(name, a, b):
    """Merge one static annotation of two contracted axes; ``None`` is a wildcard."""
    if a is None:
        return b
    if b is None or a == b:
        return a
    raise ValueError(f"incompatible '{name}' on contracted axes: {a!r} vs {b!r}")


def _merge_basis(a, b):
    if a is None:
        return b
    if b is None or a.compatible(b):
        return a
    raise ValueError("incompatible 'basis' (modes) on contracted axes")


def _norm_tuple(val, ndim):
    if not isinstance(val, tuple):
        val = (val,) * ndim
    if len(val) != ndim:
        raise ValueError(f"expected {ndim} per-axis annotations, got {len(val)}")
    return val


class PhysicsArray(eqx.Module):
    """K-batched array with per-axis physics metadata (replaces treams' PhysicsArray).

    ``data`` has shape ``(K, *shape)``; the annotations describe the axes of
    ``shape`` (not the ``K`` axis). Contrary to treams there is no
    ``__array_ufunc__`` propagation: supported operations are explicit
    (``@``, ``inv``, ``solve``, ``+``/``-``, indexing by modes). Incompatible
    static metadata on contracted axes raises ``ValueError`` at trace time (treams
    only warns, ``util.py:298``).

    Attributes:
        data: ``(K, *shape)`` array (dynamic).
        k0: ``(K,)`` vacuum wave number (dynamic) or ``None``.
        basis: Per-axis basis or ``None`` (a PyTree: its positions are dynamic).
        poltype: Per-axis polarization type (static).
        modetype: Per-axis mode type, e.g. ``"regular"``/``"singular"`` (static).
    """

    data: jax.Array
    k0: jax.Array | None
    basis: tuple
    poltype: tuple = eqx.field(static=True)
    modetype: tuple = eqx.field(static=True)

    def __init__(self, data, k0=None, basis=None, poltype=None, modetype=None):
        """Create an annotated array.

        Args:
            data: ``(K, *shape)`` array.
            k0: ``(K,)`` wave numbers; scalars are promoted to ``(1,)`` (ADR-001).
            basis: A basis for all axes, or a tuple with one entry per axis.
            poltype: ``str`` for all axes or a per-axis tuple.
            modetype: ``str`` for all axes or a per-axis tuple.
        """
        data = jnp.asarray(data)
        if data.ndim < 2:
            raise ValueError("data must have a leading K axis and at least one axis")
        ndim = data.ndim - 1
        if k0 is not None:
            k0 = jnp.atleast_1d(_as_float_array(k0))
            if k0.ndim != 1 or k0.shape[0] not in (1, data.shape[0]):
                raise ValueError(f"k0 of shape {k0.shape} does not match K axis")
        basis = _norm_tuple(basis, ndim)
        for b, n in zip(basis, data.shape[1:], strict=True):
            if b is not None and len(b) != n:
                raise ValueError(f"basis of length {len(b)} on axis of size {n}")
        self.data = data
        self.k0 = k0
        self.basis = basis
        self.poltype = _norm_tuple(poltype, ndim)
        self.modetype = _norm_tuple(modetype, ndim)

    @property
    def ndim(self) -> int:
        """Number of annotated axes (excluding K)."""
        return self.data.ndim - 1

    @property
    def shape(self) -> tuple:
        """Shape of the annotated axes (excluding K)."""
        return self.data.shape[1:]

    def _axes(self, i):
        return self.basis[i], self.poltype[i], self.modetype[i]

    def _with(self, data, axes, k0=None):
        basis, poltype, modetype = (tuple(a[j] for a in axes) for j in range(3))
        return PhysicsArray(
            data, self.k0 if k0 is None else k0, basis, poltype, modetype
        )

    @staticmethod
    def _contract(ax_a, ax_b):
        return (
            _merge_basis(ax_a[0], ax_b[0]),
            _merge("poltype", ax_a[1], ax_b[1]),
            _merge("modetype", ax_a[2], ax_b[2]),
        )

    def __matmul__(self, other):
        """Matrix product over the last axis of ``self`` and first axis of ``other``.

        Static metadata of the contracted axes must agree (``None`` matches
        anything). The result keeps the uncontracted annotations and ``self.k0``.
        """
        if not isinstance(other, PhysicsArray):
            other = PhysicsArray(other)
        self._contract(self._axes(-1), other._axes(0))
        a, b = self.data, other.data
        if other.ndim == 1:
            data = (a @ b[..., None])[..., 0]
        elif self.ndim == 1:
            data = (a[..., None, :] @ b)[..., 0, :]
        else:
            data = a @ b
        axes = [self._axes(i) for i in range(self.ndim - 1)]
        axes += [other._axes(i) for i in range(1, other.ndim)]
        return self._with(data, axes, self.k0 if self.k0 is not None else other.k0)

    def __rmatmul__(self, other):
        return PhysicsArray(other) @ self

    def _elementwise(self, other, op):
        if isinstance(other, PhysicsArray):
            for i in range(self.ndim):
                self._contract(self._axes(i), other._axes(i))
            other = other.data
        return self._with(
            op(self.data, other), [self._axes(i) for i in range(self.ndim)]
        )

    def __add__(self, other):
        return self._elementwise(other, jnp.add)

    def __sub__(self, other):
        return self._elementwise(other, jnp.subtract)

    def __mul__(self, other):
        return self._elementwise(other, jnp.multiply)

    @property
    def inv(self) -> PhysicsArray:
        """Matrix inverse over the two annotated axes; the axis annotations swap."""
        if self.ndim != 2:
            raise ValueError("inv needs exactly two annotated axes")
        return self._with(jnp.linalg.inv(self.data), [self._axes(1), self._axes(0)])

    @property
    def T(self) -> PhysicsArray:  # noqa: N802
        """Transpose of the annotated axes (K stays in front)."""
        perm = (0, *range(self.data.ndim - 1, 0, -1))
        axes = [self._axes(i) for i in reversed(range(self.ndim))]
        return self._with(jnp.transpose(self.data, perm), axes)

    def __getitem__(self, key) -> PhysicsArray:
        """Select modes per axis.

        ``key`` is a tuple with one entry per annotated axis (a single entry is allowed
        for 1-d arrays). An entry is ``slice(None)``/``None`` (keep the axis) or a
        basis whose modes are a subset of the axis basis. Indices are computed on the
        host from static data, so this works under ``jit``.
        """
        if not isinstance(key, tuple):
            key = (key,)
        key = key + (slice(None),) * (self.ndim - len(key))
        data = self.data
        basis = list(self.basis)
        for i, sel in enumerate(key):
            if sel is None or (isinstance(sel, slice) and sel == slice(None)):
                continue
            if not isinstance(sel, BasisSet):
                raise TypeError("index with a basis (static mode selection)")
            if basis[i] is None:
                raise ValueError(f"axis {i} has no basis to index")
            idx = basis[i].index(sel)
            data = jnp.take(data, idx, axis=i + 1)
            basis[i] = basis[i][idx]
        return PhysicsArray(data, self.k0, tuple(basis), self.poltype, self.modetype)


def solve(a: PhysicsArray, b: PhysicsArray) -> PhysicsArray:
    """Solve ``a @ x = b`` batched over K (``util.py:1114``).

    The first axes of ``a`` and ``b`` are contracted and must agree. The result is
    annotated with the second axis of ``a`` and the remaining axes of ``b``.
    """
    if not isinstance(b, PhysicsArray):
        b = PhysicsArray(b)
    if a.ndim != 2:
        raise ValueError("a needs exactly two annotated axes")
    PhysicsArray._contract(a._axes(0), b._axes(0))
    if b.ndim == 1:
        data = jnp.linalg.solve(a.data, b.data[..., None])[..., 0]
    else:
        data = jnp.linalg.solve(a.data, b.data)
    axes = [a._axes(1)] + [b._axes(i) for i in range(1, b.ndim)]
    return a._with(data, axes)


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
