"""K-batched annotated array (replaces treams' ``PhysicsArray``, #54).

Port of the annotation semantics of ``treams.util.AnnotatedArray`` (util.py:484) and
``treams.PhysicsArray`` (_core.py:1198) as an explicit equinox Module (ADR-003):

* ``data`` has shape ``(K, *shape)``. The annotations describe the axes of ``shape``.
  ``k0`` is shared by all axes and has shape ``(K,)`` (ADR-001).
* Each annotated axis can carry ``basis``, ``poltype``, ``modetype``, ``material``,
  ``lattice`` and ``kpar``. ``poltype`` and ``modetype`` are static strings; bases,
  materials, lattices and wave vectors are PyTrees whose continuous parts are dynamic.
* There is no ``__array_ufunc__`` propagation. The supported operations are explicit:
  ``@``, :func:`solve`, ``+ - * /``, negation, ``conj``, ``inv``, ``T`` and indexing.
  The annotations of contracted or aligned axes are merged: ``None`` is a wildcard and a
  conflict raises ``ValueError`` (treams only warns, util.py:298). Bases are compared
  by their static part (``BasisSet.compatible``), never by positions; materials,
  lattices and wave vectors are compared by value when they are concrete.
* Reading an annotation returns one value if all axes agree and a tuple otherwise, like
  treams (util.py:601); the per-axis tuples are the fields ``bases``, ``poltypes``,
  ``modetypes``, ``materials``, ``lattices`` and ``kpars``.
"""

from __future__ import annotations

from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from treax.core._bases import BasisSet
from treax.core._lattice import Lattice, WaveVector
from treax.core._material import Material
from treax.core._util import as_inexact

__all__ = ["PhysicsArray", "solve"]

#: Annotation names in treams' order (``PhysicsDict.properties``, _core.py:1148), with
#: the field holding the per-axis tuple.
NAMES = {
    "basis": "bases",
    "kpar": "kpars",
    "lattice": "lattices",
    "material": "materials",
    "modetype": "modetypes",
    "poltype": "poltypes",
}
_STATIC = ("modetype", "poltype")


def _cast(name, val):
    """Cast an annotation like ``PhysicsDict.__setitem__`` (_core.py:1176)."""
    if val is None:
        return None
    if name == "basis":
        if not isinstance(val, BasisSet):
            raise TypeError("'basis' must be BasisSet")
        return val
    if name in _STATIC:
        if not isinstance(val, str):
            raise TypeError(f"'{name}' must be a string")
        return val
    cls = {"kpar": WaveVector, "lattice": Lattice, "material": Material}[name]
    return val if isinstance(val, cls) else cls(val)


def _per_axis(name, val, ndim):
    """Per-axis tuple; a shorter tuple is aligned at the last axis (util.py:267)."""
    if not isinstance(val, tuple):
        val = (val,) * ndim
    if len(val) > ndim:
        raise ValueError(f"'{name}' has {len(val)} entries for {ndim} axes")
    val = (None,) * (ndim - len(val)) + val
    return tuple(_cast(name, v) for v in val)


def _equal(a, b) -> bool:
    """Whether two annotation values agree (structure only for traced values)."""
    if a is b:
        return True
    if isinstance(a, str) or isinstance(b, str):
        return a == b
    if isinstance(a, BasisSet):  # positions are data and not compared (ADR-003)
        return a.compatible(b)
    try:
        return bool(a == b)
    except ValueError:  # traced values: compare the static structure only
        return jax.tree_util.tree_structure(a) == jax.tree_util.tree_structure(b)


def _merge(name, a, b):
    """Merge one annotation of two contracted or aligned axes; ``None`` matches all."""
    if a is None:
        return b
    if b is None or _equal(a, b):
        return a
    # tangential wave vectors and lattices of different dimensions combine when they
    # agree where both are defined (treams only warns here, util.py:298)
    try:
        if isinstance(a, WaveVector) and isinstance(b, WaveVector):
            return a & b
        if isinstance(a, Lattice) and isinstance(b, Lattice):
            return a | b
    except ValueError:
        pass
    raise ValueError(f"incompatible '{name}' on contracted or aligned axes")


def _merge_axes(a: dict, b: dict) -> dict:
    return {n: _merge(n, a.get(n), b.get(n)) for n in NAMES}


def _provably_equal(a, b) -> bool:
    """Equal for sure: identical, equal strings/static bases or equal concrete values.

    Unlike :func:`_equal` (used to *check* contractions, lenient for tracers), two
    distinct traced values are not taken as equal, so reading an annotation gives the
    same answer under ``jit`` as outside of it whenever the values differ.
    """
    if a is b:
        return True
    if a is None or b is None or isinstance(a, str) or isinstance(b, str):
        return a == b
    if isinstance(a, BasisSet):
        return a.compatible(b)
    try:
        return bool(a == b)
    except ValueError:
        return False


def _collapse(vals):
    if vals and all(_provably_equal(vals[0], v) for v in vals[1:]):
        return vals[0]
    return vals


class PhysicsArray(eqx.Module):
    """K-batched array with per-axis physics annotations (_core.py:1198).

    Attributes:
        data: ``(K, *shape)`` array (dynamic).
        k0: ``(K,)`` vacuum wave number (dynamic) or ``None``.
        bases, materials, lattices, kpars: Per-axis tuples (PyTrees, may hold
            ``None``).
        poltypes, modetypes: Per-axis tuples of strings or ``None`` (static).
    """

    data: jax.Array
    k0: jax.Array | None
    bases: tuple
    materials: tuple
    lattices: tuple
    kpars: tuple
    poltypes: tuple = eqx.field(static=True)
    modetypes: tuple = eqx.field(static=True)

    __array_ufunc__: ClassVar[None] = None  # let NumPy defer to __rmatmul__ etc.

    def __init__(
        self,
        data,
        k0=None,
        basis=None,
        poltype=None,
        modetype=None,
        *,
        material=None,
        lattice=None,
        kpar=None,
    ):
        """Create an annotated array.

        Args:
            data: ``(K, *shape)`` array with at least one axis after ``K``.
            k0: ``(K,)`` wave numbers; scalars are promoted to ``(1,)`` (ADR-001).
            basis: A :class:`BasisSet` for all axes or a tuple (aligned at the last
                axis, missing leading entries are ``None``).
            poltype: ``"helicity"``/``"parity"`` for all axes or a tuple.
            modetype: e.g. ``"regular"``/``"singular"`` or ``"up"``/``"down"``.
            material: :class:`Material` (or tuple of parameters) for all axes, or a
                tuple of them.
            lattice: :class:`Lattice` (or its definition) or a tuple.
            kpar: :class:`WaveVector` (or its components) or a tuple.

        Raises:
            ValueError: if a basis does not match the length of its axis, ``k0`` does
                not match the ``K`` axis, or ``parity`` is combined with a chiral
                material (concrete values only).
            TypeError: if ``basis`` is not a :class:`BasisSet`.
        """
        data = jnp.asarray(data)
        if data.ndim < 2:
            raise ValueError("data must have a leading K axis and at least one axis")
        ndim = data.ndim - 1
        if k0 is not None:
            k0 = jnp.atleast_1d(as_inexact(k0))
            if k0.ndim != 1 or k0.shape[0] not in (1, data.shape[0]):
                raise ValueError(f"k0 of shape {k0.shape} does not match K axis")
        if isinstance(material, tuple) and not any(
            isinstance(m, Material | tuple | None) for m in material
        ):
            material = Material(material)  # a parameter tuple, not one per axis
        if isinstance(kpar, list):
            kpar = WaveVector(kpar)
        ann = {
            "basis": basis, "kpar": kpar, "lattice": lattice, "material": material,
            "modetype": modetype, "poltype": poltype,
        }  # fmt: skip
        ann = {n: _per_axis(n, v, ndim) for n, v in ann.items()}
        for b, n in zip(ann["basis"], data.shape[1:], strict=True):
            if b is not None and len(b) != n:
                raise ValueError(f"basis of length {len(b)} on axis of size {n}")
        self.data = data
        self.k0 = k0
        for name, field in NAMES.items():
            setattr(self, field, ann[name])
        self._check()

    def _check(self):
        """Physical consistency checks (_core.py:1278)."""
        for pol, mat in zip(self.poltypes, self.materials, strict=True):
            if pol == "parity" and mat is not None:
                try:
                    chiral = mat.ischiral
                except ValueError:  # traced material
                    continue
                if chiral:
                    msg = "poltype 'parity' not permitted for chiral material"
                    raise ValueError(msg)

    # ------------------------------------------------------------------ access

    @property
    def basis(self):
        """Basis of all axes (if they agree) or the per-axis tuple."""
        return _collapse(self.bases)

    @property
    def poltype(self):
        """Polarization type (one value if all axes agree, else a tuple)."""
        return _collapse(self.poltypes)

    @property
    def modetype(self):
        """Mode type (one value if all axes agree, else a tuple)."""
        return _collapse(self.modetypes)

    @property
    def material(self):
        """Material (one value if all axes agree, else a tuple)."""
        return _collapse(self.materials)

    @property
    def lattice(self):
        """Lattice (one value if all axes agree, else a tuple)."""
        return _collapse(self.lattices)

    @property
    def kpar(self):
        """Tangential wave vector (one value if all axes agree, else a tuple)."""
        return _collapse(self.kpars)

    @property
    def ndim(self) -> int:
        """Number of annotated axes (excluding K)."""
        return self.data.ndim - 1

    @property
    def shape(self) -> tuple:
        """Shape of the annotated axes (excluding K)."""
        return self.data.shape[1:]

    def _axes(self, i) -> dict:
        """Annotations of axis ``i`` as a dict."""
        return {n: getattr(self, f)[i] for n, f in NAMES.items()}

    def _with(self, data, axes, k0=None) -> PhysicsArray:
        """New array with ``data`` and per-axis annotation dicts ``axes``."""
        ann = {n: tuple(a.get(n) for a in axes) for n in NAMES}
        return PhysicsArray(
            data, self.k0 if k0 is None else k0, ann["basis"], ann["poltype"],
            ann["modetype"], material=ann["material"], lattice=ann["lattice"],
            kpar=ann["kpar"],
        )  # fmt: skip

    def __repr__(self) -> str:
        """Data and the annotations that are set (_core.py:1266)."""
        out = f"{self.__class__.__name__}(\n    data={self.data!r},"
        if self.k0 is not None:
            out += f"\n    k0={self.k0!r},"
        for name in NAMES:
            val = getattr(self, name)
            if val is not None and not (
                isinstance(val, tuple) and all(v is None for v in val)
            ):
                out += f"\n    {name}={val!r},"
        return out + "\n)"

    # -------------------------------------------------------------- operations

    def __matmul__(self, other) -> PhysicsArray:
        """Matrix product over the last axis of ``self`` and the first of ``other``.

        The annotations of the contracted axes must agree. Plain arrays have no ``K``
        axis (wrap them in a ``PhysicsArray`` to batch them). An annotation of the
        contracted axis that the other operand lacks on all of its axes is passed on to
        the result, as in treams (_core.py:1298).
        """
        if getattr(other, "_is_operator", False):
            return NotImplemented  # Operator.__rmatmul__ (util.py:1107)
        if not isinstance(other, PhysicsArray):
            return self._matmul_plain(jnp.asarray(other), right=True)
        _merge_axes(self._axes(-1), other._axes(0))
        data = _contract(self.data, other.data)
        axes = [self._axes(i) for i in range(self.ndim - 1)]
        axes += [other._axes(i) for i in range(1, other.ndim)]
        axes = _transparent(axes, self, other)
        k0 = self.k0 if self.k0 is not None else other.k0
        return self._with(data, axes, k0)

    def _matmul_plain(self, other, right):
        if other.ndim not in (1, 2):
            raise ValueError("plain operands of @ must be 1d or 2d (no K axis)")
        if right:
            data = self.data @ other
            axes = [self._axes(i) for i in range(self.ndim - 1)]
            axes += [{}] * (other.ndim - 1)
        else:
            data = other @ self.data
            axes = [{}] * (other.ndim - 1)
            axes += [self._axes(i) for i in range(1, self.ndim)]
        if data.ndim < 2:  # vector @ vector
            data = data[:, None]
            axes = [{}]
        empty = PhysicsArray(jnp.zeros((1,) * (other.ndim + 1)))
        a, b = (self, empty) if right else (empty, self)
        return self._with(data, _transparent(axes, a, b))

    def __rmatmul__(self, other) -> PhysicsArray:
        return self._matmul_plain(jnp.asarray(other), right=False)

    def _elementwise(self, other, op, reverse=False):
        if isinstance(other, PhysicsArray):
            if other.ndim != self.ndim:
                raise ValueError("elementwise operations need equal annotated axes")
            axes = [
                _merge_axes(self._axes(i), other._axes(i)) for i in range(self.ndim)
            ]
            k0 = self.k0 if self.k0 is not None else other.k0
            other = other.data
        else:
            axes, k0 = [self._axes(i) for i in range(self.ndim)], None
        args = (other, self.data) if reverse else (self.data, other)
        return self._with(op(*args), axes, k0)

    def __add__(self, other):
        return self._elementwise(other, jnp.add)

    def __radd__(self, other):
        return self._elementwise(other, jnp.add, True)

    def __sub__(self, other):
        return self._elementwise(other, jnp.subtract)

    def __rsub__(self, other):
        return self._elementwise(other, jnp.subtract, True)

    def __mul__(self, other):
        return self._elementwise(other, jnp.multiply)

    def __rmul__(self, other):
        return self._elementwise(other, jnp.multiply, True)

    def __truediv__(self, other):
        return self._elementwise(other, jnp.divide)

    def __neg__(self):
        return self._with(-self.data, [self._axes(i) for i in range(self.ndim)])

    def conj(self) -> PhysicsArray:
        """Complex conjugate (annotations unchanged)."""
        axes = [self._axes(i) for i in range(self.ndim)]
        return self._with(jnp.conj(self.data), axes)

    @property
    def inv(self) -> PhysicsArray:
        """Matrix inverse over the two annotated axes; the annotations swap."""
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
        """Select per annotated axis (outer indexing, static indices).

        ``key`` has one entry per annotated axis (missing trailing entries keep their
        axes). An entry is ``slice(None)``/``None``/``...`` (keep), a sub-basis of the
        axis basis, a slice, an integer index array or a boolean mask. A basis is
        replaced by the selected sub-basis. Integer entries drop the axis. Indices are
        computed on the host from static data, so this works under ``jit``.
        """
        if not isinstance(key, tuple):
            key = (key,)
        key = key + (slice(None),) * (self.ndim - len(key))
        if len(key) != self.ndim:
            raise IndexError(f"too many indices for {self.ndim} annotated axes")
        data, axes = self.data, []
        for i, sel in enumerate(key):
            ax = self._axes(i)
            if (
                sel is None
                or sel is Ellipsis
                or (isinstance(sel, slice) and sel == slice(None))
            ):
                axes.append(ax)
                continue
            dim = len(axes) + 1
            if isinstance(sel, BasisSet):
                if ax["basis"] is None:
                    raise ValueError(f"axis {i} has no basis to index")
                idx = ax["basis"].index(sel)
            elif isinstance(sel, int | np.integer):
                data = jnp.take(data, int(sel), axis=dim)
                continue
            else:
                idx = np.arange(self.shape[i])[sel]
            data = jnp.take(data, idx, axis=dim)
            if ax["basis"] is not None:
                ax = {**ax, "basis": ax["basis"][idx]}
            axes.append(ax)
        if not axes:
            data, axes = data[:, None], [{}]
        return self._with(data, axes)


def _contract(a, b):
    """Contract the last annotated axis of ``a`` with the first of ``b`` per K entry.

    ``a`` is ``(K, *s, N)`` and ``b`` ``(K, N, *t)`` (K may be 1 on either side); the
    result is ``(K, *s, *t)``.
    """
    kk = max(a.shape[0], b.shape[0])
    s, t = a.shape[1:-1], b.shape[2:]
    a2 = jnp.broadcast_to(a.reshape(a.shape[0], -1, a.shape[-1]),
                          (kk, int(np.prod(s, dtype=int)), a.shape[-1]))  # fmt: skip
    b2 = jnp.broadcast_to(b.reshape(b.shape[0], b.shape[1], -1),
                          (kk, b.shape[1], int(np.prod(t, dtype=int))))  # fmt: skip
    return (a2 @ b2).reshape((kk, *s, *t))


def _transparent(axes, a, b):
    """Treams' rule for annotations passing through a contraction (_core.py:1310).

    An annotation of the contracted axis of ``a`` that ``b`` has on none of its axes is
    set on the last axis of the result (if missing there), and vice versa for the
    first axis.
    """
    if not axes:
        return axes
    axes = [dict(ax) for ax in axes]
    a_con, b_con = a._axes(-1), b._axes(0)
    for name in NAMES:
        val = a_con.get(name)
        if val is not None and all(b._axes(i)[name] is None for i in range(b.ndim)):
            if axes[-1].get(name) is None:
                axes[-1][name] = val
        val = b_con.get(name)
        if val is not None and all(a._axes(i)[name] is None for i in range(a.ndim)):
            if axes[0].get(name) is None:
                axes[0][name] = val
    return axes


def solve(a: PhysicsArray, b) -> PhysicsArray:
    """Solve ``a @ x = b`` batched over K (util.py:1114).

    The first axes of ``a`` and ``b`` are contracted and must agree. The result is
    annotated with the second axis of ``a`` and the remaining axes of ``b``.
    """
    if not isinstance(b, PhysicsArray):
        b = PhysicsArray(b)
    if a.ndim != 2:
        raise ValueError("a needs exactly two annotated axes")
    _merge_axes(a._axes(0), b._axes(0))
    if b.ndim == 1:
        data = jnp.linalg.solve(a.data, b.data[..., None])[..., 0]
    else:
        data = jnp.linalg.solve(a.data, b.data)
    axes = [a._axes(1)] + [b._axes(i) for i in range(1, b.ndim)]
    k0 = a.k0 if a.k0 is not None else b.k0
    return a._with(data, axes, k0)
