"""Lattice and WaveVector as equinox Modules (port of ``treams._lattice``, #52).

The lattice vectors and the wave vector components are dynamic leaves, so they can be
differentiated. The alignment (and for wave vectors the set of defined components) is
static. Comparisons and set operations (``==``, ``|``, ``&``, ``<=``, sublattices)
decide on values and need concrete inputs, i.e. they run outside of ``jit``.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from treax import lattice as la
from treax.core._util import as_inexact, concrete, is_concrete

__all__ = ["Lattice", "WaveVector"]

_ALIGNMENTS = {1: ("z", "x", "y"), 4: ("xy", "yz", "zx"), 9: ("xyz",)}
_NEXT = {"x": "y", "y": "z", "z": "x", "xy": "yz", "yz": "zx", "zx": "xy", "xyz": "xyz"}


def _sorted_alignment(chars):
    alignment = "".join(sorted(set(chars)))
    return "zx" if alignment == "xz" else alignment


class Lattice(eqx.Module):
    """One-, two- or three-dimensional lattice (``treams.Lattice``, _lattice.py:8).

    Lower-dimensional lattices are aligned with Cartesian axes: by default 1d lattices
    along z and 2d lattices in the x-y-plane. Each row of a 2d or 3d definition is a
    lattice vector, each column an axis of ``alignment``. Diagonal lattices can be
    given by their diagonal. Passing another ``Lattice`` extracts the sublattice with
    the given alignment (needs concrete values unless the alignment is unchanged).

    Attributes:
        lattice: Pitch ``()`` or lattice vectors ``(d, d)`` (dynamic).
        alignment: One of ``x, y, z, xy, yz, zx, xyz`` (static).
    """

    lattice: jax.Array
    alignment: str = eqx.field(static=True)

    def __init__(self, arr, alignment=None):
        """Initialization."""
        if isinstance(arr, Lattice):
            sub = arr._sublattice(arr.alignment if alignment is None else alignment)
            self.lattice, self.alignment = sub.lattice, sub.alignment
            return
        if arr is None:
            raise ValueError("Lattice cannot be 'None'")
        arr = as_inexact(arr)
        if arr.ndim < 3 and arr.size == 1:
            arr = arr.reshape(())
        elif arr.ndim == 1 and arr.size in (2, 3):
            arr = jnp.diag(arr)
        elif not (arr.ndim == 2 and arr.shape[0] == arr.shape[1] in (2, 3)):
            raise ValueError(f"invalid shape '{arr.shape}'")
        alignment = _ALIGNMENTS[arr.size][0] if alignment is None else alignment
        if alignment not in _ALIGNMENTS[arr.size]:
            raise ValueError(f"invalid alignment '{alignment}'")
        self.lattice = arr
        self.alignment = alignment
        if is_concrete(arr):
            # a concrete lattice inside jit: without this the volume would be staged
            with jax.ensure_compile_time_eval():
                if np.asarray(self.volume) == 0:
                    raise ValueError("linearly dependent lattice vectors")

    @classmethod
    def square(cls, pitch, alignment=None) -> Lattice:
        """Two-dimensional square lattice (default alignment 'xy')."""
        return cls(jnp.stack([pitch, pitch]), alignment)

    @classmethod
    def cubic(cls, pitch, alignment=None) -> Lattice:
        """Three-dimensional cubic lattice."""
        return cls(jnp.stack([pitch, pitch, pitch]), alignment)

    @classmethod
    def rectangular(cls, x, y, alignment=None) -> Lattice:
        """Two-dimensional rectangular lattice with pitches ``x`` and ``y``."""
        return cls(jnp.stack([x, y]), alignment)

    @classmethod
    def orthorhombic(cls, x, y, z, alignment=None) -> Lattice:
        """Three-dimensional orthorhombic lattice with pitches ``x``, ``y``, ``z``."""
        return cls(jnp.stack([x, y, z]), alignment)

    @classmethod
    def hexagonal(cls, pitch, height=None, alignment=None) -> Lattice:
        """Hexagonal lattice: 2d without ``height``, else 3d (_lattice.py:150)."""
        pitch = as_inexact(pitch)
        if height is None:
            arr = jnp.array([[1, 0], [0.5, np.sqrt(0.75)]]) * pitch
            return cls(arr, alignment)
        arr = jnp.array([[1, 0, 0], [0.5, np.sqrt(0.75), 0], [0, 0, 0]]) * pitch
        return cls(arr.at[2, 2].set(height), alignment)

    @property
    def dim(self) -> int:
        """Dimension of the lattice (static)."""
        return 1 if self.lattice.ndim == 0 else self.lattice.shape[0]

    @property
    def volume(self) -> jax.Array:
        """Signed pitch, area or volume of the unit cell."""
        if self.dim == 1:
            return self.lattice
        return la.volume(self.lattice)

    @property
    def reciprocal(self) -> jax.Array:
        r"""Reciprocal lattice vectors with :math:`a_i b_j = 2 \pi \delta_{ij}`."""
        if self.dim == 1:
            return 2 * np.pi / self.lattice
        return la.reciprocal(self.lattice)

    def __getitem__(self, idx):
        """Index into the lattice vectors; ``[...]`` gives the full array."""
        return self.lattice[idx]

    def __eq__(self, other) -> bool:
        """Equal alignment, dimension and lattice vectors (needs concrete values)."""
        if other is None or not isinstance(other, Lattice):
            return False
        return self is other or (
            self.alignment == other.alignment
            and self.dim == other.dim
            and bool(
                np.all(
                    concrete(self.lattice, "Lattice ==")
                    == concrete(other.lattice, "Lattice ==")
                )
            )
        )

    __hash__ = None

    def __bool__(self) -> bool:
        """Lattices are always truthy."""
        return True

    def __str__(self) -> str:
        """The pitch or the lattice vectors."""
        return str(np.asarray(self.lattice))

    def __repr__(self) -> str:
        """Representation that allows recreating the object."""
        string = str(self).replace("\n", "\n        ")
        return f"Lattice({string}, alignment='{self.alignment}')"

    def _sublattice(self, key) -> Lattice:
        """Sublattice with alignment ``key`` (_lattice.py:308)."""
        key = key.lower()
        if self.dim == 1:
            if key == self.alignment:
                return Lattice(self.lattice, key)
            raise ValueError(f"sublattice with key '{key}' not available")
        idx = [self.alignment.find(c) for c in key]
        if -1 in idx or key not in _NEXT:
            raise ValueError(f"sublattice with key '{key}' not available")
        if key == self.alignment:  # the whole lattice: also for traced vectors
            return Lattice(self.lattice, key)
        idx_opp = [i for i in range(self.dim) if i not in idx]
        arr = concrete(self.lattice, "Lattice sublattice")
        mask = np.any(arr[:, idx] != 0, axis=-1)
        if (
            (arr[mask][:, idx_opp] != 0).any()
            or (arr[~mask][:, idx] != 0).any()
            or len(idx) != mask.sum()
        ):
            raise ValueError("cannot determine sublattice")
        rows = np.flatnonzero(mask)
        return Lattice(self.lattice[rows[:, None], np.array(idx)[None, :]], key)

    def permute(self, n=1) -> Lattice:
        """Permute the orientation ``n`` times: x -> y -> z -> x (_lattice.py:340)."""
        if n != int(n):
            raise ValueError("'n' must be integer")
        n = int(n) % 3
        lattice, alignment = self.lattice, self.alignment
        for _ in range(n):
            if self.dim == 3:
                lattice = lattice[:, [2, 0, 1]]
            else:
                alignment = _NEXT[alignment]
        return Lattice(lattice, alignment)

    def __or__(self, other) -> Lattice:
        """Combine two lattices into one, if possible (_lattice.py:384)."""
        if other is None or self == other:
            return Lattice(self)
        alignment = _sorted_alignment(self.alignment + other.alignment)
        ndim = len(alignment)
        if ndim == 2:
            if self.dim == 1 == other.dim:
                first, second = (
                    (self, other)
                    if alignment.find(self.alignment) == 0
                    else (other, self)
                )
                return Lattice(jnp.stack([first.lattice, second.lattice]), alignment)
            for big, small in ((self, other), (other, self)):
                if big.dim == 2 and Lattice(big, small.alignment) == small:
                    return Lattice(big)
        elif ndim == 3:
            for big, small in ((self, other), (other, self)):
                if big.dim == 3 and Lattice(big, small.alignment) == small:
                    return Lattice(big)
            if self.dim == 2 == other.dim:
                diag = []
                for c in "xyz":
                    la0 = Lattice(self, c) if c in self.alignment else None
                    la1 = Lattice(other, c) if c in other.alignment else None
                    if None not in (la0, la1) and la0 != la1:
                        raise ValueError("cannot combine lattices")
                    diag.append((la0 if la0 is not None else la1).lattice)
                return Lattice(jnp.stack(diag))
            la0, la1 = (self, other) if self.dim == 1 else (other, self)
            arr = jnp.zeros((3, 3), jnp.result_type(la0.lattice, la1.lattice))
            if la0.alignment == "x":
                arr = arr.at[0, 0].set(la0.lattice).at[1:, 1:].set(la1.lattice)
            elif la0.alignment == "y":
                arr = arr.at[1, 1].set(la0.lattice)
                arr = arr.at[np.array([[2], [0]]), np.array([2, 0])].set(la1.lattice)
            else:
                arr = arr.at[2, 2].set(la0.lattice).at[:2, :2].set(la1.lattice)
            return Lattice(arr)
        raise ValueError("cannot combine lattices")

    def __and__(self, other) -> Lattice | None:
        """Intersect two lattices, if possible (_lattice.py:458)."""
        if other is None:
            return None
        if self == other:
            return Lattice(self)
        common = [c for c in self.alignment if c in other.alignment]
        if not common:
            raise ValueError("cannot combine lattices")
        alignment = _sorted_alignment(common)
        a, b = Lattice(self, alignment), Lattice(other, alignment)
        if a == b:
            return a
        raise ValueError("cannot combine lattices")

    def __le__(self, other) -> bool:
        """Whether ``other`` contains this lattice as sublattice (_lattice.py:488)."""
        try:
            lat = Lattice(other, self.alignment)
        except ValueError:
            return False
        return lat == self

    def isdisjoint(self, other) -> bool:
        """Whether the alignments of both lattices are disjoint."""
        return not any(c in self.alignment for c in other.alignment)


_WV_SLOTS = {
    3: {None: (0, 1, 2)},
    2: {None: (0, 1), "xy": (0, 1), "yz": (1, 2), "zx": (2, 0)},
    1: {None: (2,), "z": (2,), "y": (1,), "x": (0,)},
    0: {None: ()},
}


class WaveVector(eqx.Module):
    """Wave vector with possibly undefined components (``treams.WaveVector``).

    Undefined components are NaN, as in treams (_lattice.py:528). Which components are
    defined is static (``defined``); the values are a dynamic ``(..., 3)`` array, so a
    component may carry a ``K`` axis (e.g. fixed angle of incidence over a spectrum).

    Args:
        seq: A scalar, a tuple/list of up to three components (each a scalar or
            ``(K,)``) or an array whose last axis holds the components.
        alignment: For fewer than three components, the axes they belong to:
            ``x, y, z`` (default ``z``) or ``xy, yz, zx`` (default ``xy``).
    """

    vec: jax.Array
    defined: tuple = eqx.field(static=True)

    def __init__(self, seq=(), alignment=None, *, _defined=None):
        """Initialization."""
        if _defined is not None:
            self.vec, self.defined = as_inexact(seq), tuple(_defined)
            return
        if isinstance(seq, WaveVector):
            self.vec, self.defined = seq.vec, seq.defined
            return
        if isinstance(seq, tuple | list):
            comps = [as_inexact(c) for c in seq]
        else:
            arr = as_inexact(seq)
            comps = (
                [arr] if arr.ndim == 0 else [arr[..., i] for i in range(arr.shape[-1])]
            )
        try:
            slots = _WV_SLOTS[len(comps)][alignment]
        except KeyError:
            if len(comps) > 3:
                raise ValueError("invalid sequence") from None
            raise ValueError(f"invalid alignment: {alignment}") from None
        shape = jnp.broadcast_shapes(*(c.shape for c in comps)) if comps else ()
        dtype = jnp.result_type(float, *comps)
        values = [jnp.full(shape, jnp.nan, dtype) for _ in range(3)]
        defined = [False] * 3
        for slot, c in zip(slots, comps, strict=True):
            values[slot] = jnp.broadcast_to(c.astype(dtype), shape)
            defined[slot] = not (
                is_concrete(c) and bool(np.all(np.isnan(np.asarray(c))))
            )
        self.vec = jnp.stack(values, axis=-1)
        self.defined = tuple(defined)

    def __len__(self) -> int:
        """Always 3."""
        return 3

    def __getitem__(self, key):
        """Component(s) ``key`` (NaN if undefined)."""
        return self.vec[..., key]

    def __iter__(self):
        """Iterate over the three components."""
        return iter(self.vec[..., i] for i in range(3))

    def _values(self, what):
        return concrete(self.vec, what)

    def __eq__(self, other) -> bool:
        """Equal defined components (needs concrete values)."""
        other = WaveVector(other)
        if self.defined != other.defined:
            return False
        a, b = self._values("WaveVector =="), other._values("WaveVector ==")
        return all(
            bool(np.all(a[..., i] == b[..., i])) for i in range(3) if self.defined[i]
        )

    __hash__ = None

    def _check_common(self, other, what):
        if not (is_concrete(self.vec) and is_concrete(other.vec)):
            return
        a, b = np.asarray(self.vec), np.asarray(other.vec)
        for i in range(3):
            if self.defined[i] and other.defined[i] and np.any(a[..., i] != b[..., i]):
                raise ValueError(f"non-matching WaveVector in '{what}'")

    def _combine(self, other, keep):
        shape = jnp.broadcast_shapes(self.vec.shape, other.vec.shape)
        a, b = jnp.broadcast_to(self.vec, shape), jnp.broadcast_to(other.vec, shape)
        defined = [keep(x, y) for x, y in zip(self.defined, other.defined, strict=True)]
        comps = [
            (a if self.defined[i] else b)[..., i]
            if defined[i]
            else jnp.full(shape[:-1], jnp.nan, a.dtype)
            for i in range(3)
        ]
        return WaveVector(jnp.stack(comps, axis=-1), _defined=defined)

    def __or__(self, other) -> WaveVector:
        """Keep the components defined in both (they must agree), as in treams."""
        other = WaveVector(other)
        self._check_common(other, "|")
        return self._combine(other, lambda x, y: x and y)

    def __and__(self, other) -> WaveVector:
        """Keep the components defined in either (common ones must agree)."""
        other = WaveVector(other)
        self._check_common(other, "&")
        return self._combine(other, lambda x, y: x or y)

    def __le__(self, other) -> bool:
        """Whether every defined component of ``other`` equals the one of ``self``."""
        other = WaveVector(other)
        a, b = self._values("WaveVector <="), other._values("WaveVector <=")
        return all(
            self.defined[i] and bool(np.all(a[..., i] == b[..., i]))
            for i in range(3)
            if other.defined[i]
        )

    def isdisjoint(self, other) -> bool:
        """Whether no component is defined in both."""
        other = WaveVector(other)
        return not any(
            x and y for x, y in zip(self.defined, other.defined, strict=True)
        )

    def permute(self, n=1) -> WaveVector:
        """Cyclic permutation ``(x, y, z) -> (z, x, y)``, ``n`` times."""
        n = int(n) % 3
        perm = [(i - n) % 3 for i in range(3)]
        defined = [self.defined[j] for j in perm]
        return WaveVector(self.vec[..., perm], _defined=defined)

    def __str__(self) -> str:
        """The three components."""
        return str(tuple(np.asarray(c).tolist() for c in self))

    def __repr__(self) -> str:
        """Representation."""
        return self.__class__.__name__ + str(self)
