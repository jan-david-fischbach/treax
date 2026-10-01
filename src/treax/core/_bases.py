"""Wave bases as equinox Modules (port of ``treams._core``, _core.py:40-1128, #53).

Every basis is an ordered set of modes (ADR-003):

* The integer labels (``pidx``, ``l``, ``m``, ``pol``) form a static ``(N, c)`` table
  (:class:`HashableArray`). They fix shapes and index structures; bases with equal
  tables (and the same type and alignment) are *compatible*.
* Continuous labels are dynamic leaves of shape ``(N,)``, or ``(K, N)`` if they depend
  on the wave number: cylindrical ``kz``, the unit vectors ``qx, qy, qz`` and the
  components ``kx, ky, kz`` of plane waves. Positions are a dynamic ``(P, 3)`` array.
* ``lattice`` and ``kpar`` (treams sets them as attributes) are optional fields.

Duplicates are removed at construction (keeping the first occurrence, like treams)
when all labels are concrete. Value comparisons (``==``, ``in``, ``|``, ``&``, ``-``,
``<=``) need concrete continuous labels, so they run outside of ``jit``; indexing with
an integer, slice, mask or index array is static and works under ``jit``.
"""

from __future__ import annotations

import dataclasses
from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from treax import lattice as la
from treax.core._lattice import Lattice, WaveVector
from treax.core._material import Material
from treax.core._util import HashableArray, as_inexact, concrete, is_concrete

__all__ = [
    "BasisSet",
    "CylindricalWaveBasis",
    "PlaneWaveBasis",
    "PlaneWaveBasisByComp",
    "PlaneWaveBasisByUnitVector",
    "SphericalWaveBasis",
]


def _replace(obj, **changes):
    """Copy of an equinox Module with some fields replaced (bypasses ``__init__``)."""
    fields = {f.name: getattr(obj, f.name) for f in dataclasses.fields(obj)}
    return _new(type(obj), {**fields, **changes})


def _new(cls, fields):
    """Instance of an equinox Module from its fields (bypasses ``__init__``)."""
    obj = object.__new__(cls)
    for name, val in fields.items():
        object.__setattr__(obj, name, val)
    return obj


def _set(obj, fields):
    for name, val in fields.items():
        setattr(obj, name, val)


def _positions(positions, nmax=1):
    if positions is None:
        positions = np.zeros((nmax, 3))
    positions = as_inexact(positions)
    if positions.ndim == 1:
        positions = positions[None, :]
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError(f"invalid shape of positions {positions.shape}")
    return positions


def _rows(modes):
    """Modes as a list of rows (host values, tracers kept) and the row length."""
    if isinstance(modes, np.ndarray | jax.Array) and is_concrete(modes):
        modes = np.asarray(modes).tolist()
    rows = [tuple(m) for m in modes]
    width = len(rows[0]) if rows else None
    if any(len(r) != width for r in rows):
        raise ValueError("invalid shape of modes")
    return rows, width


def _dedup(rows):
    """Remove duplicate rows keeping the first; rows with tracers are all kept."""
    try:
        keys = [tuple(np.asarray(x).item() for x in r) for r in rows]
    except (TypeError, jax.errors.TracerArrayConversionError, ValueError):
        return rows
    seen, out = set(), []
    for k, r in zip(keys, rows, strict=True):
        if k not in seen:
            seen.add(k)
            out.append(r)
    return out


def _ints(values, name="parameters"):
    arr = np.asarray(values)
    out = np.asarray(arr, dtype=int) if arr.size else np.zeros(0, int)
    if arr.size and np.any(out != arr):
        raise ValueError(f"{name} must be integer")
    return out


def _check_pol(pol):
    if np.any((pol < 0) | (pol > 1)):
        raise ValueError("polarization must be '0' or '1'")


def _check_pidx(pidx, positions):
    if np.any((pidx < 0) | (pidx >= positions.shape[0])):
        raise ValueError("undefined position is indexed")


def _float_column(values):
    if not values:
        return jnp.zeros(0)
    return jnp.stack([as_inexact(v) for v in values], axis=-1)


class BasisSet(eqx.Module):
    """Ordered set of modes (``treams.BasisSet``, _core.py:40).

    Subclasses define ``_names`` (labels in treams' order), ``_int_names`` (columns of
    the static table ``modes``) and ``_float_names`` (dynamic per-mode fields).
    """

    modes: HashableArray = eqx.field(static=True)

    _names: ClassVar[tuple] = ()
    _int_names: ClassVar[tuple] = ()
    _float_names: ClassVar[tuple] = ()
    _letters: ClassVar[dict] = {}
    isglobal: ClassVar[bool | property] = True

    def _column(self, name):
        if name in self._int_names:
            return self.modes.array[:, self._int_names.index(name)]
        return getattr(self, name)

    def __len__(self) -> int:
        """Number of modes."""
        return len(self.modes)

    def __getattr__(self, key):
        """Tuples of labels by letters, e.g. ``basis.lms`` -> ``(l, m, pol)``."""
        letters = type(self)._letters
        if key.startswith("_") or not key or any(k not in letters for k in key):
            raise AttributeError(
                f"'{type(self).__name__}' object has no attribute '{key}'"
            )
        return tuple(self._column(letters[k]) for k in key)

    def _static_key(self):
        return (type(self), self.modes)

    def compatible(self, other) -> bool:
        """Same type and static mode table (continuous labels are not compared)."""
        return isinstance(other, BasisSet) and self._static_key() == other._static_key()

    def __getitem__(self, idx):
        """Mode ``idx`` (int) as tuple, all labels (``()``), or a sub-basis.

        Slices, boolean masks and index arrays give a basis with the selected modes
        (static host indexing). The other fields (positions, lattice, kpar) are kept.
        """
        cols = [self._column(n) for n in self._names]
        if isinstance(idx, int | np.integer):
            return tuple(c[..., idx] if n in self._float_names else c[idx]
                         for n, c in zip(self._names, cols, strict=True))  # fmt: skip
        if isinstance(idx, tuple) and idx == ():
            return tuple(cols)
        sel = np.arange(len(self))[idx]
        return self._take(np.atleast_1d(sel))

    def _take(self, sel):
        changes = {n: getattr(self, n)[..., sel] for n in self._float_names}
        return _replace(self, modes=HashableArray(self.modes.array[sel]), **changes)

    def __iter__(self):
        """Iterate over the modes (as tuples)."""
        return (self[i] for i in range(len(self)))

    def _keys(self, floats=True):
        """Hashable host keys of the modes."""
        table = self.modes.array.tolist()
        if not floats or not self._float_names:
            return [tuple(r) for r in table]
        vals = [
            concrete(getattr(self, n), "basis comparison") for n in self._float_names
        ]
        vals = [np.moveaxis(np.asarray(v), -1, 0).reshape(len(self), -1) for v in vals]
        return [
            (*r, *(tuple(v[i].tolist()) for v in vals)) for i, r in enumerate(table)
        ]

    def _mode_key(self, mode):
        """Key of a mode tuple given in treams' label order."""
        mode = tuple(mode)
        ints = [int(mode[self._names.index(n)]) for n in self._int_names]
        floats = [
            tuple(np.ravel(np.asarray(mode[self._names.index(n)])).tolist())
            for n in self._float_names
        ]
        return (*ints, *floats)

    def __contains__(self, mode) -> bool:
        """Whether a mode (tuple in label order) is in the basis."""
        try:
            return self._mode_key(mode) in set(self._keys())
        except (TypeError, ValueError, IndexError):
            return False

    def index(self, other: BasisSet) -> np.ndarray:
        """Static indices of the modes of ``other`` within this basis.

        Continuous labels are compared when they are concrete; under ``jit`` only the
        static table is used.

        Raises:
            ValueError: if a mode of ``other`` is not contained in this basis.
        """
        floats = is_concrete_basis(self) and is_concrete_basis(other)
        lookup = {}
        for i, k in enumerate(self._keys(floats)):
            lookup.setdefault(k, i)
        try:
            return np.array([lookup[k] for k in other._keys(floats)], int)
        except KeyError as err:
            raise ValueError(f"mode {err.args[0]} not in basis") from None

    def _same_fields(self, other):
        return True

    def __eq__(self, other) -> bool:
        """Same modes in the same order (and same positions/alignment, like treams).

        Needs concrete values.
        """
        if self is other:
            return True
        if not isinstance(other, BasisSet) or not self.compatible(other):
            return False
        return self._keys() == other._keys() and self._same_fields(other)

    __hash__ = None

    def _concat(self, other):
        changes = {
            n: jnp.concatenate(
                jnp.broadcast_arrays(getattr(self, n), getattr(other, n)), axis=-1
            )
            if len(other)
            else getattr(self, n)
            for n in self._float_names
        }
        table = np.concatenate([self.modes.array, other.modes.array]).reshape(
            -1, len(self._int_names)
        )
        return _replace(self, modes=HashableArray(table), **changes)

    def _check_type(self, other):
        if type(other) is not type(self):
            raise TypeError(f"cannot combine {type(self).__name__} with {type(other)}")

    def __or__(self, other) -> BasisSet:
        """Union: the modes of ``self``, then the new ones of ``other``."""
        self._check_type(other)
        keys = set(self._keys())
        new = [i for i, k in enumerate(other._keys()) if k not in keys]
        return self._concat(other._take(np.array(new, int)))

    def __and__(self, other) -> BasisSet:
        """Intersection in the order of ``other`` (``collections.abc.Set``)."""
        self._check_type(other)
        keys = set(self._keys())
        sel = [i for i, k in enumerate(other._keys()) if k in keys]
        return _replace(other._take(np.array(sel, int)), **self._set_fields())

    def __sub__(self, other) -> BasisSet:
        """Modes of ``self`` that are not in ``other``."""
        self._check_type(other)
        keys = set(other._keys())
        return self._take(
            np.array([i for i, k in enumerate(self._keys()) if k not in keys], int)
        )

    def __le__(self, other) -> bool:
        """Whether every mode of ``self`` is in ``other`` (order is ignored)."""
        return set(self._keys()) <= set(other._keys())

    def __ge__(self, other) -> bool:
        """Whether every mode of ``other`` is in ``self``."""
        return set(self._keys()) >= set(other._keys())

    def isdisjoint(self, other) -> bool:
        """Whether no mode is in both bases."""
        return set(self._keys()).isdisjoint(other._keys())

    def _set_fields(self):
        """Non-mode fields a set operation takes from ``self``."""
        return {
            f.name: getattr(self, f.name)
            for f in dataclasses.fields(self)
            if f.name != "modes" and f.name not in self._float_names
        }

    def __repr__(self) -> str:
        """Treams' representation (_core.py:51)."""
        string = ",\n    ".join(
            f"{name}={np.asarray(col)}"
            for name, col in zip(self._names, self[()], strict=True)
        )
        return f"{self.__class__.__name__}(\n    {string},\n)"


def is_concrete_basis(basis) -> bool:
    """Whether all continuous labels of ``basis`` are concrete."""
    return all(is_concrete(getattr(basis, n)) for n in basis._float_names)


class _LocalBasis(BasisSet):
    """Basis with origins: ``positions`` and ``pidx`` (spherical, cylindrical)."""

    def __repr__(self) -> str:
        positions = "positions=" + str(np.asarray(self.positions)).replace("\n", ",")
        return f"{super().__repr__()[:-1]}    {positions},\n)"

    @property
    def isglobal(self) -> bool:
        """Whether all modes refer to the same origin."""
        pidx = self.pidx
        return len(self) == 0 or bool(np.all(pidx == pidx[0]))

    @property
    def pidx(self) -> np.ndarray:
        """Position index of each mode (static, host NumPy)."""
        return self.modes.array[:, 0]

    @property
    def pol(self) -> np.ndarray:
        """Polarization index of each mode (static, host NumPy)."""
        return self.modes.array[:, -1]

    def _same_fields(self, other):
        a = concrete(self.positions, "basis comparison")
        b = concrete(other.positions, "basis comparison")
        return a.shape == b.shape and bool(np.all(a == b))


class SphericalWaveBasis(_LocalBasis):
    r"""Basis of spherical waves (``treams.SphericalWaveBasis``, _core.py:76).

    Modes are labelled by ``l``, ``m``, ``pol`` and the position index ``pidx``.

    Args:
        modes: Rows ``(l, m, pol)`` or ``(pidx, l, m, pol)`` (also a NumPy array or a
            ``HashableArray`` with 4 columns, which is used as it is).
        positions: Origins ``(P, 3)`` or ``(3,)``; defaults to the origin. May be a
            tracer.

    Attributes:
        modes: Static ``(N, 4)`` table with columns ``pidx, l, m, pol``.
        positions: Dynamic ``(P, 3)`` origins.
        lattice: Optional :class:`Lattice` (set by lattice operators).
        kpar: Optional :class:`WaveVector`.
    """

    positions: jax.Array
    lattice: Lattice | None
    kpar: WaveVector | None

    _names: ClassVar[tuple] = ("pidx", "l", "m", "pol")
    _int_names: ClassVar[tuple] = ("pidx", "l", "m", "pol")
    _letters: ClassVar[dict] = {"l": "l", "m": "m", "p": "pidx", "s": "pol"}

    def __init__(self, modes, positions=None, *, lattice=None, kpar=None):
        """Initialization."""
        positions = _positions(positions)
        if isinstance(modes, HashableArray):
            table = modes.array
            if table.ndim != 2 or table.shape[1] != 4:
                raise ValueError("invalid shape of modes")
        else:
            rows, width = _rows(modes)
            rows = _dedup(rows)
            if width == 3:
                rows = [(0, *r) for r in rows]
            elif width not in (None, 4):
                raise ValueError("invalid shape of modes")
            table = _ints(rows).reshape(-1, 4)
            modes = HashableArray(table)
        pidx, l, m, pol = table.T  # noqa: E741
        if np.any(l < 1):
            raise ValueError("'l' must be a strictly positive integer")
        if np.any(np.abs(m) > l):
            raise ValueError("'|m|' cannot be larger than 'l'")
        _check_pol(pol)
        _check_pidx(pidx, positions)
        self.modes = modes
        self.positions = positions
        self.lattice = lattice
        self.kpar = kpar

    @property
    def l(self) -> np.ndarray:  # noqa: E743
        """Angular momentum of each mode (static, host NumPy)."""
        return self.modes.array[:, 1]

    @property
    def m(self) -> np.ndarray:
        """Angular momentum z-projection of each mode (static, host NumPy)."""
        return self.modes.array[:, 2]

    @classmethod
    def default(cls, lmax: int, nmax: int = 1, positions=None) -> SphericalWaveBasis:
        """Default order: blocks of ``pidx``, then ``l``, ``m`` and ``pol = 1, 0``.

        Args:
            lmax: Maximal multipole order (static).
            nmax: Number of positions (static).
            positions: Origins ``(nmax, 3)``; may be a tracer.
        """
        modes = [
            (n, l, m, p)
            for n in range(nmax)
            for l in range(1, lmax + 1)  # noqa: E741
            for m in range(-l, l + 1)
            for p in (1, 0)
        ]
        table = np.array(modes, int).reshape(-1, 4)
        return cls(HashableArray(table), _positions(positions, nmax))

    @classmethod
    def ebcm(cls, lmax, nmax=1, mmax=-1, positions=None) -> SphericalWaveBasis:
        """Order with ``m`` blocks before ``l``, for EBCM (_core.py:270).

        Args:
            lmax: Maximal multipole order.
            nmax: Number of positions.
            mmax: Maximal ``|m|``; ``-1`` means ``lmax``.
            positions: Origins ``(nmax, 3)``.
        """
        mmax = lmax if mmax == -1 else mmax
        modes = [
            (n, l, m, p)
            for n in range(nmax)
            for m in range(-mmax, mmax + 1)
            for l in range(max(abs(m), 1), lmax + 1)  # noqa: E741
            for p in (1, 0)
        ]
        table = np.array(modes, int).reshape(-1, 4)
        return cls(HashableArray(table), _positions(positions, nmax))

    @staticmethod
    def defaultlmax(dim, nmax=1) -> int:
        """``lmax`` of a default basis with ``dim`` modes (inverse of defaultdim)."""
        res = np.sqrt(1 + dim * 0.5 / nmax) - 1
        res_int = int(np.rint(res))
        if np.abs(res - res_int) > 1e-8 * np.maximum(np.abs(res), np.abs(res_int)):
            raise ValueError("cannot estimate the default lmax")
        return res_int

    @staticmethod
    def defaultdim(lmax, nmax=1) -> int:
        """Number of modes of a default basis (``2 lmax (lmax + 2) nmax``)."""
        if lmax < 0 or nmax < 0:
            raise ValueError("maximal order must be positive")
        return 2 * lmax * (lmax + 2) * nmax


class CylindricalWaveBasis(_LocalBasis):
    r"""Basis of cylindrical waves (``treams.CylindricalWaveBasis``, _core.py:361).

    Modes are labelled by ``kz``, ``m``, ``pol`` and the position index ``pidx``.

    Args:
        modes: Rows ``(kz, m, pol)`` or ``(pidx, kz, m, pol)``.
        positions: Origins ``(P, 3)`` or ``(3,)``; defaults to the origin.
        lattice: Optional :class:`Lattice`.
        kpar: Optional :class:`WaveVector`; defaults to ``WaveVector(kz)`` when all
            (concrete) ``kz`` are equal, like treams.

    Attributes:
        modes: Static ``(N, 3)`` table with columns ``pidx, m, pol``.
        kz: Dynamic ``(N,)`` or ``(K, N)`` z-components of the wave vector.
        positions: Dynamic ``(P, 3)`` origins.
    """

    kz: jax.Array
    positions: jax.Array
    lattice: Lattice | None
    kpar: WaveVector | None

    _names: ClassVar[tuple] = ("pidx", "kz", "m", "pol")
    _int_names: ClassVar[tuple] = ("pidx", "m", "pol")
    _float_names: ClassVar[tuple] = ("kz",)
    _letters: ClassVar[dict] = {"z": "kz", "m": "m", "p": "pidx", "s": "pol"}

    def __init__(self, modes, positions=None, *, lattice=None, kpar=None):
        """Initialization."""
        rows, width = _rows(modes)
        rows = _dedup(rows)
        if width == 3:
            rows = [(0, *r) for r in rows]
        elif width not in (None, 4):
            raise ValueError("invalid shape of modes")
        cols = list(zip(*rows, strict=True)) if rows else [()] * 4
        kz = _float_column(list(cols[1]))
        table = _ints(np.array([cols[0], cols[2], cols[3]]).T).reshape(-1, 3)
        _set(self, self._fields(table, kz, positions, lattice, kpar))

    @staticmethod
    def _fields(table, kz, positions, lattice, kpar):
        positions = _positions(positions)
        _check_pol(table[:, 2])
        _check_pidx(table[:, 0], positions)
        if kpar is None and is_concrete(kz) and kz.ndim == 1 and len(kz):
            kzs = np.asarray(kz)
            if np.all(kzs == kzs[0]):
                kpar = WaveVector(kz[0])
        return dict(
            modes=HashableArray(table), kz=kz, positions=positions,
            lattice=lattice, kpar=kpar,
        )  # fmt: skip

    @property
    def m(self) -> np.ndarray:
        """Angular momentum z-projection of each mode (static, host NumPy)."""
        return self.modes.array[:, 1]

    @classmethod
    def default(cls, kzs, mmax, nmax=1, positions=None, *, lattice=None, kpar=None):
        """Default order: blocks of ``pidx``, then ``kz``, ``m`` and ``pol = 1, 0``.

        Args:
            kzs: z-components of the wave vector, ``(nkz,)`` (dynamic, may be traced).
            mmax: Maximal ``|m|`` (static).
            nmax: Number of positions (static).
            positions: Origins ``(nmax, 3)``.
            lattice: Optional :class:`Lattice`.
            kpar: Optional :class:`WaveVector`.
        """
        kzs = jnp.atleast_1d(as_inexact(kzs))
        if kzs.ndim > 2:
            raise ValueError(f"kzs has dimension larger than two: '{kzs.ndim}'")
        nkz, nm = kzs.shape[-1], 2 * mmax + 1
        n, ikz, m, p = (
            g.ravel()
            for g in np.meshgrid(
                np.arange(nmax), np.arange(nkz), np.arange(-mmax, mmax + 1), [1, 0],
                indexing="ij",
            )
        )  # fmt: skip
        del nm
        table = np.stack([n, m, p], axis=-1).reshape(-1, 3)
        positions = _positions(positions, nmax)
        return _new(cls, cls._fields(table, kzs[..., ikz], positions, lattice, kpar))

    @classmethod
    def diffr_orders(
        cls, kz, mmax, lattice, bmax=None, nmax=1, positions=None, *, nkz=None
    ):
        """Basis for a system periodic along z (_core.py:554).

        Args:
            kz: Wave vector z-component, scalar or one per wave number ``(K,)``.
            mmax: Maximal ``|m|``.
            lattice: :class:`Lattice` or pitch (the z-part is used).
            bmax: Maximal momentum transfer (concrete, it fixes the number of orders
                from a concrete lattice).
            nmax: Number of positions.
            positions: Origins.
            nkz: Static number of orders ``-nkz..nkz`` instead of ``bmax``, so the
                lattice may be traced (#131).
        """
        lattice = Lattice(lattice)
        rec = Lattice(lattice, "z").reciprocal
        if nkz is None:
            if bmax is None:
                raise ValueError("diffr_orders needs bmax or nkz")
            nkz = int(np.floor(np.abs(bmax / concrete(rec, "diffr_orders"))))
        kz = as_inexact(kz)
        kzs = kz[..., None] + jnp.arange(-nkz, nkz + 1) * rec  # (nkz,) or (K, nkz)
        return cls.default(
            kzs, mmax, nmax, positions, lattice=lattice, kpar=WaveVector((kz,))
        )

    @staticmethod
    def defaultmmax(dim, nkz=1, nmax=1) -> int:
        """``mmax`` of a default basis with ``dim`` modes (inverse of defaultdim)."""
        if dim % (2 * nkz * nmax) != 0:
            raise ValueError("cannot estimate the default mmax")
        dim = dim // (2 * nkz * nmax)
        if (dim - 1) % 2 != 0:
            raise ValueError("cannot estimate the default mmax")
        return (dim - 1) // 2

    @staticmethod
    def defaultdim(nkz, mmax, nmax=1) -> int:
        """Number of modes of a default basis (``(2 mmax + 1) nkz 2 nmax``)."""
        if nkz < 0 or mmax < 0:
            raise ValueError("maximal order must be positive")
        return (2 * mmax + 1) * nkz * 2 * nmax


class PlaneWaveBasis(BasisSet):
    """Plane wave basis parent class (always global)."""

    isglobal: ClassVar[bool] = True

    @property
    def pol(self) -> np.ndarray:
        """Polarization index of each mode (static, host NumPy)."""
        return self.modes.array[:, 0]


def _material(material):
    return Material() if material is None else Material(material)


class PlaneWaveBasisByUnitVector(PlaneWaveBasis):
    """Plane waves by normalized wave vectors ``qx, qy, qz`` (_core.py:654).

    Args:
        modes: Rows ``(qx, qy, qz, pol)``; the vectors are normalized (a norm within
            1e-14 of 1 is taken as 1, like treams).
        lattice: Optional :class:`Lattice`.
        kpar: Optional :class:`WaveVector`.

    Attributes:
        modes: Static ``(N, 1)`` table with the column ``pol``.
        qx, qy, qz: Dynamic ``(N,)`` (or ``(K, N)``) components, possibly complex for
            evanescent waves.
    """

    qx: jax.Array
    qy: jax.Array
    qz: jax.Array
    lattice: Lattice | None
    kpar: WaveVector | None

    _names: ClassVar[tuple] = ("qx", "qy", "qz", "pol")
    _int_names: ClassVar[tuple] = ("pol",)
    _float_names: ClassVar[tuple] = ("qx", "qy", "qz")
    _letters: ClassVar[dict] = {"x": "qx", "y": "qy", "z": "qz", "s": "pol"}

    def __init__(self, modes, *, lattice=None, kpar=None):
        """Initialization."""
        rows, width = _rows(modes)
        rows = _dedup(rows)
        if width not in (None, 4):
            raise ValueError("invalid shape of modes")
        cols = list(zip(*rows, strict=True)) if rows else [()] * 4
        pol = np.asarray(cols[3])
        if pol.size and np.any(np.imag(pol) != 0):
            raise ValueError("polarizations must be integer")
        pol = _ints(np.real(pol), "polarizations")
        qs = (_float_column(list(c)) for c in cols[:3])
        _set(self, self._fields(pol, *qs, lattice, kpar))

    @staticmethod
    def _fields(pol, qx, qy, qz, lattice, kpar):
        _check_pol(pol)
        sq = qx * qx + qy * qy + qz * qz
        if not jnp.iscomplexobj(sq) and is_concrete(sq) and np.any(np.asarray(sq) < 0):
            sq = sq.astype(complex)
        norm = jnp.sqrt(sq)
        norm = jnp.where(jnp.abs(norm - 1) < 1e-14, 1, norm)
        return dict(
            modes=HashableArray(np.asarray(pol, int).reshape(-1, 1)),
            qx=qx / norm, qy=qy / norm, qz=qz / norm, lattice=lattice, kpar=kpar,
        )  # fmt: skip

    @classmethod
    def default(cls, kvecs, *, lattice=None, kpar=None) -> PlaneWaveBasisByUnitVector:
        """Both polarizations (1, 0) for each wave vector ``(M, 3)`` (dynamic)."""
        kvecs = jnp.atleast_2d(as_inexact(kvecs))
        k = jnp.repeat(kvecs, 2, axis=-2)
        pol = np.tile([1, 0], kvecs.shape[-2])
        return _new(
            cls, cls._fields(pol, k[..., 0], k[..., 1], k[..., 2], lattice, kpar)
        )

    def bycomp(self, k0, alignment="xy", material=None) -> PlaneWaveBasisByComp:
        """Partial basis with the two components ``alignment`` (_core.py:794).

        Args:
            k0: Vacuum wave number (scalar or ``(K,)``; a ``K`` axis carries over).
            alignment: ``xy``, ``yz`` or ``zx``.
            material: :class:`Material` or tuple. Defaults to vacuum.
        """
        if alignment not in ("xy", "yz", "zx"):
            raise ValueError(f"invalid alignment '{alignment}'")
        ks = _material(material).ks(k0)[..., self.pol]
        k1, k2 = (ks * getattr(self, "q" + s) for s in alignment)
        fields = PlaneWaveBasisByComp._fields(
            self.pol, k1, k2, alignment, self.lattice, self.kpar
        )
        return _new(PlaneWaveBasisByComp, fields)

    def kvecs(self, k0, material=None, modetype=None) -> tuple:
        """Wave vectors ``(kx, ky, kz)``, each ``(K, N)`` (``(N,)`` for scalar k0).

        Args:
            k0: Vacuum wave number, scalar or ``(K,)``.
            material: :class:`Material` or tuple. Defaults to vacuum.
            modetype: Unused (as in treams).
        """
        ks = _material(material).ks(k0)[..., self.pol]
        return ks * self.qx, ks * self.qy, ks * self.qz

    def permute(self, n=1) -> PlaneWaveBasisByUnitVector:
        """Cyclic permutation ``(x, y, z) -> (y, z, x)`` of the axes, ``n`` times."""
        n = n % 3
        q = (self.qx, self.qy, self.qz)
        for _ in range(n):
            q = (q[2], q[0], q[1])
        lattice = None if self.lattice is None else self.lattice.permute(n)
        kpar = None if self.kpar is None else self.kpar.permute(n)
        return _replace(self, qx=q[0], qy=q[1], qz=q[2], lattice=lattice, kpar=kpar)


_COMP_SLOTS = {"xy": ("x", "y"), "yz": ("y", "z"), "zx": ("z", "x")}


class PlaneWaveBasisByComp(PlaneWaveBasis):
    """Partial plane wave basis by two wave vector components (_core.py:847).

    Args:
        modes: Rows ``(k1, k2, pol)``, the components along ``alignment``.
        alignment: ``xy`` (default), ``yz`` or ``zx``.
        lattice: Optional :class:`Lattice`.
        kpar: Optional :class:`WaveVector`.

    Attributes:
        modes: Static ``(N, 1)`` table with the column ``pol``.
        k1, k2: Dynamic ``(N,)`` (or ``(K, N)``) real components along ``alignment``.
        alignment: Static.
    """

    k1: jax.Array
    k2: jax.Array
    lattice: Lattice | None
    kpar: WaveVector | None
    alignment: str = eqx.field(static=True)

    _int_names: ClassVar[tuple] = ("pol",)
    _float_names: ClassVar[tuple] = ("k1", "k2")
    _letters: ClassVar[dict] = {"x": "kx", "y": "ky", "z": "kz", "s": "pol"}

    def __init__(self, modes, alignment="xy", *, lattice=None, kpar=None):
        """Initialization."""
        rows, width = _rows(modes)
        rows = _dedup(rows)
        if width not in (None, 3):
            raise ValueError("invalid shape of modes")
        cols = list(zip(*rows, strict=True)) if rows else [()] * 3
        for c in cols:
            vals = [np.asarray(v) for v in c if is_concrete(v)]
            if any(np.any(np.imag(v) != 0) for v in vals):
                raise ValueError("invalid value for parameter, must be real")
        k1, k2 = (jnp.real(_float_column(list(c))) for c in cols[:2])
        pol = _ints(np.real(np.asarray(cols[2])), "polarizations")
        _set(self, self._fields(pol, k1, k2, alignment, lattice, kpar))

    @staticmethod
    def _fields(pol, k1, k2, alignment, lattice, kpar):
        _check_pol(pol)
        if alignment not in _COMP_SLOTS:
            raise ValueError(f"invalid alignment '{alignment}'")
        return dict(
            modes=HashableArray(np.asarray(pol, int).reshape(-1, 1)), k1=k1, k2=k2,
            lattice=lattice, kpar=kpar, alignment=alignment,
        )  # fmt: skip

    @property
    def _names(self) -> tuple:
        return (*("k" + c for c in self.alignment), "pol")

    def _column(self, name):
        return self.pol if name == "pol" else getattr(self, name)

    def _static_key(self):
        return (*super()._static_key(), self.alignment)

    def _comp(self, c):
        slots = _COMP_SLOTS[self.alignment]
        if c not in slots:
            return None
        return self.k1 if slots[0] == c else self.k2

    @property
    def kx(self):
        """x-components of the wave vector (``None`` if not in the alignment)."""
        return self._comp("x")

    @property
    def ky(self):
        """y-components of the wave vector (``None`` if not in the alignment)."""
        return self._comp("y")

    @property
    def kz(self):
        """z-components of the wave vector (``None`` if not in the alignment)."""
        return self._comp("z")

    def __getitem__(self, idx):
        """Mode ``idx`` as ``(k1, k2, pol)``, all labels (``()``), or a sub-basis."""
        if isinstance(idx, int | np.integer):
            return self.k1[..., idx], self.k2[..., idx], self.pol[idx]
        if isinstance(idx, tuple) and idx == ():
            return self.k1, self.k2, self.pol
        return BasisSet.__getitem__(self, idx)

    def _mode_key(self, mode):
        k1, k2, pol = mode
        return (int(pol), *(tuple(np.ravel(np.asarray(k)).tolist()) for k in (k1, k2)))

    @classmethod
    def default(cls, kpars, alignment="xy", *, lattice=None, kpar=None):
        """Both polarizations (1, 0) for each ``(k1, k2)`` in ``kpars (M, 2)``."""
        kpars = jnp.atleast_2d(as_inexact(kpars))
        k = jnp.repeat(kpars, 2, axis=-2)
        pol = np.tile([1, 0], kpars.shape[-2])
        return _new(
            cls, cls._fields(pol, k[..., 0], k[..., 1], alignment, lattice, kpar)
        )

    @classmethod
    def diffr_orders(
        cls, kpar, lattice, bmax=None, *, orders=None
    ) -> PlaneWaveBasisByComp:
        """Diffraction orders of a 2d lattice within ``bmax`` (_core.py:1009).

        Args:
            kpar: Tangential wave vector ``(2,)`` or one per wave number ``(K, 2)``.
            lattice: 2d :class:`Lattice` (concrete unless ``orders`` is given).
            bmax: Maximal momentum transfer (concrete).
            orders: Static integer diffraction orders ``(n, 2)`` instead of ``bmax``,
                so the lattice may be traced (#131); e.g. the orders of a
                representative lattice,
                ``treax.lattice.diffr_orders_circle(lattice.reciprocal, bmax)``.
        """
        lattice = Lattice(lattice)
        if lattice.dim != 2:
            raise ValueError("invalid lattice dimensions")
        latrec = lattice.reciprocal
        if orders is None:
            if bmax is None:
                raise ValueError("diffr_orders needs bmax or orders")
            orders = la.diffr_orders_circle(concrete(latrec, "diffr_orders"), bmax)
        orders = np.asarray(orders, int).reshape(-1, 2)
        kpar = as_inexact(kpar)  # (2,) or one per wave number (K, 2)
        kpars = kpar[..., None, :] + jnp.asarray(orders, latrec.dtype) @ latrec
        wv = WaveVector((kpar[..., 0], kpar[..., 1]), alignment=lattice.alignment)
        return cls.default(kpars, lattice.alignment, lattice=lattice, kpar=wv)

    def permute(self, n=1) -> PlaneWaveBasisByComp:
        """Cyclic permutation of the axes (the alignment rotates), ``n`` times."""
        n = n % 3
        alignment = self.alignment
        for _ in range(n):
            alignment = {"xy": "yz", "yz": "zx", "zx": "xy"}[alignment]
        lattice = None if self.lattice is None else self.lattice.permute(n)
        kpar = None if self.kpar is None else self.kpar.permute(n)
        return _new(
            PlaneWaveBasisByComp,
            self._fields(self.pol, self.k1, self.k2, alignment, lattice, kpar),
        )

    def kvecs(self, k0, material=None, modetype="up") -> tuple:
        """Wave vectors ``(kx, ky, kz)`` with the third from the dispersion relation.

        Args:
            k0: Vacuum wave number, scalar or ``(K,)``.
            material: :class:`Material` or tuple. Defaults to vacuum.
            modetype: ``up`` (``down``): propagation along the positive (negative)
                axis orthogonal to the alignment.

        Returns:
            Three arrays of shape ``(K, N)`` (``(N,)`` for scalar ``k0`` and material).
        """
        if modetype not in ("up", "down"):
            raise ValueError("modetype not recognized")
        k3 = _material(material).kzs(k0, self.k1, self.k2, self.pol)
        k3 = k3 if modetype == "up" else -k3
        k1, k2 = jnp.broadcast_arrays(self.k1, self.k2, k3)[:2]
        if self.alignment == "yz":
            return k3, k1, k2
        if self.alignment == "zx":
            return k2, k3, k1
        return k1, k2, k3

    def byunitvector(self, k0, material=None, modetype="up"):
        """Complete basis :class:`PlaneWaveBasisByUnitVector` (_core.py:1072).

        treams swaps the components for the alignment ``"zy"`` instead of ``"zx"``
        (D31), so its ``zx`` result is wrong; here ``kvecs`` is used for all alignments.
        """
        kx, ky, kz = self.kvecs(k0, material, modetype)
        fields = PlaneWaveBasisByUnitVector._fields(
            self.pol, kx, ky, kz, self.lattice, self.kpar
        )
        return _new(PlaneWaveBasisByUnitVector, fields)
