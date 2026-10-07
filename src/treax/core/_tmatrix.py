"""K-batched T-matrices of spherical waves (port of ``treams._tmatrix``, #57).

A :class:`TMatrix` is a :class:`PhysicsArray` ``(K, N, N)`` with a
:class:`SphericalWaveBasis` on both axes, ``modetype = ("singular", "regular")``,
``k0 (K,)`` and an embedding material (scalar or ``(K,)`` parameters). Results of
operations are plain :class:`PhysicsArray` (treams' ``relax``), except for the
interaction solves, which return T-matrices.

Cross sections and the other derived quantities are returned per wave number, shape
``(K,)``. They need a real embedding material (checked when it is concrete).

The illumination helpers (``plane_wave``, ``plane_wave_angle``, ``spherical_wave``,
``cylindrical_wave``) return 1d :class:`PhysicsArray` ``(K, N)`` (``K = 1`` unless
``k0`` has a K axis and the coefficients depend on it).
"""

from __future__ import annotations

import warnings
from typing import ClassVar

import jax
import jax.numpy as jnp
import numpy as np

from treax import _config, coeffs
from treax import special as sp
from treax.core._bases import (
    CylindricalWaveBasis,
    PlaneWaveBasisByComp,
    PlaneWaveBasisByUnitVector,
    SphericalWaveBasis,
    _new,
)
from treax.core._material import Material
from treax.core._operators import Expand, expand, expandlattice
from treax.core._physicsarray import PhysicsArray, _merge_axes, _transparent
from treax.core._util import HashableArray, as_inexact, is_concrete

__all__ = [
    "TMatrix",
    "TMatrixC",
    "cylindrical_wave",
    "plane_wave",
    "plane_wave_angle",
    "spherical_wave",
]


def _material_real(material) -> bool:
    try:
        return material.isreal
    except ValueError:  # traced: assume the caller knows
        return True


def _material_chiral(material) -> bool:
    try:
        return material.ischiral
    except ValueError:
        return True


@jax.custom_jvp
def _block_diag(*blocks):
    """Block-diagonal ``(..., N, N)`` matrix of square ``(..., m, m)`` blocks.

    The primal is a chain of in-place block updates (a single scatter is two orders of
    magnitude slower on GPUs). The chain transposes into one full copy per block, so
    the tangent is built from padded rows instead, which transposes into slices.
    """
    n = sum(b.shape[-1] for b in blocks)
    out = jnp.zeros((*blocks[0].shape[:-2], n, n), jnp.result_type(*blocks))
    i = 0
    for b in blocks:
        m = b.shape[-1]
        out = out.at[..., i : i + m, i : i + m].set(b)
        i += m
    return out


@_block_diag.defjvp
def _block_diag_jvp(primals, tangents):
    out = _block_diag(*primals)
    n, i, rows = out.shape[-1], 0, []
    for t in tangents:
        m = t.shape[-1]
        pad = [(0, 0)] * (t.ndim - 1) + [(i, n - i - m)]
        rows.append(jnp.pad(t.astype(out.dtype), pad))
        i += m
    return out, jnp.concatenate(rows, -2)


#: smallest number of modes for the block path (dense is faster below, measured on CPU)
_BLOCK_MIN_MODES = 512


def _blockdiag_matmul(t, c, pidx):
    """``t @ c`` exploiting a block-diagonal ``t`` (one block per origin ``pidx``).

    The T-matrix of an unsolved cluster is block diagonal (``TMatrix.cluster``), so
    ``T C`` needs ``N^2 n`` instead of ``N^3`` operations (treams-rs keeps the blocks
    as well, ``cluster/interaction.rs``). Whether ``t`` is block diagonal is checked
    on the values (an ``N^2`` pass): otherwise, or for blocks of unequal size, the
    dense product is computed.
    """
    pidx = np.asarray(pidx)
    npos = int(pidx.max(initial=0)) + 1
    counts = np.bincount(pidx, minlength=npos)
    # small systems: the dense product is cheaper than the check and the gathers
    if npos < 2 or len(pidx) < _BLOCK_MIN_MODES or np.any(counts != counts[0]):
        return t @ c
    idx = np.stack([np.flatnonzero(pidx == p) for p in range(npos)])  # (P, n)
    rows, cols = idx[:, :, None], idx[:, None, :]
    blocks = t[..., rows, cols]  # (K, P, n, n)
    off = t.at[..., rows, cols].set(0)

    def blocked():
        out = jnp.einsum("...pij,...pjn->...pin", blocks, c[..., idx, :])
        shape = jnp.broadcast_shapes(t.shape[:-2], c.shape[:-2]) + c.shape[-2:]
        dtype = jnp.result_type(t, c)
        return jnp.zeros(shape, dtype).at[..., idx, :].set(out.astype(dtype))

    return jax.lax.cond(jnp.all(off == 0), blocked, lambda: t @ c)


def _one_minus_tc(t, c):
    """``1 - T C`` with the annotations of ``t @ c`` (``PhysicsArray.__matmul__``)."""
    _merge_axes(t._axes(-1), c._axes(0))
    axes = _transparent([t._axes(0), c._axes(1)], t, c)
    data = _blockdiag_matmul(t.data, c.data, t.basis.pidx)
    eye = jnp.eye(len(t.basis), dtype=data.dtype)
    return t._with(eye - data, axes, t.k0 if t.k0 is not None else c.k0)


class _Interaction:
    """``T.interaction``: ``1 - T C`` with the coupling ``C`` between the origins."""

    def __init__(self, tmat):
        self._t = tmat

    def __call__(self) -> PhysicsArray:
        """The matrix ``1 - T C`` (_tmatrix.py:18)."""
        t = self._t
        c = expand(
            t.basis, ("regular", "singular"), k0=t.k0, material=t.material,
            poltype=t.poltype,
        )  # fmt: skip
        return _one_minus_tc(t, c)

    def solve(self) -> TMatrix:
        """The T-matrix of the coupled system ``(1 - T C)^{-1} T`` (batched solve)."""
        return self._t._like(jnp.linalg.solve(self().data, self._t.data))


class _LatticeInteraction:
    """``T.latticeinteraction``: ``1 - T C_lattice`` for a periodic arrangement."""

    def __init__(self, tmat):
        self._t = tmat

    def _coupling(self, lattice, kpar, eta, nshells):
        t = self._t
        return expandlattice(
            lattice, kpar, t.basis, eta=eta, k0=t.k0, material=t.material,
            poltype=t.poltype, nshells=nshells,
        )  # fmt: skip

    def _matrix(self, c):
        return _one_minus_tc(self._t, c)

    def __call__(self, lattice, kpar, *, eta=0, nshells=None) -> PhysicsArray:
        """The matrix ``1 - T C_lattice`` (_tmatrix.py:37).

        ``lattice`` and ``kpar`` may be traced; ``nshells = (n_real, n_rec)`` fixes
        the truncation of the lattice sums (see :func:`treax.lattice.estimate_nshells`).
        """
        return self._matrix(self._coupling(lattice, kpar, eta, nshells))

    def solve(self, lattice, kpar, *, eta=0, nshells=None) -> TMatrix:
        """The T-matrix of the periodic arrangement (the lattice sums once)."""
        c = self._coupling(lattice, kpar, eta, nshells)
        data = jnp.linalg.solve(self._matrix(c).data, self._t.data)
        return self._t._like(data, lattice=c.lattice, kpar=c.kpar)


class _TMatrixBase(PhysicsArray):
    """Shared part of :class:`TMatrix` and :class:`TMatrixC`.

    Args:
        data: ``(K, N, N)`` (or ``(N, N)``, then ``K = 1``).
        k0: Vacuum wave number, scalar or ``(K,)``.
        basis: Basis of the class; defaults to the default basis of length N.
        material: Embedding material; defaults to vacuum.
        poltype: Polarization type; defaults to ``treax._config.POLTYPE``.
        modetype: Must be ``("singular", "regular")`` (or ``None``).
        lattice: Optional lattice of a periodic arrangement.
        kpar: Optional tangential wave vector of a periodic arrangement.
    """

    def __init__(
        self,
        data,
        k0,
        basis=None,
        *,
        material=None,
        poltype=None,
        modetype=None,
        lattice=None,
        kpar=None,
    ):
        """Initialization."""
        data = jnp.asarray(data)
        if data.ndim == 2:
            data = data[None]
        if data.ndim != 3 or data.shape[1] != data.shape[2]:
            raise ValueError(f"invalid shape: '{data.shape[1:]}'")
        if k0 is None:
            raise ValueError("invalid k0")
        poltype = _config.POLTYPE if poltype is None else poltype
        if poltype not in ("parity", "helicity"):
            raise ValueError("invalid poltype")
        if modetype is not None:
            mt = (modetype,) * 2 if isinstance(modetype, str) else tuple(modetype)
            if mt[0] not in (None, "singular") or mt[1] not in (None, "regular"):
                raise ValueError("invalid modetype")
        if basis is None:
            basis = self._default_basis(data.shape[-1])
        if not isinstance(basis, self._basis_cls):
            name = self._basis_cls.__name__
            raise ValueError(f"{type(self).__name__} needs a {name}")
        material = Material() if material is None else Material(material)
        super().__init__(
            data, k0, basis, poltype, ("singular", "regular"), material=material,
            lattice=lattice, kpar=kpar,
        )  # fmt: skip
        if self.k0.shape[0] not in (1, self.data.shape[0]):
            raise ValueError("k0 does not match the K axis")

    # A T-matrix has one embedding, lattice and kpar for both axes. Read them from the
    # first axis: under jit the per-axis copies are distinct tracers and could not be
    # collapsed.
    @property
    def material(self):
        """The embedding material."""
        return self.materials[0]

    @property
    def lattice(self):
        """Lattice of a periodic arrangement (or ``None``)."""
        return self.lattices[0]

    @property
    def kpar(self):
        """Tangential wave vector of a periodic arrangement (or ``None``)."""
        return self.kpars[0]

    def _like(self, data, **changes):
        """T-matrix of the same class with new data and the annotations of ``self``."""
        kwargs = dict(
            material=self.material, poltype=self.poltype, lattice=self.lattice,
            kpar=self.kpar,
        )  # fmt: skip
        basis = changes.pop("basis", self.basis)
        kwargs.update(changes)
        return type(self)(data, self.k0, basis, **kwargs)

    # ------------------------------------------------------------- constructors

    @classmethod
    def cluster(cls, tmats, positions):
        """Block-diagonal T-matrix of several objects (_tmatrix.py:166).

        Args:
            tmats: Global T-matrices with the same ``k0``, material and poltype.
            positions: Positions ``(P, 3)`` of the objects (dynamic).
        """
        for tm in tmats:
            if not tm.basis.isglobal:
                raise ValueError("global basis required")
        positions = jnp.atleast_2d(jnp.asarray(positions, float))
        if len(tmats) < positions.shape[0]:
            warnings.warn(
                f"specified more positions ({positions.shape[0]})"
                f" than T-matrices ({len(tmats)})",
                stacklevel=2,
            )
        elif len(tmats) > positions.shape[0]:
            raise ValueError(
                f"'{len(tmats)}' T-matrices but only '{positions.shape[0]}' positions"
            )
        first = tmats[0]
        for tm in tmats[1:]:
            if tm.poltype != first.poltype:
                raise ValueError(f"incompatible poltypes: '{first.poltype}', "
                                 f"'{tm.poltype}'")  # fmt: skip
            for name, a, b in (("material", first.material, tm.material),
                               ("k0", first.k0, tm.k0)):  # fmt: skip
                if is_concrete(a if name == "k0" else a.epsilon) and is_concrete(
                    b if name == "k0" else b.epsilon
                ):
                    same = (a == b) if name == "material" else np.array_equal(a, b)
                    if not same:
                        raise ValueError(f"incompatible {name}: '{a}' and '{b}'")
        basis = cls._cluster_basis(tmats, positions)
        datas = [tm.data for tm in tmats]
        kk = max(d.shape[0] for d in datas)
        data = _block_diag(*(jnp.broadcast_to(d, (kk, *d.shape[-2:])) for d in datas))
        return cls(data, first.k0, basis, material=first.material,
                   poltype=first.poltype)  # fmt: skip

    # ---------------------------------------------------------------- properties

    @property
    def interaction(self) -> _Interaction:
        """``1 - T C`` and its solve for clusters (``T.interaction.solve()``)."""
        return _Interaction(self)

    @property
    def latticeinteraction(self) -> _LatticeInteraction:
        """``1 - T C_lattice`` and its solve for periodic arrangements."""
        return _LatticeInteraction(self)

    @property
    def ks(self) -> jnp.ndarray:
        """Wave numbers in the embedding ``(K, 2)`` for both helicities."""
        return jnp.atleast_2d(self.material.ks(self.k0))

    @property
    def isglobal(self) -> bool:
        """Single origin and no lattice."""
        return self.basis.isglobal and self.lattice is None and self.kpar is None

    def _check_global(self, helicity=False, real=True):
        if not self.isglobal or (real and not _material_real(self.material)):
            raise NotImplementedError
        if helicity and self.poltype != "helicity":
            raise NotImplementedError

    def _ks_pol(self):
        """Wave number of the polarization of each mode ``(K, N)``."""
        return self.ks[:, self.basis.pol]

    def __getitem__(self, key):
        """A sub-basis selects the modes on both axes (_tmatrix.py:445).

        The result is a T-matrix of the same class in the sub-basis (other keys give
        a :class:`PhysicsArray`).
        """
        if isinstance(key, self._basis_cls):
            sub = super().__getitem__((key, key))
            return self._like(sub.data, basis=sub.bases[0])
        return super().__getitem__(key)


class TMatrix(_TMatrixBase):
    """T-matrix with a spherical wave basis (_tmatrix.py:55).

    Args:
        data: ``(K, N, N)`` (or ``(N, N)``, then ``K = 1``).
        k0: Vacuum wave number, scalar or ``(K,)``.
        basis: :class:`SphericalWaveBasis`; defaults to the default basis of length N.
        material: Embedding material; defaults to vacuum.
        poltype: Polarization type; defaults to ``treax._config.POLTYPE``.
        modetype: Must be ``("singular", "regular")`` (or ``None``).
        lattice: Optional lattice of a periodic arrangement.
        kpar: Optional tangential wave vector of a periodic arrangement.
    """

    _basis_cls: ClassVar[type] = SphericalWaveBasis

    @staticmethod
    def _default_basis(n):
        return SphericalWaveBasis.default(SphericalWaveBasis.defaultlmax(n))

    @staticmethod
    def _cluster_basis(tmats, positions):
        table = np.concatenate(
            [
                np.column_stack([np.full(len(tm.basis), j), tm.basis.l, tm.basis.m,
                                 tm.basis.pol])
                for j, tm in enumerate(tmats)
            ]
        )  # fmt: skip
        return SphericalWaveBasis(HashableArray(table), positions)

    @classmethod
    def sphere(cls, lmax, k0, radii, materials, poltype=None) -> TMatrix:
        """T-matrix of a (multilayer) sphere (_tmatrix.py:117).

        Args:
            lmax: Maximal degree (static).
            k0: Vacuum wave number, scalar or ``(K,)``.
            radii: Radius, or radii of the shells from the inside out (``(L,)``, each
                entry scalar or ``(K,)``).
            materials: ``L + 1`` materials from the inside out; the last one embeds.
                Their parameters may be ``(K,)`` (dispersion).
            poltype: Polarization type of the result.
        """
        poltype = _config.POLTYPE if poltype is None else poltype
        materials = [Material(m) for m in materials]
        radii = jnp.asarray(radii, float)
        radii = radii[None] if radii.ndim == 0 else radii  # (L,) or (L, K)
        if radii.shape[0] != len(materials) - 1:
            raise ValueError("incompatible lengths of radii and materials")
        k0 = jnp.atleast_1d(as_inexact(k0))
        x = k0[:, None] * (radii[None, :] if radii.ndim == 1 else radii.T)
        params = [
            jnp.stack(jnp.broadcast_arrays(*(getattr(m, n) for m in materials)), -1)
            for n in ("epsilon", "mu", "kappa")
        ]
        mie = coeffs.mie_table(lmax, x, *params)  # (K, lmax + 1, 2, 2)
        basis = SphericalWaveBasis.default(lmax)
        same = (basis.l[:, None] == basis.l[None, :]) & (
            basis.m[:, None] == basis.m[None, :]
        )
        vals = mie[..., basis.l[:, None], basis.pol[:, None], basis.pol[None, :]]
        tmat = jnp.where(same, vals, 0j)
        res = cls(tmat, k0, basis, material=materials[-1], poltype="helicity")
        if poltype == "helicity":
            return res
        data = res.changepoltype(poltype).data
        data = jnp.where(jnp.eye(len(basis), dtype=bool), data, 0)
        return cls(data, k0, basis, material=materials[-1], poltype=poltype)

    @classmethod
    def spheres(cls, lmax, k0, radii, materials, poltype=None) -> list[TMatrix]:
        """T-matrices of several spheres of the same materials, in one batch.

        Equals ``[TMatrix.sphere(lmax, k0, r, materials, poltype) for r in radii]``,
        but the Mie coefficients of all spheres are computed by one call with the
        spheres stacked on the ``K`` axis. Inside ``jit`` this compiles the Mie
        recurrences once instead of once per sphere, which dominates the compile
        time of large clusters (docs/performance.md).

        Args:
            lmax: Maximal degree (static).
            k0: Vacuum wave number, scalar or ``(K,)``; real or complex.
            radii: Radii ``(S,)`` of ``S`` homogeneous spheres, or ``(S, L)`` shell
                radii from the inside out.
            materials: ``L + 1`` materials from the inside out, shared by all
                spheres; parameters may be ``(K,)``.
            poltype: Polarization type of the results.

        Returns:
            A list of ``S`` T-matrices ``(K, N, N)``.
        """
        materials = [Material(m) for m in materials]
        radii = jnp.asarray(radii, float)
        radii = radii[:, None] if radii.ndim == 1 else radii  # (S, L)
        if radii.ndim != 2:
            raise ValueError("radii must have shape (S,) or (S, L)")
        k0 = jnp.atleast_1d(as_inexact(k0))  # complex frequencies, as sphere
        ns, nk = radii.shape[0], k0.shape[0]
        flat = [
            Material(*(jnp.tile(jnp.broadcast_to(getattr(m, n), (nk,)), ns)
                       for n in ("epsilon", "mu", "kappa")))
            for m in materials
        ]  # fmt: skip
        r = jnp.repeat(radii, nk, axis=0).T  # (L, S K)
        res = cls.sphere(lmax, jnp.tile(k0, ns), r, flat, poltype)
        data = res.data.reshape((ns, nk, *res.data.shape[1:]))
        return [
            cls(d, k0, res.basis, material=materials[-1], poltype=res.poltype)
            for d in data
        ]

    @property
    def xs_ext_avg(self) -> jnp.ndarray:
        r"""Orientation-averaged extinction cross section ``(K,)`` (_tmatrix.py:233).

        :math:`-2 \pi \sum_{slm} \Re(T_{slm,slm}) / k_s^2`.
        """
        self._check_global()
        diag = jnp.diagonal(self.data, axis1=-2, axis2=-1).real
        return -2 * np.pi * jnp.sum(diag / jnp.real(self._ks_pol()) ** 2, -1)

    @property
    def xs_sca_avg(self) -> jnp.ndarray:
        r"""Orientation-averaged scattering cross section ``(K,)`` (_tmatrix.py:266).

        :math:`2 \pi \sum |T_{slm,s'l'm'}|^2 / k_s^2`.
        """
        self._check_global()
        ks = jnp.real(self._ks_pol())[..., :, None]
        return 2 * np.pi * jnp.sum(jnp.abs(self.data) ** 2 / ks**2, (-2, -1))

    @property
    def cd(self) -> jnp.ndarray:
        """Circular dichroism of the averaged absorption ``(K,)`` (_tmatrix.py:290)."""
        self._check_global(helicity=True)
        sel = np.asarray(self.basis.pol, bool)
        ks, ksp = jnp.real(self.ks), jnp.real(self._ks_pol())[..., :, None]
        diag = jnp.diagonal(self.data, axis1=-2, axis2=-1).real
        sq = jnp.abs(self.data / ksp) ** 2

        def absorption(mask, k):
            return -jnp.sum(diag[..., mask], -1) / k**2 - jnp.sum(
                sq[..., mask], (-2, -1)
            )

        plus, minus = absorption(sel, ks[:, 1]), absorption(~sel, ks[:, 0])
        return (plus - minus) / (plus + minus)

    @property
    def chi(self) -> jnp.ndarray:
        """Electromagnetic chirality ``(K,)`` (_tmatrix.py:325)."""
        self._check_global(helicity=True, real=False)
        neg, pos = self.basis.pol == 0, self.basis.pol == 1
        t = self.data

        def sv(a, b):
            return jnp.linalg.svd(t[..., a, :][..., :, b], compute_uv=False)

        plus = jnp.concatenate([sv(pos, pos), sv(pos, neg)], -1)
        minus = jnp.concatenate([sv(neg, neg), sv(neg, pos)], -1)
        norm = jnp.sqrt(jnp.sum(jnp.abs(t) ** 2, (-2, -1)))
        return jnp.linalg.norm(plus - minus, axis=-1) / norm

    @property
    def db(self) -> jnp.ndarray:
        """Duality breaking ``(K,)`` (_tmatrix.py:345)."""
        self._check_global(helicity=True, real=False)
        neg, pos = self.basis.pol == 0, self.basis.pol == 1
        t = self.data
        cross = jnp.sum(jnp.abs(t[..., pos, :][..., :, neg]) ** 2, (-2, -1)) + jnp.sum(
            jnp.abs(t[..., neg, :][..., :, pos]) ** 2, (-2, -1)
        )
        return cross / jnp.sum(jnp.abs(t) ** 2, (-2, -1))

    def xs(self, illu, flux=0.5) -> tuple:
        r"""Scattering and extinction cross sections ``(K,)`` (_tmatrix.py:368).

        Args:
            illu: Illumination coefficients, a 1d :class:`PhysicsArray` ``(K, N)``; it
                is expanded into the T-matrix basis if it has another basis.
            flux: Incoming flux (0.5 for a unit plane wave).

        Returns:
            ``(sigma_sca, sigma_ext)``.
        """
        if not _material_real(self.material):
            raise NotImplementedError
        if not isinstance(illu, PhysicsArray):
            illu = PhysicsArray(jnp.atleast_2d(illu), basis=self.basis)
        if not isinstance(illu.basis, SphericalWaveBasis):
            illu = expand(
                (self.basis, illu.basis), illu.modetype, k0=self.k0,
                material=self.material, poltype=self.poltype,
            ) @ illu  # fmt: skip
        a = illu.data
        p = (self.data @ a[..., None])[..., 0]
        p_invksq = p / self._ks_pol() ** 2
        c = expand(
            self.basis, "singular", k0=self.k0, material=self.material,
            poltype=self.poltype,
        ).data  # fmt: skip
        cp = (c @ p_invksq[..., None])[..., 0]
        sca = 0.5 * jnp.real(jnp.sum(jnp.conj(p) * cp, -1)) / flux
        ext = -0.5 * jnp.real(jnp.sum(jnp.conj(a) * p_invksq, -1)) / flux
        return sca, ext

    def valid_points(self, grid, radii):
        """Grid points outside all circumscribing spheres (_tmatrix.py:420)."""
        grid = jnp.asarray(grid)
        if grid.shape[-1] != 3:
            raise ValueError("invalid grid")
        if len(radii) != len(self.basis.positions):
            raise ValueError("invalid length of 'radii'")
        res = jnp.ones(grid.shape[:-1], bool)
        for r, p in zip(radii, self.basis.positions, strict=True):
            res &= jnp.sum((grid - p) ** 2, axis=-1) > r * r
        return res


class TMatrixC(_TMatrixBase):
    """T-matrix with a cylindrical wave basis (_tmatrix.py:455).

    Args:
        data: ``(K, N, N)`` (or ``(N, N)``, then ``K = 1``).
        k0: Vacuum wave number, scalar or ``(K,)``.
        basis: :class:`CylindricalWaveBasis`; defaults to ``kz = 0`` and the
            ``mmax`` of length N.
        material: Embedding material; defaults to vacuum.
        poltype: Polarization type; defaults to ``treax._config.POLTYPE``.
        modetype: Must be ``("singular", "regular")`` (or ``None``).
        lattice: Optional lattice of a periodic arrangement.
        kpar: Optional tangential wave vector of a periodic arrangement.
    """

    _basis_cls: ClassVar[type] = CylindricalWaveBasis

    @staticmethod
    def _default_basis(n):
        return CylindricalWaveBasis.default([0], CylindricalWaveBasis.defaultmmax(n))

    @staticmethod
    def _cluster_basis(tmats, positions):
        table = np.concatenate(
            [
                np.column_stack([np.full(len(tm.basis), j), tm.basis.m, tm.basis.pol])
                for j, tm in enumerate(tmats)
            ]
        )
        kz = jnp.concatenate([jnp.asarray(tm.basis.kz) for tm in tmats], -1)
        fields = CylindricalWaveBasis._fields(table, kz, positions, None, None)
        return _new(CylindricalWaveBasis, fields)

    @property
    def krhos(self) -> jnp.ndarray:
        r"""Radial wave numbers :math:`\sqrt{k^2 - k_z^2}` of the modes ``(K, N)``."""
        return jnp.atleast_2d(
            self.material.krhos(self.k0, self.basis.kz, self.basis.pol)
        )

    @classmethod
    def cylinder(cls, kzs, mmax, k0, radii, materials) -> TMatrixC:
        """T-matrix of a (multilayer) infinite cylinder (_tmatrix.py:526).

        Args:
            kzs: z components of the wave vector ``(nkz,)`` (dynamic).
            mmax: Maximal order (static).
            k0: Vacuum wave number, scalar or ``(K,)``.
            radii: Radius, or radii of the shells from the inside out (``(L,)``, each
                entry scalar or ``(K,)``).
            materials: ``L + 1`` materials from the inside out; the last one embeds.
        """
        materials = [Material(m) for m in materials]
        kzs = jnp.atleast_1d(as_inexact(kzs))
        radii = jnp.asarray(radii, float)
        radii = radii[None] if radii.ndim == 0 else radii  # (L,) or (L, K)
        if radii.shape[0] != len(materials) - 1:
            raise ValueError("incompatible lengths of radii and materials")
        k0 = jnp.atleast_1d(as_inexact(k0))
        rad = radii[None, None, :] if radii.ndim == 1 else radii.T[:, None, :]
        params = [
            jnp.stack(jnp.broadcast_arrays(*(getattr(m, n) for m in materials)), -1)
            for n in ("epsilon", "mu", "kappa")
        ]
        params = [p[..., None, :] if p.ndim > 1 else p for p in params]
        mie = coeffs.mie_cyl_table(
            mmax, kzs[None, :], k0[:, None], rad, *params
        )  # (K, nkz, 2 mmax + 1, 2, 2)
        basis = CylindricalWaveBasis.default(kzs, mmax)
        ikz = np.arange(len(basis)) // (2 * (2 * mmax + 1))
        same = (ikz[:, None] == ikz[None, :]) & (basis.m[:, None] == basis.m[None, :])
        vals = mie[
            :, ikz[:, None], basis.m[:, None] + mmax, basis.pol[:, None],
            basis.pol[None, :],
        ]  # fmt: skip
        tmat = jnp.where(same, vals, 0j)
        return cls(tmat, k0, basis, material=materials[-1], poltype="helicity")

    @classmethod
    def from_array(cls, tm, basis, *, eta=0, nshells=None) -> TMatrixC:
        """Cylindrical T-matrix of a 1d array of spherical T-matrices (_tmatrix.py:625).

        Args:
            tm: :class:`TMatrix` with ``lattice`` (1d, along z) and ``kpar``.
            basis: Cylindrical wave basis of the result.
            eta: Ewald split parameter (0: automatic).
            nshells: Shell counts ``(n_real, n_rec)`` of the lattice sums (see
                :func:`treax.lattice.estimate_nshells`); None: host pre-pass.
        """
        x = (tm @ Expand(basis).inv).expandlattice(
            basis=basis, eta=eta, nshells=nshells
        )
        return cls(
            x.data, tm.k0, basis, material=tm.material, poltype=tm.poltype,
            lattice=tm.lattice, kpar=tm.kpar,
        )  # fmt: skip

    def _nkz(self):
        """Number of distinct ``kz`` (traceable: each mode counts 1 / multiplicity)."""
        kz = jnp.asarray(self.basis.kz)
        same = kz[..., :, None] == kz[..., None, :]
        return jnp.sum(1.0 / jnp.sum(same, -1), -1)

    @property
    def xw_ext_avg(self) -> jnp.ndarray:
        r"""Averaged extinction cross width ``(K,)`` (_tmatrix.py:633).

        :math:`-\frac{2}{n_{k_z}} \sum \Re(T_{sk_zm,sk_zm}) / k_s`.
        """
        self._check_global()
        diag = jnp.diagonal(self.data, axis1=-2, axis2=-1).real
        return -2 * jnp.sum(diag / jnp.real(self._ks_pol()), -1) / self._nkz()

    @property
    def xw_sca_avg(self) -> jnp.ndarray:
        r"""Averaged scattering cross width ``(K,)`` (_tmatrix.py:671).

        :math:`\frac{2}{n_{k_z}} \sum |T|^2 / k_s`.
        """
        self._check_global()
        ks = jnp.real(self._ks_pol())[..., :, None]
        return 2 * jnp.sum(jnp.abs(self.data) ** 2 / ks, (-2, -1)) / self._nkz()

    def xw(self, illu, flux=0.5) -> tuple:
        r"""Scattering and extinction cross widths ``(K,)`` (_tmatrix.py:707).

        Args:
            illu: Illumination coefficients, a 1d :class:`PhysicsArray` ``(K, N)``; it
                is expanded into the T-matrix basis if it has another basis.
            flux: Incoming flux (0.5 for a unit plane wave).

        Returns:
            ``(lambda_sca, lambda_ext)``.
        """
        if not _material_real(self.material):
            raise NotImplementedError
        if not isinstance(illu, PhysicsArray):
            illu = PhysicsArray(jnp.atleast_2d(illu), basis=self.basis)
        if not isinstance(illu.basis, CylindricalWaveBasis):
            illu = expand(
                (self.basis, illu.basis), illu.modetype, k0=self.k0,
                material=self.material, poltype=self.poltype,
            ) @ illu  # fmt: skip
        a = illu.data
        p = (self.data @ a[..., None])[..., 0]
        p_invk = p / self._ks_pol()
        c = expand(
            self.basis, "singular", k0=self.k0, material=self.material,
            poltype=self.poltype,
        ).data  # fmt: skip
        cp = (c @ p_invk[..., None])[..., 0]
        sca = 2 * jnp.real(jnp.sum(jnp.conj(p) * cp, -1)) / flux
        ext = -2 * jnp.real(jnp.sum(jnp.conj(a) * p_invk, -1)) / flux
        return sca, ext

    def valid_points(self, grid, radii):
        """Grid points outside all circumscribing cylinders (_tmatrix.py:760)."""
        grid = jnp.asarray(grid)
        if grid.shape[-1] not in (2, 3):
            raise ValueError("invalid grid")
        if len(radii) != len(self.basis.positions):
            raise ValueError("invalid length of 'radii'")
        res = jnp.ones(grid.shape[:-1], bool)
        for r, p in zip(radii, self.basis.positions, strict=True):
            res &= jnp.sum((grid[..., :2] - p[:2]) ** 2, axis=-1) > r * r
        return res


# ---------------------------------------------------------------- illuminations


def _k_axis(data, k0):
    """Give coefficients ``(N,)`` a K axis matching ``k0``."""
    data = jnp.asarray(data)
    if data.ndim == 1:
        data = data[None]
    if k0 is not None:
        kk = jnp.atleast_1d(jnp.asarray(k0)).shape[0]
        data = jnp.broadcast_to(data, (max(kk, data.shape[0]), data.shape[-1]))
    return data


def _pol_amplitudes(pol):
    """Amplitudes per polarization index for an integer ``pol``, else ``None``."""
    if np.ndim(pol) == 0:
        if pol in (0, -1):
            return jnp.array([1.0, 0.0])
        if pol == 1:
            return jnp.array([0.0, 1.0])
        raise ValueError(f"invalid 'pol': {pol}")
    if len(pol) == 2:
        return jnp.asarray(pol)
    return None


def _from_field(kx, ky, kz, field, poltype):
    """Amplitudes ``(..., 2)`` of a Cartesian field for the polarizations (0, 1)."""
    field = jnp.asarray(field)
    if poltype == "parity":
        m = sp.vpw_M(kx[..., 0], ky[..., 0], kz[..., 0], 0, 0, 0)
        n = sp.vpw_N(kx[..., 1], ky[..., 1], kz[..., 1], 0, 0, 0)
        return jnp.stack([-(m @ field), n @ field], -1)
    if poltype == "helicity":
        a = sp.vpw_A(kx, ky, kz, 0, 0, 0, np.array([1, 0]))
        return a @ field
    raise ValueError(f"invalid 'poltype': {poltype}")


def _plane_wave(kvec, pol, *, k0, basis, material, modetype, poltype):
    kvec = jnp.asarray(kvec, float)
    if basis is None:
        basis = PlaneWaveBasisByUnitVector.default(kvec[None])
    qvec = kvec / jnp.sqrt(jnp.sum(kvec**2))
    amp = _pol_amplitudes(pol)
    if amp is None:
        if k0 is not None and material is not None:
            ks = jnp.atleast_2d(Material(material).ks(k0))  # (K, 2)
        else:
            ks = jnp.ones((1, 2))
        kx, ky, kz = (ks * qvec[i] for i in range(3))
        poltype = _config.POLTYPE if poltype is None else poltype
        amp = _from_field(kx, ky, kz, pol, poltype)
    match = True
    for i, name in enumerate(("qx", "qy", "qz")):
        match = match & (jnp.abs(qvec[i] - getattr(basis, name)) < 1e-14)
    data = jnp.where(match, jnp.asarray(amp)[..., basis.pol], 0)
    return PhysicsArray(
        _k_axis(data, k0), k0, basis, poltype, modetype, material=material
    )


def _index_comp(basis, kpar, pol):
    """Index of the mode ``(kpar, pol)``; for a K axis it must be the same for all K.

    A traced index (``argmax`` of the matches) if ``kpar`` or the basis is traced.
    """
    if not (is_concrete(kpar) and is_concrete(basis.k1) and is_concrete(basis.k2)):
        k1, k2 = basis.k1, basis.k2
        hit = (jnp.abs(k1 - kpar[..., :1]) < 1e-14) & (
            jnp.abs(k2 - kpar[..., 1:]) < 1e-14
        )
        hit = jnp.all(jnp.atleast_2d(hit & (basis.pol == pol)), 0)
        return jnp.argmax(hit)
    k1, k2 = (np.asarray(getattr(basis, n)) for n in ("k1", "k2"))
    kp = np.asarray(kpar)
    hit = (np.abs(k1 - kp[..., :1]) < 1e-14) & (np.abs(k2 - kp[..., 1:]) < 1e-14)
    hit = np.all(np.atleast_2d(hit & (basis.pol == pol)), 0)
    idx = np.flatnonzero(hit)
    if idx.size == 0:
        raise ValueError(f"mode {(*kp.T, pol)} not in basis (for all wave numbers)")
    return int(idx[0])


def _plane_wave_partial(kpar, pol, *, k0, basis, material, modetype, poltype):
    kpar = jnp.asarray(kpar, float)
    if basis is None:
        basis = PlaneWaveBasisByComp.default(kpar[None])
    amp = _pol_amplitudes(pol)
    if amp is None:
        modetype = "up" if modetype is None else modetype
        if modetype not in ("up", "down"):
            raise ValueError(f"invalid 'modetype': {modetype}")
        poltype = _config.POLTYPE if poltype is None else poltype
        kvecs = basis.kvecs(k0, material, modetype)
        if poltype == "parity":
            cols = [_index_comp(basis, kpar, 0)] * 2
        else:
            cols = [_index_comp(basis, kpar, 1), _index_comp(basis, kpar, 0)]
        cols = jnp.stack(cols) if any(isinstance(c, jax.Array) for c in cols) else cols
        kx, ky, kz = (k[..., cols] for k in kvecs)
        amp = _from_field(kx, ky, kz, pol, poltype)
    match = (jnp.abs(kpar[..., :1] - basis.k1) < 1e-14) & (
        jnp.abs(kpar[..., 1:] - basis.k2) < 1e-14
    )
    data = jnp.where(match, jnp.asarray(amp)[..., basis.pol], 0)
    return PhysicsArray(
        _k_axis(data, k0), k0, basis, poltype, modetype, material=material
    )


def plane_wave(
    kvec, pol, *, k0=None, basis=None, material=None, modetype=None, poltype=None
) -> PhysicsArray:
    """Coefficients of a plane wave (_tmatrix.py:850).

    Args:
        kvec: Wave vector ``(3,)`` (direction) or tangential components ``(2,)``
            (partial basis), these also one per wave number ``(K, 2)``.
        pol: Polarization index (unit amplitude), two amplitudes, or the Cartesian
            electric field ``(3,)`` (longitudinal parts are dropped).
        k0: Vacuum wave number, scalar or ``(K,)``.
        basis: Plane wave basis; defaults to the single direction.
        material: Material.
        modetype: Mode type (``"up"``/``"down"`` for partial bases).
        poltype: Polarization type.
    """
    n = np.shape(kvec)[-1] if np.ndim(kvec) else 0
    if n == 2:
        fn = _plane_wave_partial
    elif n == 3 and np.ndim(kvec) == 1:
        fn = _plane_wave
    else:
        raise ValueError(f"invalid shape of 'kvec': {np.shape(kvec)}")
    return fn(
        kvec, pol, k0=k0, basis=basis, material=material, modetype=modetype,
        poltype=poltype,
    )  # fmt: skip


def plane_wave_angle(theta, phi, pol, **kwargs) -> PhysicsArray:
    """Plane wave in the direction given by the polar and azimuthal angles."""
    qvec = jnp.stack(
        [jnp.sin(theta) * jnp.cos(phi), jnp.sin(theta) * jnp.sin(phi), jnp.cos(theta)]
    )
    return plane_wave(qvec, pol, **kwargs)


def _one_hot(basis, key, k0, material, modetype, poltype):
    if not basis.isglobal:
        raise ValueError("basis must be global")
    keys = basis._keys(floats=not isinstance(basis, SphericalWaveBasis))
    try:
        idx = keys.index(key)
    except ValueError:
        raise ValueError(f"mode {key} not in basis") from None
    data = jnp.zeros(len(basis)).at[idx].set(1.0)
    return PhysicsArray(
        _k_axis(data, k0), k0, basis, poltype, modetype, material=material
    )


def spherical_wave(
    l,  # noqa: E741
    m,
    pol,
    *,
    k0=None,
    basis=None,
    material=None,
    modetype=None,
    poltype=None,  # noqa: E741
) -> PhysicsArray:
    """Unit coefficient vector of one spherical wave (_tmatrix.py:898)."""
    basis = SphericalWaveBasis.default(l) if basis is None else basis
    pidx = int(basis.pidx[0]) if len(basis) else 0
    return _one_hot(basis, (pidx, l, m, pol), k0, material, modetype, poltype)


def cylindrical_wave(
    kz, m, pol, *, k0=None, basis=None, material=None, modetype=None, poltype=None
) -> PhysicsArray:
    """Unit coefficient vector of one cylindrical wave (_tmatrix.py:920)."""
    if basis is None:
        basis = CylindricalWaveBasis.default([kz], abs(m))
    pidx = int(basis.pidx[0]) if len(basis) else 0
    key = (pidx, m, pol, (float(kz),))
    return _one_hot(basis, key, k0, material, modetype, poltype)
