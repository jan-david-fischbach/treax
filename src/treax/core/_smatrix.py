"""S-matrices of planar structures, K-batched (port of ``treams._smatrix``, #59).

An :class:`SMatrix` is a :class:`PhysicsArray` ``(K, N, N)`` in a partial plane wave
basis (:class:`PlaneWaveBasisByComp`) with the materials of its two sides. An
:class:`SMatrices` object holds the four blocks ``[[S_uu, S_ud], [S_du, S_dd]]``
(``u``: waves propagating up, ``d``: down; first index output) and is a PyTree, so the
whole stack can be built and evaluated under ``jit``/``grad``. The Redheffer star
product (:meth:`SMatrices.add`) is a batched ``(K, N, N)`` solve.

Transmission, reflection and the other derived quantities are ``(K,)`` arrays.
"""

from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp
import numpy as np

from treax import _config, coeffs
from treax.core._bases import PlaneWaveBasisByComp, PlaneWaveBasisByUnitVector
from treax.core._material import Material
from treax.core._operators import translate
from treax.core._physicsarray import PhysicsArray
from treax.core._tmatrix import TMatrixC
from treax.core._util import as_inexact

__all__ = ["SMatrices", "SMatrix", "chirality_density", "poynting_avg_z"]

_KEYS = {0: 0, "up": 0, 1: 1, "down": 1}


class SMatrix(PhysicsArray):
    """One block of an S-matrix in a partial plane wave basis (_smatrix.py:14).

    Args:
        data: ``(K, N, N)`` array or a :class:`PhysicsArray` whose annotations are the
            defaults.
        k0: Vacuum wave number, scalar or ``(K,)``.
        basis: :class:`PlaneWaveBasisByComp` (a :class:`PlaneWaveBasisByUnitVector` is
            converted with ``bycomp``).
        material: Material of both axes or the pair ``(out, in)``.
        modetype: ``("up"|"down", "up"|"down")``.
        poltype: Polarization type; defaults to ``treax._config.POLTYPE``.
        lattice: Optional lattice.
        kpar: Optional tangential wave vector.
    """

    def __init__(
        self,
        data,
        k0=None,
        basis=None,
        *,
        material=None,
        modetype=None,
        poltype=None,
        lattice=None,
        kpar=None,
    ):
        """Initialization."""
        if isinstance(data, PhysicsArray):
            k0 = data.k0 if k0 is None else k0
            basis = data.basis if basis is None else basis
            poltype = data.poltype if poltype is None else poltype
            lattice = data.lattice if lattice is None else lattice
            kpar = data.kpar if kpar is None else kpar
            data = data.data
        data = jnp.asarray(data)
        if data.ndim == 2:
            data = data[None]
        if data.ndim != 3 or data.shape[1] != data.shape[2]:
            raise ValueError(f"invalid shape: '{data.shape[1:]}'")
        if k0 is None:
            raise ValueError("invalid k0")
        poltype = _config.POLTYPE if poltype is None else poltype
        if isinstance(poltype, tuple):
            poltype = poltype[0] if poltype[0] == poltype[-1] else None
        if poltype not in ("parity", "helicity"):
            raise ValueError("invalid poltype")
        if not isinstance(material, tuple):
            material = (material, material)
        material = tuple(Material() if m is None else Material(m) for m in material)
        if basis is None:
            raise ValueError("basis not set")
        if isinstance(basis, tuple):
            basis = basis[0]
        if isinstance(basis, PlaneWaveBasisByUnitVector):
            basis = basis.bycomp(k0, "xy", material[0])
        if not isinstance(basis, PlaneWaveBasisByComp):
            raise ValueError("SMatrix needs a plane wave basis")
        super().__init__(
            data, k0, basis, poltype, modetype, material=material, lattice=lattice,
            kpar=kpar,
        )  # fmt: skip


class _SMatricesAttribute:
    """Apply an operator attribute to all four blocks (_smatrix.py:37)."""

    def __init__(self, name):
        self._name = name

    def __get__(self, obj, objtype=None):
        if obj is None:
            return self
        return _BoundSMatrices(self._name, obj)


class _BoundSMatrices:
    def __init__(self, name, obj):
        self._name, self._obj = name, obj

    def _map(self, method, *args, **kwargs):
        def one(s):
            attr = getattr(s, self._name)
            return (attr if method is None else getattr(attr, method))(*args, **kwargs)

        return SMatrices([[one(s) for s in row] for row in self._obj])

    def __call__(self, *args, **kwargs):
        return self._map(None, *args, **kwargs)

    def apply_left(self, *args, **kwargs):
        return self._map("apply_left", *args, **kwargs)

    def apply_right(self, *args, **kwargs):
        return self._map("apply_right", *args, **kwargs)


def _eye_like(s):
    return jnp.eye(s.shape[-1], dtype=s.dtype)


class SMatrices(eqx.Module):
    r"""The four S-matrix blocks of a planar structure (_smatrix.py:68).

    ``S[0, 0]`` maps up-going waves below to up-going waves above (transmission
    upwards), ``S[1, 0]`` reflects them; ``S[0, 1]`` reflects down-going waves from
    above and ``S[1, 1]`` transmits them downwards.

    Args:
        smats: 2x2 nested sequence of arrays or :class:`PhysicsArray` ``(K, N, N)``.
        material: Embedding materials ``(above, below)`` or one material; taken from
            the blocks if not given.
        k0: Vacuum wave number (if the blocks have none).
        basis: Partial plane wave basis (if the blocks have none).
        poltype: Polarization type.
    """

    sms: tuple

    def __init__(self, smats, **kwargs):
        """Initialization."""
        if len(smats) != 2 or len(smats[0]) != 2 or len(smats[1]) != 2:
            raise ValueError("invalid shape of S-matrices")
        material = kwargs.pop("material", None)
        if material is None:
            for (i, j), rev in (((0, 0), False), ((1, 1), True), ((0, 1), False),
                                ((1, 0), False)):  # fmt: skip
                mat = getattr(smats[i][j], "materials", None)
                if mat is not None and any(m is not None for m in mat):
                    material = tuple(mat[::-1]) if rev else tuple(mat)
                    break
            else:
                material = Material()
        if (
            isinstance(material, tuple)
            and len(material) == 2
            and not isinstance(material[0], int | float | complex)
        ):
            ma, mb = (Material() if m is None else Material(m) for m in material)
        else:
            ma = mb = Material(material)
        mats = [[(ma, mb), (ma, ma)], [(mb, mb), (mb, ma)]]
        modetypes = [[("up", "up"), ("up", "down")], [("down", "up"), ("down", "down")]]
        first = SMatrix(smats[0][0], material=mats[0][0], modetype=modetypes[0][0],
                        **kwargs)  # fmt: skip
        common = dict(k0=first.k0, basis=first.basis, poltype=first.poltype)
        common.update({k: v for k, v in kwargs.items() if k not in common})
        rows = []
        for i in range(2):
            row = []
            for j in range(2):
                if (i, j) == (0, 0):
                    row.append(first)
                    continue
                s = smats[i][j]
                data = s.data if isinstance(s, PhysicsArray) else s
                row.append(SMatrix(data, material=mats[i][j], modetype=modetypes[i][j],
                                   **common))  # fmt: skip
            rows.append(tuple(row))
        self.sms = tuple(rows)

    # ---------------------------------------------------------------- access

    def __getitem__(self, key):
        """``S[i]`` (a row), ``S[i, j]`` (a block); keys 0/1 or "up"/"down"."""
        if not isinstance(key, tuple):
            if key not in _KEYS:
                raise KeyError(f"invalid key: '{key}'")
            return self.sms[_KEYS[key]]
        if len(key) == 1:
            return self[key[0]]
        if len(key) != 2:
            raise KeyError(f"invalid key: '{key}'")
        return self.sms[_KEYS[key[0]]][_KEYS[key[1]]]

    def __len__(self):
        return 2

    def __iter__(self):
        return iter(self.sms)

    def __eq__(self, other) -> bool:
        """Blockwise equal within 1e-14 (needs concrete values)."""
        return all(
            bool(np.all(np.abs(np.asarray(self[i, j].data)
                               - np.asarray(_data(other[i][j]))) < 1e-14))
            for i in range(2) for j in range(2)
        )  # fmt: skip

    __hash__ = None

    @property
    def material(self):
        """Materials ``(above, below)`` (one value if equal)."""
        return self[0, 0].material

    @property
    def basis(self):
        """The partial plane wave basis."""
        return self[0, 0].basis

    @property
    def k0(self):
        """Vacuum wave number ``(K,)``."""
        return self[0, 0].k0

    @property
    def poltype(self):
        """Polarization type."""
        return self[0, 0].poltype

    permute = _SMatricesAttribute("permute")
    translate = _SMatricesAttribute("translate")
    rotate = _SMatricesAttribute("rotate")
    changepoltype = _SMatricesAttribute("changepoltype")

    def __repr__(self):
        return f"SMatrices(\n{self.sms!r}\n)"

    # ---------------------------------------------------------- constructors

    @classmethod
    def interface(cls, basis, k0, materials, poltype=None) -> SMatrices:
        """S-matrix of a planar interface at z = 0 (_smatrix.py:176).

        Args:
            basis: Partial plane wave basis.
            k0: Vacuum wave number, scalar or ``(K,)``.
            materials: ``(below, above)`` materials (``(K,)`` parameters allowed).
            poltype: Polarization type.
        """
        poltype = _config.POLTYPE if poltype is None else poltype
        materials = tuple(Material(m) for m in materials)
        k0 = jnp.atleast_1d(as_inexact(k0))
        ks = jnp.stack([jnp.atleast_2d(m.ks(k0)) for m in materials], -2)  # (K, 2, 2)
        pols = np.array([0, 1])
        kzs = jnp.stack(
            [jnp.atleast_2d(m.kzs(k0[:, None], basis.k1[..., None], basis.k2[
                ..., None], pols)).reshape(k0.shape[0], len(basis), 2)
             for m in materials], -2,
        )  # (K, N, 2 sides, 2 pols)  # fmt: skip
        zs = jnp.stack(
            [jnp.broadcast_to(m.impedance, k0.shape) for m in materials], -1
        )  # (K, 2)
        vals = coeffs.fresnel(ks[:, None], kzs, zs[:, None])  # (K, N, 2, 2, 2, 2)
        vals = jnp.moveaxis(vals, (2, 3), (-2, -1))  # (K, N, pout, pin, a, b)
        n = len(basis)
        cols = np.broadcast_to(np.arange(n)[None, :], (n, n))
        sel = vals[:, cols, basis.pol[:, None], basis.pol[None, :]]  # (K, N, N, 2, 2)
        same = (basis.k1[..., :, None] == basis.k1[..., None, :]) & (
            basis.k2[..., :, None] == basis.k2[..., None, :]
        )
        qs = jnp.where(same[..., None, None], sel, 0)
        blocks = [[qs[..., a, b] for b in range(2)] for a in range(2)]
        res = cls(blocks, k0=k0, basis=basis, material=materials[::-1],
                  poltype="helicity")  # fmt: skip
        if poltype == "helicity":
            return res
        res = res.changepoltype(poltype)
        eye = jnp.eye(n, dtype=bool)
        blocks = [
            [jnp.where(eye, res[i, j].data, 0) for j in range(2)] for i in range(2)
        ]
        return cls(blocks, k0=k0, basis=basis, material=materials[::-1],
                   poltype=poltype)  # fmt: skip

    @classmethod
    def propagation(cls, r, basis, k0, material=None, poltype=None) -> SMatrices:
        """Propagation over ``r`` in a homogeneous medium (_smatrix.py:280)."""
        poltype = _config.POLTYPE if poltype is None else poltype
        material = Material() if material is None else Material(material)
        r = jnp.asarray(r, float)
        kw = dict(basis=basis, k0=k0, material=material, poltype=poltype)
        sup = translate(r, modetype="up", **kw)
        sdown = translate(-r, modetype="down", **kw)
        zero = jnp.zeros_like(sup.data)
        return cls([[sup, zero], [zero, sdown]], basis=basis, k0=k0,
                   material=material, poltype=poltype)  # fmt: skip

    @classmethod
    def slab(cls, thickness, basis, k0, materials, poltype=None) -> SMatrices:
        """S-matrix of a (multilayer) slab (_smatrix.py:227).

        Args:
            thickness: Thickness of each inner layer (scalar or a list).
            basis: Partial plane wave basis.
            k0: Vacuum wave number.
            materials: Materials from below to above (one more than layers + 1).
            poltype: Polarization type.
        """
        if np.ndim(thickness) == 0 and not isinstance(thickness, list | tuple):
            thickness = [thickness]
        poltype = _config.POLTYPE if poltype is None else poltype
        res = cls.interface(basis, k0, materials[:2], poltype)
        for d, ma, mb in zip(thickness, materials[1:-1], materials[2:], strict=False):
            if np.ndim(d) == 0:
                d = jnp.stack([jnp.zeros(()), jnp.zeros(()), jnp.asarray(d, float)])
            res = res.add(cls.propagation(d, basis, k0, ma, poltype))
            res = res.add(cls.interface(basis, k0, (ma, mb), poltype))
        return res

    @classmethod
    def stack(cls, items) -> SMatrices:
        """Combine S-matrices from below to above (_smatrix.py:261)."""
        acc = items[0]
        for item in items[1:]:
            acc = acc.add(item)
        return acc

    @classmethod
    def from_array(cls, tm, basis) -> SMatrices:
        """S-matrix of a 2d array of objects (TMatrix) or 1d array (TMatrixC).

        The T-matrix needs ``lattice`` and ``kpar`` (_smatrix.py:318).
        """
        cyl = isinstance(tm, TMatrixC)
        if cyl:
            basis = basis.permute(-1)
        pu, pd = (tm.expandlattice(basis=basis, modetype=i) for i in ("up", "down"))
        au, ad = (tm.expand.eval_inv(basis, i) for i in ("up", "down"))
        eye = jnp.eye(len(basis))
        res = cls(
            [[eye + (pu @ au).data, (pu @ ad).data],
             [(pd @ au).data, eye + (pd @ ad).data]],
            k0=tm.k0, basis=basis, material=tm.material, poltype=tm.poltype,
        )  # fmt: skip
        if cyl:
            res = res.permute()
        return res

    # ------------------------------------------------------------ operations

    def add(self, sm) -> SMatrices:
        """Redheffer star product with ``sm`` placed above (_smatrix.py:343)."""
        a = [[self[i, j].data for j in range(2)] for i in range(2)]
        b = [[_data(sm[i][j]) for j in range(2)] for i in range(2)]
        eye = _eye_like(a[0][0])
        tmp = jnp.linalg.solve(eye - a[0][1] @ b[1][0], a[0][0])
        s00 = b[0][0] @ tmp
        s10 = a[1][0] + a[1][1] @ b[1][0] @ tmp
        tmp = jnp.linalg.solve(eye - b[1][0] @ a[0][1], b[1][1])
        s11 = a[1][1] @ tmp
        s01 = b[0][1] + b[0][0] @ a[0][1] @ tmp
        mat = (_above(sm), self.material[-1] if isinstance(self.material, tuple)
               else self.material)  # fmt: skip
        return SMatrices(
            [[s00, s01], [s10, s11]], k0=self.k0, basis=self.basis, material=mat,
            poltype=self.poltype,
        )  # fmt: skip

    def double(self, n=1) -> SMatrices:
        """Combine the S-matrix with itself ``n`` times (``2^n`` copies)."""
        res = self
        for _ in range(n):
            res = res.add(res)
        return res

    def illuminate(self, illu, illu2=None, /, *, smat=None):
        """Fields above and below for the illumination ``illu`` (_smatrix.py:382).

        Args:
            illu: Illumination ``(K, N)`` (:class:`PhysicsArray` with ``modetype`` up
                from below, or down from above).
            illu2: Illumination from the other side.
            smat: Optional S-matrix above, for the fields in between.

        Returns:
            ``(up, down)`` coefficients ``(K, N)``, or with ``smat`` also the fields in
            between.
        """
        modetype = getattr(illu, "modetype", "up")
        if isinstance(modetype, tuple):
            modetype = modetype[-1]
        a = jnp.atleast_2d(_data(illu))
        a2 = jnp.zeros_like(a) if illu2 is None else jnp.atleast_2d(_data(illu2))
        if modetype == "down":
            a, a2 = a2, a

        def mv(m, v):
            return (m @ v[..., None])[..., 0]

        s = [[self[i, j].data for j in range(2)] for i in range(2)]
        if smat is None:
            up = mv(s[0][0], a) + mv(s[0][1], a2)
            down = mv(s[1][0], a) + mv(s[1][1], a2)
            return up, down
        t = [[_data(smat[i][j]) for j in range(2)] for i in range(2)]
        stmp = _eye_like(s[0][0]) - s[0][1] @ t[1][0]
        rhs = mv(s[0][0], a) + mv(s[0][1] @ t[1][1], a2)
        in_up = jnp.linalg.solve(stmp, rhs[..., None])[..., 0]
        in_down = mv(t[1][0], in_up) + mv(t[1][1], a2)
        up = mv(t[0][1], a2) + mv(t[0][0], in_up)
        down = mv(s[1][0], a) + mv(s[1][1], in_down)
        return up, down, in_up, in_down

    def tr(self, illu):
        """Transmittance and reflectance ``(K,)`` (_smatrix.py:421)."""
        modetype = getattr(illu, "modetype", "up")
        if isinstance(modetype, tuple):
            modetype = modetype[-1]
        trans, refl = self.illuminate(illu)
        material = self.material
        if not isinstance(material, tuple):
            material = material, material
        paz = [poynting_avg_z(self.basis, self.k0, m, self.poltype) for m in material]
        if modetype == "down":
            trans, refl = refl, trans
            paz.reverse()
        a = jnp.atleast_2d(_data(illu))

        def form(x, m, y):
            return jnp.sum(jnp.conj(x) * (m @ y[..., None])[..., 0], -1)

        s_t = jnp.real(form(trans, paz[0][0], trans))
        s_r = jnp.real(form(refl, paz[1][0], refl))
        s_i = jnp.real(form(a, paz[1][0], a))
        s_ir = jnp.real(form(refl, paz[1][1], a) - form(a, paz[1][1], refl))
        return s_t / (s_i + s_ir), s_r / (s_i + s_ir)

    def cd(self, illu):
        """Circular dichroism in transmission and absorption (_smatrix.py:454)."""
        minus, plus = self.basis.pol == 0, self.basis.pol == 1
        a = jnp.atleast_2d(_data(illu))
        if self.poltype == "helicity":
            opp = jnp.zeros_like(a).at[..., minus].set(a[..., plus])
            opp = opp.at[..., plus].set(a[..., minus])
        else:
            opp = a.at[..., minus].multiply(-1)
        if isinstance(illu, PhysicsArray):
            opp = illu._with(opp, [illu._axes(0)])
        tm, rm = self.tr(illu)
        tp, rp = self.tr(opp)
        return (tp - tm) / (tp + tm), (tp + rp - tm - rm) / (tp + rp + tm + rm)

    def periodic(self) -> jnp.ndarray:
        r"""Transfer matrix ``(K, 2N, 2N)`` of the periodically repeated structure."""
        s = [[self[i, j].data for j in range(2)] for i in range(2)]
        eye = _eye_like(s[0][0])
        top = jnp.concatenate([s[0][0], s[0][1]], -1)
        bottom = jnp.concatenate(
            [-jnp.linalg.solve(s[1][1], s[1][0] @ s[0][0]),
             jnp.linalg.solve(s[1][1], eye - s[1][0] @ s[0][1])], -1,
        )  # fmt: skip
        return jnp.concatenate([top, bottom], -2)

    def bands_kz(self, az):
        """Bloch wave numbers ``kz`` and modes for the period ``az``."""
        w, v = jnp.linalg.eig(self.periodic())
        return -1j * jnp.log(w) / az, v


def _data(x):
    return x.data if isinstance(x, PhysicsArray) else jnp.asarray(x)


def _above(sm):
    """Material above an S-matrix (or plain blocks)."""
    try:
        mat = sm.material
    except AttributeError:
        mat = getattr(sm[0][0], "materials", (None,))[0]
    return mat[0] if isinstance(mat, tuple) else mat


def chirality_density(basis, k0, material=None, poltype=None, z=(0, 0)):
    """Matrices of the averaged chirality density between ``z[0]`` and ``z[1]``.

    Port of ``treams._smatrix.chirality_density`` (_smatrix.py:548): the up-up,
    down-down and down-up contributions, each ``(K, N, N)``.
    """
    poltype = _config.POLTYPE if poltype is None else poltype
    material = Material() if material is None else Material(material)
    kx, ky, kz = (jnp.atleast_2d(k) for k in basis.kvecs(k0, material))
    k = jnp.atleast_2d(material.ks(k0))[:, basis.pol]
    re, im = jnp.real(kz), jnp.imag(kz)
    prefuu = 1 + jnp.real((k * k - kz * 2j * im) / (k * jnp.conj(k)))
    prefdu = 1 + jnp.real((k * k - kz * 2 * re) / (k * jnp.conj(k)))
    dz, sz = z[1] - z[0], z[1] + z[0]
    if abs(dz) > 1e-16:
        prefuu = prefuu * jnp.sinh(re * dz) / (re * dz)
        prefdd = jnp.exp(im * sz) * prefuu
        prefuu = prefuu * jnp.exp(-im * sz)
        prefdu = prefdu * jnp.sin(re * dz) * jnp.cos(re * sz) / (re * dz)
    else:
        prefdd = prefuu
    s = 2 * basis.pol - 1
    if poltype == "helicity":

        def diag(x):
            return x[..., :, None] * jnp.eye(len(basis))

        return diag(prefuu * s), diag(prefdd * s), diag(2 * prefdu * s)
    if poltype == "parity":
        where = (
            (kx[..., :, None] == kx[..., None, :])
            & (ky[..., :, None] == ky[..., None, :])
            & (basis.pol[:, None] != basis.pol[None, :])
        )
        return (where * prefuu[..., None, :], where * prefdd[..., None, :],
                where * 2 * prefdu[..., None, :])  # fmt: skip
    raise ValueError(f"invalid poltype: '{poltype}'")


def poynting_avg_z(basis, k0, material=None, poltype=None):
    """Matrices of the z-component of the averaged Poynting vector (_smatrix.py:583).

    Returns:
        ``(a, b)``, each ``(K, N, N)``: the up-up (and down-down) and the mixed parts.
    """
    poltype = _config.POLTYPE if poltype is None else poltype
    material = Material() if material is None else Material(material)
    kx, ky, kzs = (jnp.atleast_2d(k) for k in basis.kvecs(k0, material))
    ks = jnp.atleast_2d(material.ks(k0))[:, basis.pol]
    gamma = kzs / (ks * jnp.atleast_1d(material.impedance)[:, None])
    sel = (kx[..., :, None] == kx[..., None, :]) & (
        ky[..., :, None] == ky[..., None, :]
    )
    if poltype == "parity":
        pol = basis.pol
        sel = sel & (pol[:, None] == pol[None, :])
        g = gamma[..., None, :]
        a = sel * ((1 - pol) * jnp.conj(g) + pol * g) * 0.25
        b = sel * ((1 - pol) * jnp.conj(g) - pol * g) * 0.25
        return a, b
    if poltype == "helicity":
        pol = 2 * basis.pol - 1
        pp = pol[:, None] * pol[None, :]
        a = sel * (pp * jnp.conj(gamma[..., :, None]) + gamma[..., None, :]) * 0.25
        b = sel * (pp * jnp.conj(gamma[..., :, None]) - gamma[..., None, :]) * 0.25
        return a, b
    raise ValueError(f"invalid poltype: '{poltype}'")
