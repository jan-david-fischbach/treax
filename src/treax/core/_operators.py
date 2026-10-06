"""Operators on annotated arrays (port of ``treams._operators``, #55).

Each operator is a function that returns a K-batched :class:`PhysicsArray`
``(K, N_out, N_in)`` (``K = 1`` when no argument carries a wave number axis) and an
:class:`Operator` class that takes the missing keyword arguments (basis, ``k0``,
material, ...) from the object it is applied to (_operators.py:72). Attached to
:class:`PhysicsArray` as attributes, ``arr.rotate(phi)`` computes
``R @ arr @ R.inv`` for matrices and ``R @ arr`` for vectors (_operators.py:137).

Static index structures (``pidx`` blocks, ``l, m, pol`` selections) are computed on the
host from the bases; continuous labels (``kz``, plane wave components, positions) and
``k0``, materials and angles are dynamic, so the operators work under ``jit`` and
``grad``.
"""

from __future__ import annotations

import inspect

import jax
import jax.numpy as jnp
import numpy as np

from treax import _config, cw, pw, sw
from treax import special as sp
from treax.core._bases import (
    BasisSet,
    CylindricalWaveBasis,
    PlaneWaveBasis,
    PlaneWaveBasisByComp,
    PlaneWaveBasisByUnitVector,
    SphericalWaveBasis,
    _replace,
)
from treax.core._lattice import Lattice, WaveVector
from treax.core._material import Material
from treax.core._physicsarray import PhysicsArray
from treax.core._util import is_concrete

__all__ = [
    "ChangePoltype",
    "Expand",
    "ExpandLattice",
    "Operator",
    "OperatorAttribute",
    "Permute",
    "Rotate",
    "Translate",
    "changepoltype",
    "expand",
    "expandlattice",
    "permute",
    "rotate",
    "translate",
]


# ----------------------------------------------------------------------- helpers


def _pair(basis):
    """``(to_basis, basis)`` from a basis or a pair of bases."""
    if isinstance(basis, tuple | list):
        to_basis, basis = basis
    else:
        to_basis = basis
    if not isinstance(basis, BasisSet) or not isinstance(to_basis, BasisSet):
        raise TypeError("invalid basis")
    return to_basis, basis


def _same_kind(to_basis, basis, kind):
    if not (isinstance(basis, kind) and isinstance(to_basis, kind)):
        raise TypeError(
            f"incompatible bases {type(to_basis).__name__}, {type(basis).__name__}"
        )


def _poltype(poltype):
    poltype = _config.POLTYPE if poltype is None else poltype
    if poltype not in ("helicity", "parity"):
        raise ValueError(f"invalid poltype '{poltype}'")
    return poltype


def _lead(x):
    """Give a matrix ``(N, M)`` a leading K axis; keep ``(K, N, M)``."""
    x = jnp.asarray(x)
    return x[None] if x.ndim == 2 else x


def _masked(res, where, mask=True):
    """Zero all entries outside ``where & mask`` (treams' ``res[~where] = 0``)."""
    keep = jnp.logical_and(jnp.asarray(where, bool), mask)
    return _lead(jnp.where(keep, res, jnp.zeros((), jnp.asarray(res).dtype)))


def _pidx_mask(to_basis, basis):
    return to_basis.pidx[:, None] == basis.pidx[None, :]


def _col(x):
    """Label ``(..., N)`` as a column ``(..., N, 1)`` (destination modes)."""
    return jnp.asarray(x)[..., :, None]


def _row(x):
    """Label ``(..., N)`` as a row ``(..., 1, N)`` (source modes)."""
    return jnp.asarray(x)[..., None, :]


def _angle(x):
    """Scalar or ``(K,)`` argument broadcasting against ``(K, N, M)``."""
    return jnp.asarray(x)[..., None, None]


def _vec(r):
    r = jnp.asarray(r)
    if r.ndim == 0 or r.shape[-1] != 3:
        raise ValueError("invalid 'r'")
    if r.ndim > 2:
        raise ValueError("'r' must have shape (3,) or (K, 3)")
    return r


def _check_chiral(poltype, material):
    if poltype == "parity" and is_concrete(material.kappa) and material.ischiral:
        raise ValueError("poltype 'parity' with chiral material")


# ------------------------------------------------------------------------ rotate


def _sw_rotate(phi, theta, psi, basis, to_basis, where):
    res = sw.rotate_matrix(
        (to_basis.l, to_basis.m, to_basis.pol), (basis.l, basis.m, basis.pol),
        phi, theta, psi,
    )  # fmt: skip
    data = _masked(res, where, _pidx_mask(to_basis, basis))
    return PhysicsArray(data, basis=(to_basis, basis))


def _cw_rotate(phi, basis, to_basis, where):
    res = cw.rotate(
        _col(to_basis.kz), to_basis.m[:, None], to_basis.pol[:, None],
        _row(basis.kz), basis.m[None, :], basis.pol[None, :], _angle(phi),
    )  # fmt: skip
    data = _masked(res, where, _pidx_mask(to_basis, basis))
    return PhysicsArray(data, basis=(to_basis, basis))


def _rotated_fields(basis, phi):
    if basis.lattice is not None or basis.kpar is not None:
        # treams calls Lattice.rotate/WaveVector.rotate, which do not exist (D34)
        raise NotImplementedError("rotation of a basis with lattice or kpar")
    return jnp.cos(phi), jnp.sin(phi)


def _pwa_rotate(phi, basis, where):
    c, s = _rotated_fields(basis, jnp.asarray(phi)[..., None])
    new = _replace(
        basis, qx=c * basis.qx - s * basis.qy, qy=s * basis.qx + c * basis.qy,
        qz=jnp.broadcast_to(basis.qz, jnp.broadcast_shapes(c.shape, basis.qz.shape)),
    )  # fmt: skip
    return PhysicsArray(_masked(jnp.eye(len(basis)), where), basis=(new, basis))


def _pwp_rotate(phi, basis, where):
    if basis.alignment != "xy":
        raise ValueError(f"rotation on alignment: '{basis.alignment}'")
    c, s = _rotated_fields(basis, jnp.asarray(phi)[..., None])
    new = _replace(
        basis, k1=c * basis.k1 - s * basis.k2, k2=s * basis.k1 + c * basis.k2
    )
    return PhysicsArray(_masked(jnp.eye(len(basis)), where), basis=(new, basis))


def rotate(phi, theta=0, psi=0, *, basis, where=True) -> PhysicsArray:
    """Rotation matrix for z-y-z Euler angles (_operators.py:248).

    Spherical waves allow any rotation; the others only rotations about z (``theta``
    must vanish, ``phi + psi`` is used). For plane waves the basis itself is rotated
    (the result maps the input basis to the rotated one).

    Args:
        phi: First Euler angle, scalar or ``(K,)``.
        theta: Second Euler angle.
        psi: Third Euler angle.
        basis: Basis or ``(to_basis, basis)``.
        where: Mask of the entries to evaluate (broadcasts to ``(N_out, N_in)``).

    Returns:
        :class:`PhysicsArray` ``(K, N_out, N_in)`` annotated with the bases.
    """
    to_basis, basis = _pair(basis)
    if isinstance(basis, SphericalWaveBasis):
        _same_kind(to_basis, basis, SphericalWaveBasis)
        return _sw_rotate(phi, theta, psi, basis, to_basis, where)
    if is_concrete(theta) and np.any(np.asarray(theta) != 0):
        raise ValueError("non-zero theta for rotation")
    phi = jnp.asarray(phi) + jnp.asarray(psi)
    if isinstance(basis, CylindricalWaveBasis):
        _same_kind(to_basis, basis, CylindricalWaveBasis)
        return _cw_rotate(phi, basis, to_basis, where)
    if to_basis is not basis and not to_basis.compatible(basis):
        raise ValueError("invalid basis")
    if isinstance(basis, PlaneWaveBasisByComp):
        return _pwp_rotate(phi, basis, where)
    if isinstance(basis, PlaneWaveBasisByUnitVector):
        return _pwa_rotate(phi, basis, where)
    raise TypeError("invalid basis")


# --------------------------------------------------------------------- translate


def _sw_translate(r, basis, to_basis, k0, material, poltype, where):
    ks = material.ks(k0)
    if poltype == "parity":
        ks = ks[..., 0]  # achiral: both entries agree
    res = sw.translate_matrix(
        (to_basis.l, to_basis.m, to_basis.pol), (basis.l, basis.m, basis.pol),
        ks, r, poltype=poltype, singular=False,
    )  # fmt: skip
    data = _masked(res, where, _pidx_mask(to_basis, basis))
    return PhysicsArray(data, k0, (to_basis, basis), poltype, material=material)


def _cw_translate(r, basis, k0, to_basis, material, where):
    krhos = material.krhos(k0, basis.kz, basis.pol)
    rcyl = sp.car2cyl(r)
    res = cw.translate(
        _col(to_basis.kz), to_basis.m[:, None], to_basis.pol[:, None],
        _row(basis.kz), basis.m[None, :], basis.pol[None, :],
        _row(krhos) * _angle(rcyl[..., 0]), _angle(rcyl[..., 1]), _angle(rcyl[..., 2]),
        singular=False,
    )  # fmt: skip
    data = _masked(res, where, _pidx_mask(to_basis, basis))
    return PhysicsArray(data, k0, (to_basis, basis), material=material)


def _pw_translate(r, basis, k0, to_basis, material, modetype, where):
    kvecs = basis.kvecs(k0, material, modetype)
    to_kvecs = to_basis.kvecs(k0, material, modetype)
    mask = to_basis.pol[:, None] == basis.pol[None, :]
    for a, b in zip(to_kvecs, kvecs, strict=True):
        mask = mask & (jnp.abs(_col(a) - _row(b)) < 1e-14)
    res = pw.translate(
        *(_row(k) for k in kvecs), *(_angle(r[..., i]) for i in range(3))
    )
    data = _masked(res, where, mask)
    return PhysicsArray(
        data, k0, (to_basis, basis), modetype=modetype, material=material
    )


def translate(
    r, *, basis, k0=None, material=None, modetype=None, poltype=None, where=True
) -> PhysicsArray:
    """Translation matrix along ``r`` (_operators.py:378).

    Args:
        r: Translation vector ``(3,)`` or ``(K, 3)``.
        basis: Basis or ``(to_basis, basis)``.
        k0: Vacuum wave number, scalar or ``(K,)``.
        material: :class:`Material` or tuple. Defaults to vacuum.
        modetype: For :class:`PlaneWaveBasisByComp` (default ``"up"``).
        poltype: ``"helicity"`` or ``"parity"`` (spherical waves).
        where: Mask of the entries to evaluate.

    Returns:
        :class:`PhysicsArray` ``(K, N_out, N_in)``.
    """
    to_basis, basis = _pair(basis)
    poltype = _poltype(poltype)
    material = Material() if material is None else Material(material)
    _check_chiral(poltype, material)
    r = _vec(r)
    if k0 is None:
        raise TypeError("translate needs 'k0'")
    if isinstance(basis, PlaneWaveBasis):
        _same_kind(to_basis, basis, PlaneWaveBasis)
        if isinstance(basis, PlaneWaveBasisByComp):
            modetype = "up" if modetype is None else modetype
        return _pw_translate(r, basis, k0, to_basis, material, modetype, where)
    if isinstance(basis, SphericalWaveBasis):
        _same_kind(to_basis, basis, SphericalWaveBasis)
        return _sw_translate(r, basis, to_basis, k0, material, poltype, where)
    if isinstance(basis, CylindricalWaveBasis):
        _same_kind(to_basis, basis, CylindricalWaveBasis)
        return _cw_translate(r, basis, k0, to_basis, material, where)
    raise TypeError("invalid basis")


# ----------------------------------------------------------------- changepoltype


def _changepoltype_data(mask, to_basis, basis, where):
    keep = jnp.logical_and(jnp.asarray(where, bool), mask)
    neg = (to_basis.pol[:, None] == basis.pol[None, :]) & (basis.pol[None, :] == 0)
    val = jnp.where(neg, -np.sqrt(0.5), np.sqrt(0.5))
    return _lead(jnp.where(keep, val, 0.0))


def changepoltype(poltype=None, *, basis, where=True) -> PhysicsArray:
    """Matrix between helicity and parity polarizations (_operators.py:496).

    Args:
        poltype: Target polarization type (``"helicity"`` means parity -> helicity)
            or the pair ``(out, in)``. Defaults to ``treax._config.POLTYPE``.
        basis: Basis or ``(to_basis, basis)``.
        where: Mask of the entries to evaluate.
    """
    to_basis, basis = _pair(basis)
    poltype = _config.POLTYPE if poltype is None else poltype
    if poltype == "helicity":
        poltype = ("helicity", "parity")
    elif poltype == "parity":
        poltype = ("parity", "helicity")
    if poltype not in (("helicity", "parity"), ("parity", "helicity")):
        raise ValueError(f"invalid poltype '{poltype}'")
    if isinstance(basis, SphericalWaveBasis):
        _same_kind(to_basis, basis, SphericalWaveBasis)
        mask = (
            (to_basis.l[:, None] == basis.l[None, :])
            & (to_basis.m[:, None] == basis.m[None, :])
            & _pidx_mask(to_basis, basis)
        )
    elif isinstance(basis, CylindricalWaveBasis):
        _same_kind(to_basis, basis, CylindricalWaveBasis)
        mask = (
            (_col(to_basis.kz) == _row(basis.kz))
            & (to_basis.m[:, None] == basis.m[None, :])
            & _pidx_mask(to_basis, basis)
        )
    elif isinstance(basis, PlaneWaveBasisByComp):
        _same_kind(to_basis, basis, PlaneWaveBasisByComp)
        if to_basis.alignment != basis.alignment:
            raise ValueError("incompatible basis alignments")
        mask = (_col(to_basis.k1) == _row(basis.k1)) & (
            _col(to_basis.k2) == _row(basis.k2)
        )
    elif isinstance(basis, PlaneWaveBasisByUnitVector):
        _same_kind(to_basis, basis, PlaneWaveBasisByUnitVector)
        mask = True
        for n in ("qx", "qy", "qz"):
            mask = mask & (_col(getattr(to_basis, n)) == _row(getattr(basis, n)))
    else:
        raise TypeError("invalid basis")
    data = _changepoltype_data(mask, to_basis, basis, where)
    return PhysicsArray(data, basis=(to_basis, basis), poltype=poltype)


# ----------------------------------------------------------------------- permute


def _permute_data(kx, ky, kz, basis, n, poltype):
    mask = True
    for k in (kx, ky, kz):
        mask = mask & (_col(k) == _row(k))
    if n == 0:
        return _masked(jnp.eye(len(basis)), True, mask)
    res = pw.permute_xyz(
        _row(kx), _row(ky), _row(kz), basis.pol[:, None], basis.pol[None, :],
        poltype=poltype, inverse=n == 2,
    )  # fmt: skip
    return _masked(res, True, mask)


def permute(n=1, *, basis, k0=None, material=None, modetype=None, poltype=None):
    """Matrix of a cyclic permutation of the axes of plane waves (_operators.py:1252).

    Args:
        n: Number of permutations ``x -> y -> z -> x``.
        basis: Plane wave basis.
        k0: Vacuum wave number (needed for :class:`PlaneWaveBasisByComp`).
        material: Material (needed for :class:`PlaneWaveBasisByComp`).
        modetype: ``"up"`` (default) or ``"down"`` for :class:`PlaneWaveBasisByComp`.
        poltype: ``"helicity"`` or ``"parity"``.
    """
    poltype = _poltype(poltype)
    if n != int(n):
        raise ValueError("'n' must be integer")
    n = int(n) % 3
    if isinstance(basis, PlaneWaveBasisByComp):
        if material is None:
            raise TypeError("missing definition of 'material'")
        modetype = "up" if modetype is None else modetype
        kvecs = basis.kvecs(k0, Material(material), modetype)
        data = _permute_data(*kvecs, basis, n, poltype)
    elif isinstance(basis, PlaneWaveBasisByUnitVector):
        data = _permute_data(basis.qx, basis.qy, basis.qz, basis, n, poltype)
    else:
        raise TypeError("invalid basis")
    return PhysicsArray(data, basis=(basis.permute(n), basis), poltype=poltype)


# ------------------------------------------------------------------------ expand


def _pair_coords(to_basis, basis, convert):
    """Separations between all origins of two bases in coordinates ``(P_out, P_in, 3)``.

    Coincident origins get the radius 0 with the angles of the z axis, so the
    gradients stay finite (double where).
    """
    vec = to_basis.positions[:, None, :] - basis.positions[None, :, :]
    zero = jnp.all(vec == 0, axis=-1)
    coords = convert(jnp.where(zero[..., None], jnp.array([0.0, 0.0, 1.0]), vec))
    return coords.at[..., 0].set(jnp.where(zero, 0.0, coords[..., 0])), zero


def _sw_coupling(to_basis, basis, ks, poltype, singular):
    """Spherical wave translation between all origins of two bases ``(K, N, M)``.

    The order tables are evaluated once per pair of origins and gathered with the
    static indices of the modes (like ``sw.translate_matrix``, #119).
    """
    helicity = poltype == "helicity"
    lo, mo, po, qo = to_basis.l, to_basis.m, to_basis.pol, to_basis.pidx
    li, mi, pi, qi = basis.l, basis.m, basis.pol, basis.pidx
    lmax = int(max(lo.max(initial=1), li.max(initial=1)))
    rs, _ = _pair_coords(to_basis, basis, sp.car2sph)
    dist, theta, phi = rs[..., 0], rs[..., 1], rs[..., 2]
    ta, tb = (
        (sp.tl_vsw_A_table, sp.tl_vsw_B_table)
        if singular
        else (sp.tl_vsw_rA_table, sp.tl_vsw_rB_table)
    )
    idx = (
        qo[:, None], qi[None, :],
        (lo * lo - 1 + lo + mo)[:, None], (li * li - 1 + li + mi)[None, :],
    )  # fmt: skip

    def block(k):
        kr = jnp.asarray(k)[..., None, None] * dist
        small = jnp.abs(kr) < 1e-16 if singular else jnp.zeros(kr.shape, bool)
        krs = jnp.where(small, 1.0, kr)
        a = ta(lmax, krs, theta, phi)[(..., *idx)]
        b = tb(lmax, krs, theta, phi)[(..., *idx)]
        out = sw._combine(a, b, po[:, None], pi[None, :], helicity)
        return jnp.where(small[(..., qo[:, None], qi[None, :])], 0j, out)

    if helicity:
        return jnp.where(pi[None, :] == 0, block(ks[..., 0]), block(ks[..., 1]))
    return block(ks[..., 0])


def _sw_sw_expand(basis, to_basis, to_modetype, k0, material, modetype, poltype, where):
    if not (
        modetype == "regular" == to_modetype
        or modetype == "singular" == to_modetype
        or (modetype == "singular" and to_modetype == "regular")
    ):
        raise ValueError(f"invalid expansion from {modetype} to {to_modetype}")
    res = _sw_coupling(
        to_basis, basis, material.ks(k0), poltype, modetype != to_modetype
    )
    mt = (to_modetype, modetype) if modetype != to_modetype else None
    return PhysicsArray(
        _masked(res, where), k0, (to_basis, basis), poltype, mt, material=material
    )


def _sw_cw_expand(basis, to_basis, k0, material, poltype, where):
    ks = material.ks(k0)[..., basis.pol]
    res = cw.to_sw(
        to_basis.l[:, None], to_basis.m[:, None], to_basis.pol[:, None],
        _row(basis.kz), basis.m[None, :], basis.pol[None, :], _row(ks),
        poltype=poltype,
    )  # fmt: skip
    return PhysicsArray(
        _masked(res, where, _pidx_mask(to_basis, basis)), k0, (to_basis, basis),
        poltype, ("regular", "regular"), material=material,
    )  # fmt: skip


def _origins(to_basis):
    """Origins of the destination modes as three columns ``(N, 1)``."""
    pos = to_basis.positions[to_basis.pidx]
    return tuple(pos[:, i, None] for i in range(3))


def _sw_pw_expand(basis, to_basis, k0, material, modetype, poltype, where):
    if isinstance(basis, PlaneWaveBasisByComp):
        modetype = "up" if modetype is None else modetype
    kvecs = basis.kvecs(k0, material, modetype)
    rows = tuple(_row(k) for k in kvecs)
    res = pw.to_sw(
        to_basis.l[:, None], to_basis.m[:, None], to_basis.pol[:, None], *rows,
        basis.pol[None, :], poltype=poltype,
    ) * pw.translate(*rows, *_origins(to_basis))  # fmt: skip
    return PhysicsArray(
        _masked(res, where), k0, (to_basis, basis), poltype, ("regular", modetype),
        material=material,
    )  # fmt: skip


def _cw_cw_expand(basis, to_basis, to_modetype, k0, material, modetype, where):
    if modetype == "regular" == to_modetype or modetype == "singular" == to_modetype:
        singular, mt = False, None
    elif modetype == "singular" and to_modetype == "regular":
        singular, mt = True, (to_modetype, modetype)
    else:
        raise ValueError(f"invalid expansion from {modetype} to {to_modetype}")
    rs, zero = _pair_coords(to_basis, basis, sp.car2cyl)
    # the z axis is (rho, phi, z) = (0, 0, 1): set z back to 0 for coincident origins
    rs = rs.at[..., 2].set(jnp.where(zero, 0.0, rs[..., 2]))
    rs = rs[to_basis.pidx[:, None], basis.pidx[None, :]]  # (N, M, 3)
    krhos = material.krhos(k0, basis.kz, basis.pol)
    res = cw.translate(
        _col(to_basis.kz), to_basis.m[:, None], to_basis.pol[:, None],
        _row(basis.kz), basis.m[None, :], basis.pol[None, :],
        _row(krhos) * rs[..., 0], rs[..., 1], rs[..., 2], singular=singular,
    )  # fmt: skip
    return PhysicsArray(
        _masked(res, where), k0, (to_basis, basis), modetype=mt, material=material
    )


def _cw_pw_expand(basis, to_basis, k0, material, modetype, where):
    if isinstance(basis, PlaneWaveBasisByComp):
        modetype = "up" if modetype is None else modetype
    kvecs = basis.kvecs(k0, material, modetype)
    rows = tuple(_row(k) for k in kvecs)
    res = pw.to_cw(
        _col(to_basis.kz), to_basis.m[:, None], to_basis.pol[:, None], *rows,
        basis.pol[None, :],
    ) * pw.translate(*rows, *_origins(to_basis))  # fmt: skip
    return PhysicsArray(
        _masked(res, where), k0, (to_basis, basis), modetype=("regular", modetype),
        material=material,
    )  # fmt: skip


def _pw_pw_expand(basis, to_basis, k0, material, modetype, where):
    if isinstance(basis, PlaneWaveBasisByComp):
        modetype = "up" if modetype is None else modetype
    kvecs = basis.kvecs(k0, material, modetype)
    if isinstance(to_basis, PlaneWaveBasisByComp):
        modetype = "up" if modetype is None else modetype
    to_kvecs = to_basis.kvecs(k0, material, modetype)
    mask = True
    for a, b in zip(to_kvecs, kvecs, strict=True):
        mask = mask & (_col(a) == _row(b))
    data = _masked(jnp.ones(()), where, mask).astype(int)
    return PhysicsArray(
        data, k0, (to_basis, basis), modetype=modetype, material=material
    )


def expand(
    basis, modetype=None, *, k0=None, material=None, poltype=None, where=True
) -> PhysicsArray:
    """Expansion matrix from one basis (and mode type) into another (_operators.py:715).

    Available: spherical/cylindrical waves into the same kind (``regular`` to
    ``regular``, ``singular`` to ``singular`` or ``singular`` to ``regular`` between
    different origins), cylindrical into spherical waves, plane waves into plane,
    cylindrical or spherical waves.

    Args:
        basis: Basis or ``(to_basis, basis)``.
        modetype: Mode type of the input or ``(to_modetype, modetype)``.
        k0: Vacuum wave number, scalar or ``(K,)``.
        material: :class:`Material` or tuple. Defaults to vacuum.
        poltype: ``"helicity"`` or ``"parity"``.
        where: Mask of the entries to evaluate.

    Returns:
        :class:`PhysicsArray` ``(K, N_out, N_in)``.
    """
    to_basis, basis = _pair(basis)
    if isinstance(modetype, tuple | list):
        to_modetype, modetype = modetype
    else:
        to_modetype = None
    poltype = _poltype(poltype)
    material = Material() if material is None else Material(material)
    if isinstance(basis, SphericalWaveBasis) and isinstance(
        to_basis, SphericalWaveBasis
    ):
        modetype = "regular" if modetype is None else modetype
        to_modetype = modetype if to_modetype is None else to_modetype
        return _sw_sw_expand(
            basis, to_basis, to_modetype, k0, material, modetype, poltype, where
        )
    if isinstance(basis, CylindricalWaveBasis):
        if isinstance(to_basis, CylindricalWaveBasis):
            modetype = "regular" if modetype is None else modetype
            to_modetype = modetype if to_modetype is None else to_modetype
            return _cw_cw_expand(
                basis, to_basis, to_modetype, k0, material, modetype, where
            )
        if isinstance(to_basis, SphericalWaveBasis):
            if modetype != "regular" and to_modetype not in (None, "regular"):
                raise ValueError("invalid modetype")
            return _sw_cw_expand(basis, to_basis, k0, material, poltype, where)
    if isinstance(basis, PlaneWaveBasis):
        if isinstance(to_basis, PlaneWaveBasis):
            return _pw_pw_expand(basis, to_basis, k0, material, modetype, where)
        if isinstance(to_basis, CylindricalWaveBasis):
            if to_modetype not in (None, "regular"):
                raise ValueError("invalid modetype")
            return _cw_pw_expand(basis, to_basis, k0, material, modetype, where)
        if isinstance(to_basis, SphericalWaveBasis):
            if to_modetype not in (None, "regular"):
                raise ValueError("invalid modetype")
            return _sw_pw_expand(
                basis, to_basis, k0, material, modetype, poltype, where
            )
    raise TypeError("invalid basis")


# ----------------------------------------------------------------- expandlattice


def _ks_rows(material, k0):
    """Wave numbers ``(K, 2)``, reduced to ``(K, 1)`` for concrete achiral media."""
    ks = jnp.atleast_2d(material.ks(k0))
    if is_concrete(material.kappa) and not material.ischiral:
        ks = ks[:, :1]
    return ks


def _kpar_list(kpar):
    """Components of ``kpar`` (tuple, list, WaveVector or array; may be ``(K,)``)."""
    if kpar is None:
        return [np.nan] * 3
    if isinstance(kpar, tuple | list | WaveVector):
        return list(kpar)
    arr = kpar if isinstance(kpar, jax.Array) else np.asarray(kpar)  # may be traced
    if arr.ndim == 0:
        return [kpar]
    if arr.ndim == 1:
        return [arr[i] for i in range(arr.shape[0])]
    return [arr[..., i] for i in range(arr.shape[-1])]  # (K, d): components per K


def _isnan(x) -> bool:
    """Whether a ``kpar`` component is undefined (NaN); traced components are not."""
    return is_concrete(x) and bool(np.all(np.isnan(np.asarray(x))))


def _modes_with_kz(basis):
    """``(pidx, kz, m, pol)`` of a cylindrical basis; ``kz`` on the host if concrete.

    Traced or K-dependent ``kz`` take the masked path of ``cw.translate_periodic``.
    """
    kz = np.asarray(basis.kz) if is_concrete(basis.kz) else basis.kz
    return basis.pidx, kz, basis.m, basis.pol


def _swl_expand(
    basis, to_basis, eta, k0, kpar, lattice, material, poltype, where, nshells
):
    if lattice.dim == 3:
        length = len(kpar)
        if length == 1:
            lattice = Lattice(lattice, "z")
        elif length == 2:
            lattice = Lattice(lattice, "xy")
        elif _isnan(kpar[2]):
            lattice = Lattice(lattice, "xy")
        elif _isnan(kpar[0]) and _isnan(kpar[1]):
            lattice = Lattice(lattice, "z")
    kpar = WaveVector(tuple(kpar))
    x = kpar[2] if lattice.dim == 1 else kpar[:2] if lattice.dim == 2 else kpar[:]
    x = jnp.asarray(x, float)  # may be traced

    def one(ks):
        return sw.translate_periodic(
            ks, x, lattice[...], to_basis.positions, to_basis[()], basis[()],
            basis.positions, poltype=poltype, eta=eta, nshells=nshells,
        )  # fmt: skip

    res = one(_ks_rows(material, k0))  # all wave numbers in one lattice sum call
    return PhysicsArray(
        _masked(res, where), k0, (to_basis, basis), poltype, ("regular", "singular"),
        material=material, lattice=lattice, kpar=kpar,
    )  # fmt: skip


def _cw_sw_expand(basis, to_basis, k0, kpar, lattice, material, poltype, where):
    ks = material.ks(k0)[..., basis.pol]
    res = sw.periodic_to_cw(
        _col(to_basis.kz), to_basis.m[:, None], to_basis.pol[:, None],
        basis.l[None, :], basis.m[None, :], basis.pol[None, :], _row(ks),
        Lattice(lattice, "z").volume, poltype=poltype,
    )  # fmt: skip
    return PhysicsArray(
        _masked(res, where, _pidx_mask(to_basis, basis)), k0, (to_basis, basis),
        poltype, "singular", material=material, lattice=lattice,
        kpar=WaveVector(tuple(kpar)),
    )  # fmt: skip


def _source_shift(kvecs, basis):
    """``exp(-i k r_source)`` for destination plane waves and source origins."""
    pos = -basis.positions[basis.pidx]
    return pw.translate(*(_col(k) for k in kvecs), *(pos[:, i] for i in range(3)))


def _pw_sw_expand(
    basis, to_basis, k0, kpar, lattice, material, modetype, poltype, where
):
    if modetype is None and isinstance(to_basis, PlaneWaveBasisByComp):
        modetype = "up"
    kvecs = to_basis.kvecs(k0, material, modetype)
    # treaaams 040-sw-to-pw-dir; unit vector bases (modetype None) carry the sign (D45)
    direction = {"up": 1, "down": -1}.get(modetype)
    res = _source_shift(kvecs, basis) * sw.periodic_to_pw(
        *(_col(k) for k in kvecs), to_basis.pol[:, None],
        basis.l[None, :], basis.m[None, :], basis.pol[None, :],
        Lattice(lattice, "xy").volume, poltype=poltype, direction=direction,
    )  # fmt: skip
    return PhysicsArray(
        _masked(res, where), k0, (to_basis, basis), poltype, (modetype, "singular"),
        material=material, lattice=lattice, kpar=WaveVector(tuple(kpar)),
    )  # fmt: skip


def _cwl_expand(basis, to_basis, eta, k0, kpar, lattice, material, where, nshells):
    if lattice.dim == 3:
        length = len(kpar)
        if length == 1:
            lattice = Lattice(lattice, "x")
        elif length == 2:
            lattice = Lattice(lattice, "xy")
        elif _isnan(kpar[1]):
            lattice = Lattice(lattice, "x")
            kpar = [kpar[0]]
        else:
            lattice = Lattice(lattice, "xy")
    if lattice.dim == 1:
        kpar = (
            WaveVector(tuple(kpar)[:1], "x")
            if len(kpar) < 3
            else WaveVector(tuple(kpar))
        )
        x = kpar[0]
    else:
        kpar = WaveVector(tuple(kpar))
        x = kpar[:2]
    x = jnp.asarray(x, float)  # may be traced
    out, in_ = _modes_with_kz(to_basis), _modes_with_kz(basis)

    def one(ks):
        return cw.translate_periodic(
            ks, x, lattice[...], to_basis.positions, out, in_, basis.positions,
            eta=eta, nshells=nshells,
        )  # fmt: skip

    res = one(_ks_rows(material, k0))  # all wave numbers in one lattice sum call
    for b in (to_basis, basis):
        if b.kpar is not None:
            kpar = kpar & b.kpar
    return PhysicsArray(
        _masked(res, where), k0, (to_basis, basis), modetype=("regular", "singular"),
        material=material, lattice=lattice, kpar=kpar,
    )  # fmt: skip


def _pw_cw_expand(basis, to_basis, k0, lattice, kpar, material, modetype, where):
    if modetype is None and isinstance(to_basis, PlaneWaveBasisByComp):
        modetype = "up"
    kpar = WaveVector(tuple(kpar), "x") if len(kpar) == 1 else WaveVector(tuple(kpar))
    kvecs = to_basis.kvecs(k0, material, modetype)
    direction = {"up": 1, "down": -1}.get(modetype)  # as for spherical waves (D45)
    res = _source_shift(kvecs, basis) * cw.periodic_to_pw(
        *(_col(k) for k in kvecs), to_basis.pol[:, None],
        _row(basis.kz), basis.m[None, :], basis.pol[None, :], lattice.volume,
        direction=direction,
    )  # fmt: skip
    return PhysicsArray(
        _masked(res, where), k0, (to_basis, basis), modetype=(modetype, "singular"),
        material=material, lattice=lattice, kpar=kpar,
    )  # fmt: skip


def expandlattice(
    lattice=None,
    kpar=None,
    basis=None,
    modetype=None,
    *,
    eta=0,
    k0=None,
    material=None,
    poltype=None,
    where=True,
    nshells=None,
) -> PhysicsArray:
    """Expansion of modes repeated on a lattice into another basis (_operators.py:1041).

    Spherical waves on a 1d, 2d or 3d lattice into spherical waves (lattice sums),
    on a 1d lattice into cylindrical waves and on a 2d lattice into plane waves;
    cylindrical waves on a 1d or 2d lattice into cylindrical waves and on a 1d lattice
    into plane waves.

    The lattice sums pick their truncation on the host from concrete inputs
    (ADR-005). ``k0``, the material, ``kpar``, the lattice vectors, the positions and
    cylindrical ``kz`` may also be traced (``jit``, ``grad``, ``vmap``); then treams'
    fixed, larger truncation is used unless ``nshells`` is given (see
    :func:`treax.lattice.estimate_nshells`).

    Args:
        lattice: :class:`Lattice` or its definition; defaults to ``basis.lattice``.
        kpar: Tangential wave vector; defaults to the bases' ``kpar``.
        basis: Basis or ``(to_basis, basis)``.
        modetype: Mode type of the destination plane waves.
        eta: Ewald split parameter (0: automatic).
        k0: Vacuum wave number, scalar or ``(K,)``.
        material: :class:`Material` or tuple. Defaults to vacuum.
        poltype: ``"helicity"`` or ``"parity"``.
        where: Mask of the entries to evaluate.
        nshells: Static shell counts ``(n_real, n_rec)`` (or one for both) of the
            lattice sums; None: host pre-pass (concrete inputs) or treams' cap.

    Returns:
        :class:`PhysicsArray` ``(K, N_out, N_in)``.
    """
    to_basis, basis = _pair(basis)
    if lattice is None and to_basis.lattice is not None:
        lattice = to_basis.lattice
    if not isinstance(lattice, Lattice) and np.size(lattice) == 1:
        alignment = "x" if isinstance(basis, CylindricalWaveBasis) else "z"
    elif isinstance(to_basis, PlaneWaveBasis) and isinstance(
        basis, CylindricalWaveBasis
    ):
        alignment = "x"
    else:
        alignment = None
    lattice = Lattice(lattice, alignment)
    if kpar is None:
        kpar = to_basis.kpar if basis.kpar is None else basis.kpar
    kpar = _kpar_list(kpar)
    poltype = _poltype(poltype)
    material = Material() if material is None else Material(material)
    if isinstance(modetype, tuple):
        modetype = modetype[0]
    if isinstance(basis, SphericalWaveBasis):
        if isinstance(to_basis, SphericalWaveBasis):
            return _swl_expand(
                basis, to_basis, eta, k0, kpar, lattice, material, poltype, where,
                nshells,
            )  # fmt: skip
        if isinstance(to_basis, CylindricalWaveBasis):
            return _cw_sw_expand(
                basis, to_basis, k0, kpar, lattice, material, poltype, where
            )
        if isinstance(to_basis, PlaneWaveBasis):
            return _pw_sw_expand(
                basis, to_basis, k0, kpar, lattice, material, modetype, poltype, where
            )
    if isinstance(basis, CylindricalWaveBasis):
        if isinstance(to_basis, CylindricalWaveBasis):
            return _cwl_expand(
                basis, to_basis, eta, k0, kpar, lattice, material, where, nshells
            )
        if isinstance(to_basis, PlaneWaveBasis):
            return _pw_cw_expand(
                basis, to_basis, k0, lattice, kpar, material, modetype, where
            )
    raise TypeError("invalid basis")


# ---------------------------------------------------------------------- framework


class Operator:
    """Operator base class (_operators.py:72).

    Holds the positional arguments of its function (``_FUNC``); the keyword-only
    arguments are taken from the object it is applied to. ``op @ arr`` evaluates the
    matrix for ``arr``'s annotations and multiplies.
    """

    _FUNC = None
    _is_operator = True

    def __init__(self, *args, isinv=False):
        self._args = args
        self._isinv = bool(isinv)

    @property
    def isinv(self) -> bool:
        """Whether this is the inverse operator."""
        return self._isinv

    @property
    def inv(self):
        """The inverse operator."""
        return type(self)(*self._args, isinv=not self.isinv)

    @property
    def FUNC(self):  # noqa: N802
        """The function that evaluates the operator."""
        return self._FUNC

    def __call__(self, **kwargs):
        """Evaluate the matrix for the given keyword arguments."""
        if self.isinv:
            return self._call_inv(**kwargs)
        return self.FUNC(*self._args, **kwargs)

    def _call_inv(self, **kwargs):
        return self.FUNC(*self._args, **kwargs)

    def __matmul__(self, other):
        if isinstance(other, Operator):
            raise NotImplementedError
        kwargs = self.get_kwargs(other, max(-2, -_ndim(other)))
        if _fusable(self, other, kwargs):
            return self._apply_vector(other, **kwargs)
        return self(**kwargs) @ other

    def __rmatmul__(self, other):
        return other @ self(**self.get_kwargs(other))

    def get_kwargs(self, obj, dim=-1) -> dict:
        """Keyword arguments of ``_FUNC`` found as annotations of ``obj`` at ``dim``."""
        kwargs = {}
        for name, param in inspect.signature(self.FUNC).parameters.items():
            if param.kind == param.KEYWORD_ONLY:
                val = getattr(obj, name, None)
                if isinstance(val, tuple):
                    val = val[dim]
                if val is not None:
                    kwargs[name] = val
        return kwargs

    def __repr__(self):
        args = f"({self._args[0]!r})" if len(self._args) == 1 else repr(self._args)
        if self.isinv:
            args = args[:-1] + ", isinv=True)"
        return type(self).__name__ + args


def _ndim(obj):
    return obj.ndim if isinstance(obj, PhysicsArray) else np.ndim(obj)


def _fusable(op, obj, kwargs):
    """Whether ``op @ obj`` can skip the matrix (``op._apply_vector``, field maps)."""
    return (
        hasattr(op, "_apply_vector")
        and not op.isinv
        and isinstance(obj, PhysicsArray)
        and obj.ndim == 1  # data (K, N): one coefficient vector per wave number
        and not isinstance(kwargs.get("basis"), tuple)
    )


class _Bound:
    """An operator class bound to an object (returned by :class:`OperatorAttribute`)."""

    def __init__(self, op, obj):
        self.OP, self._obj = op, obj

    def eval(self, *args, **kwargs):
        """The operator's matrix for the object's annotations."""
        op = self.OP(*args)
        dim = max(-2, -_ndim(self._obj))
        return op(**_merge_kwargs(kwargs, op.get_kwargs(self._obj, dim)))

    def eval_inv(self, *args, **kwargs):
        """The inverse operator's matrix for the object's annotations."""
        op = self.OP(*args).inv
        return op(**_merge_kwargs(kwargs, op.get_kwargs(self._obj)))

    def __call__(self, *args, **kwargs):
        """``op @ obj @ op.inv`` (matrices) or ``op @ obj`` (vectors)."""
        if _ndim(self._obj) == 1:
            return self.apply_left(*args, **kwargs)
        try:
            inv = self.eval_inv(*args, **kwargs)
        except NotImplementedError:
            return self.apply_left(*args, **kwargs)
        return self.eval(*args, **kwargs) @ self._obj @ inv

    def apply_left(self, *args, **kwargs):
        """``op @ obj``."""
        op = self.OP(*args)
        dim = max(-2, -_ndim(self._obj))
        kw = _merge_kwargs(dict(kwargs), op.get_kwargs(self._obj, dim))
        if _fusable(op, self._obj, kw):
            return op._apply_vector(self._obj, **kw)
        return op(**kw) @ self._obj

    def apply_right(self, *args, **kwargs):
        """``obj @ op.inv``."""
        return self._obj @ self.eval_inv(*args, **kwargs)

    def __repr__(self):
        return f"OperatorAttribute({self.OP.__name__})"


def _merge_kwargs(kwargsa, kwargsb):
    for key, val in kwargsb.items():
        if key == "basis" and key in kwargsa:
            kwargsa[key] = kwargsa["basis"], val
        elif key in kwargsa:
            raise TypeError(f"got multiple values for keyword argument '{key}'")
        else:
            kwargsa[key] = val
    return kwargsa


class OperatorAttribute:
    """Attach an operator to a class as attribute (_operators.py:137)."""

    def __init__(self, op):
        self._op = op

    @property
    def OP(self):  # noqa: N802
        """The operator class."""
        return self._op

    def __get__(self, obj, objtype=None):
        if obj is None:
            return self
        return _Bound(self._op, obj)

    def __repr__(self):
        return f"{type(self).__name__}({self.OP.__name__})"


def _reverse_basis(kwargs):
    if "basis" in kwargs and isinstance(kwargs["basis"], tuple):
        kwargs["basis"] = kwargs["basis"][::-1]
    return kwargs


class Rotate(Operator):
    """Rotation operator, see :func:`rotate`."""

    _FUNC = staticmethod(rotate)

    def __init__(self, phi, theta=0, psi=0, *, isinv=False):
        super().__init__(phi, theta, psi, isinv=isinv)

    def _call_inv(self, **kwargs):
        args = (-jnp.asarray(a) for a in self._args[::-1])
        return self.FUNC(*args, **_reverse_basis(kwargs))


class Translate(Operator):
    """Translation operator, see :func:`translate`."""

    _FUNC = staticmethod(translate)

    def __init__(self, r, *, isinv=False):
        super().__init__(r, isinv=isinv)

    def _call_inv(self, **kwargs):
        return self.FUNC(-jnp.asarray(self._args[0]), **_reverse_basis(kwargs))


_OPP = {"parity": "helicity", "helicity": "parity"}


class ChangePoltype(Operator):
    """Change of the polarization type, see :func:`changepoltype`."""

    _FUNC = staticmethod(changepoltype)

    def __init__(self, poltype=None, *, isinv=False):
        args = () if poltype is None else (poltype,)
        super().__init__(*args, isinv=isinv)

    def get_kwargs(self, obj, dim=-1):
        kwargs = super().get_kwargs(obj, dim)
        if self._args:
            return kwargs
        val = getattr(obj, "poltype", None)
        if isinstance(val, tuple):
            val = val[dim]
        if val is not None:
            kwargs["poltype"] = _OPP[val]
        return kwargs

    def _call_inv(self, **kwargs):
        kwargs = _reverse_basis(kwargs)
        poltype = self._args[0] if self._args else kwargs.pop("poltype")
        poltype = poltype[::-1] if isinstance(poltype, tuple) else _OPP[poltype]
        return self.FUNC(poltype, **kwargs)


class Permute(Operator):
    """Axis permutation of plane waves, see :func:`permute`."""

    _FUNC = staticmethod(permute)

    def __init__(self, n=1, *, isinv=False):
        super().__init__(n, isinv=isinv)

    def _call_inv(self, **kwargs):
        if "basis" in kwargs:
            kwargs["basis"] = kwargs["basis"].permute(self._args[0])
        return self.FUNC(-self._args[0], **kwargs)


class Expand(Operator):
    """Expansion into another basis (and mode type), see :func:`expand`."""

    _FUNC = staticmethod(expand)

    def __init__(self, basis, modetype=None, *, isinv=False):
        args = (basis,) if modetype is None else (basis, modetype)
        super().__init__(*args, isinv=isinv)

    def __call__(self, **kwargs):
        if self.isinv:
            return self._call_inv(**kwargs)
        args = list(self._args)
        if "basis" in kwargs and not isinstance(args[0], tuple):
            args[0] = (args[0], kwargs.pop("basis"))
        if "modetype" in kwargs and len(args) > 1 and not isinstance(args[1], tuple):
            args[1] = (args[1], kwargs.pop("modetype"))
        return self.FUNC(*args, **kwargs)

    def _call_inv(self, **kwargs):
        args = list(self._args)
        if "basis" in kwargs and not isinstance(args[0], tuple):
            args[0] = (kwargs.pop("basis"), args[0])
        if "modetype" in kwargs and len(args) > 1 and not isinstance(args[1], tuple):
            args[1] = (kwargs.pop("modetype"), args[1])
        return self.FUNC(*args, **kwargs)

    def get_kwargs(self, obj, dim=-1):
        kwargs = super().get_kwargs(obj, dim)
        for name in ("basis", "modetype"):
            val = getattr(obj, name, None)
            if isinstance(val, tuple):
                val = val[dim]
            if val is not None:
                kwargs[name] = val
        return kwargs

    @property
    def inv(self):
        """Inverse expansion (not available for all expansions)."""
        basis, modetype = (*self._args, None)[:2]
        if isinstance(basis, tuple):
            basis = tuple(basis[::-1])
        if isinstance(modetype, tuple):
            modetype = tuple(modetype[::-1])
        return type(self)(basis, modetype, isinv=not self.isinv)


class ExpandLattice(Operator):
    """Expansion of a periodic arrangement, see :func:`expandlattice`."""

    _FUNC = staticmethod(expandlattice)

    def __init__(
        self, lattice=None, kpar=None, basis=None, modetype=None, eta=0, nshells=None
    ):
        super().__init__(lattice, kpar, basis, modetype, eta, nshells)

    def __call__(self, **kwargs):
        args = list(self._args)
        if "basis" in kwargs:
            val = kwargs.pop("basis")
            args[2] = val if args[2] is None else (args[2], val)
        if "modetype" in kwargs and args[3] is None:
            args[3] = kwargs.pop("modetype")
        for i, name in enumerate(("lattice", "kpar")):
            if name in kwargs and args[i] is None:
                args[i] = kwargs.pop(name)
            kwargs.pop(name, None)
        if args[4] != 0:
            kwargs["eta"] = args[4]
        if args[5] is not None:
            kwargs["nshells"] = args[5]
        return self.FUNC(*args[:4], **kwargs)

    def get_kwargs(self, obj, dim=-1):
        kwargs = super().get_kwargs(obj, dim)
        kwargs.pop("modetype", None)
        for name in ("basis", "lattice", "kpar"):
            val = getattr(obj, name, None)
            if isinstance(val, tuple):
                val = val[dim]
            if val is not None:
                kwargs[name] = val
        return kwargs

    @property
    def inv(self):
        """Not available for periodic arrangements."""
        raise NotImplementedError


PhysicsArray.changepoltype = OperatorAttribute(ChangePoltype)
PhysicsArray.expand = OperatorAttribute(Expand)
PhysicsArray.expandlattice = OperatorAttribute(ExpandLattice)
PhysicsArray.permute = OperatorAttribute(Permute)
PhysicsArray.rotate = OperatorAttribute(Rotate)
PhysicsArray.translate = OperatorAttribute(Translate)
