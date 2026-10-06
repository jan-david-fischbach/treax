"""Field evaluation operators (port of ``treams._operators``, _operators.py:1301-2159).

``efield(r, basis=..., k0=...)`` returns a :class:`PhysicsArray`
``(K, *r.shape[:-1], 3, N)`` that maps the coefficients of the basis modes to the
Cartesian field components at the points ``r``; the basis annotates the last axis, so
``efield(r, ...) @ coeffs`` gives ``(K, *r.shape[:-1], 3)``. The other fields follow
treams: ``hfield`` (in units of ``[E] / Z_0``), ``dfield`` (``eps_0 [E]``), ``bfield``
(``[E] / c``) and the Riemann-Silberstein fields ``gfield``, ``ffield``.

Spherical waves are evaluated from the vector wave order tables once per point,
origin and wave number (ADR-002) and gathered for the modes; cylindrical and plane
waves use the elementwise functions.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from treax import special as sp
from treax.core._bases import (
    CylindricalWaveBasis,
    PlaneWaveBasis,
    PlaneWaveBasisByComp,
    SphericalWaveBasis,
)
from treax.core._material import Material
from treax.core._operators import Operator, OperatorAttribute, _poltype
from treax.core._physicsarray import PhysicsArray
from treax.core._util import is_concrete

__all__ = [
    "BField",
    "DField",
    "EField",
    "FField",
    "FieldOperator",
    "GField",
    "HField",
    "bfield",
    "dfield",
    "efield",
    "ffield",
    "gfield",
    "hfield",
]

_SQ = np.sqrt(0.5)


def _coefficients(kind, poltype, pol, gpol):
    """Per-mode weights ``(c_M, c_N)`` of ``M`` and ``N`` (_operators.py:1301-2150)."""
    s = 2 * pol - 1
    if poltype == "helicity":
        if kind in ("e", "d"):
            return s * _SQ, np.full(pol.shape, _SQ)
        if kind in ("h", "b"):
            return np.full(pol.shape, _SQ), s * _SQ
        mask = pol == gpol
        return mask * s * _SQ, mask * _SQ
    if kind in ("e", "d"):
        return 1.0 - pol, pol * 1.0
    if kind in ("h", "b"):
        return pol * 1.0, 1.0 - pol
    return 1 + 2 * (gpol - 1) * pol, 2 * gpol - 1 - 2 * (gpol - 1) * pol


def _scale(kind, poltype, material, k0, pol):
    """Per-mode prefactor ``(K, N)`` (impedances, refractive indices, eps, mu)."""
    nmp = jnp.atleast_2d(material.nmp)[..., pol]
    z = jnp.atleast_1d(material.impedance)[..., None]
    one = jnp.ones((1, pol.shape[0]))
    if kind == "e" or (kind == "g"):
        return one
    if kind == "h":
        return -1j / z * one
    if kind == "d":
        return (
            nmp / z
            if poltype == "helicity"
            else jnp.atleast_1d(material.epsilon)[..., None] * one
        )
    if kind == "b":
        h = -1j / z * one
        if poltype == "helicity":
            return h * nmp * z
        return h * jnp.atleast_1d(material.mu)[..., None]
    # "f"
    if poltype == "helicity":
        return nmp / jnp.atleast_1d(material.n)[..., None]
    return one


def _sw_waves(r, basis, ks, regular):
    """``M``, ``N`` in Cartesian components ``(K, P, N, 3)`` at the points ``r``."""
    lmax = int(max(basis.l.max(initial=1), 1))
    rsph = sp.car2sph(r[:, None, :] - basis.positions[None, :, :])  # (P, Npos, 3)
    pidx, l, m, pol = basis.pidx, basis.l, basis.m, basis.pol  # noqa: E741
    mt, nt = (sp.vsw_rM_table, sp.vsw_rN_table) if regular else (
        sp.vsw_M_table, sp.vsw_N_table
    )  # fmt: skip
    ks = jnp.atleast_2d(ks)  # (K, 2)
    same = is_concrete(ks) and bool(
        np.all(np.asarray(ks[:, 0]) == np.asarray(ks[:, 1]))
    )
    outs = []
    for kidx in (0,) if same else (0, 1):
        kr = ks[:, kidx, None, None] * rsph[None, ..., 0]  # (K, P, Npos)
        args = (lmax, kr, rsph[None, ..., 1], rsph[None, ..., 2])
        outs.append(
            tuple(t(*args)[:, :, pidx, l, m + lmax, :] for t in (mt, nt))
        )  # (K, P, N, 3)
    if same:
        mm, nn = outs[0]
    else:
        sel = (pol == 1)[None, None, :, None]
        mm = jnp.where(sel, outs[1][0], outs[0][0])
        nn = jnp.where(sel, outs[1][1], outs[0][1])
    rmode = rsph[:, pidx, :]  # (P, N, 3)
    return sp.vsph2car(mm, rmode), sp.vsph2car(nn, rmode)


def _sw_field_coef(r, basis, ks, regular, am, an):
    """``sum_n am_n M_n + an_n N_n`` at the points ``r`` (Cartesian ``(K, P, 3)``).

    Same result as contracting the ``(K, P, N, 3)`` tables of :func:`_sw_waves` with
    the coefficients, but the coefficients are contracted with the angular tables of
    each origin first (``m``), then with the radial tables (``l``), so neither the
    per-mode tables nor the field matrix are formed (treams-rs evaluates prepared
    fields the same way, ``fields.rs``).
    """
    lmax = int(max(basis.l.max(initial=1), 1))
    npos = basis.positions.shape[0]
    rsph = sp.car2sph(r[:, None, :] - basis.positions[None, :, :])  # (P, Npos, 3)
    pidx, l, m, pol = basis.pidx, basis.l, basis.m, basis.pol  # noqa: E741
    ks = jnp.atleast_2d(ks)  # (K, 2)
    same = is_concrete(ks) and bool(
        np.all(np.asarray(ks[:, 0]) == np.asarray(ks[:, 1]))
    )
    ll = np.arange(lmax + 1)
    root = jnp.asarray(np.sqrt(ll * (ll + 1.0)))
    total = 0
    for kidx in (0,) if same else (0, 1):
        sel = 1.0 if same else jnp.asarray(pol == kidx)
        dense = jnp.zeros((am.shape[0], npos, lmax + 1, 2 * lmax + 1), am.dtype)
        dm = dense.at[:, pidx, l, m + lmax].add(am * sel)  # (K, Npos, L, M)
        dn = dense.at[:, pidx, l, m + lmax].add(an * sel)
        kr = ks[:, kidx, None, None] * rsph[None, ..., 0]  # (K, P, Npos)
        z, zx, zn, cpi, ctau, iy = sp._waves._wave_parts(
            lmax, kr, rsph[..., 1], rsph[..., 2], regular
        )

        def ang(a, t):
            return jnp.einsum("knlm,pnlm->kpnl", a, t)

        e_r = jnp.sum(zx * ang(dn * root[:, None], iy), -1)
        e_t = jnp.sum(z * ang(dm, 1j * cpi) + zn * ang(dn, ctau), -1)
        e_p = jnp.sum(zn * ang(dn, 1j * cpi) - z * ang(dm, ctau), -1)
        total = total + jnp.stack([e_r, e_t, e_p], -1)  # (K, P, Npos, 3)
    return jnp.sum(sp.vsph2car(total, rsph), -2)


def _cw_waves(r, basis, k0, material, regular):
    ks = jnp.atleast_2d(material.ks(k0))[..., basis.pol]  # (K, N)
    krhos = jnp.atleast_2d(material.krhos(k0, basis.kz, basis.pol))
    rcyl = sp.car2cyl(r[:, None, :] - basis.positions[None, :, :])[:, basis.pidx, :]
    kz = jnp.asarray(basis.kz)[..., None, :]
    args = (kz, basis.m, krhos[:, None, :] * rcyl[..., 0], rcyl[..., 1], rcyl[..., 2])
    if regular:
        mm, nn = sp.vcw_rM(*args), sp.vcw_rN(*args, ks[:, None, :])
    else:
        mm, nn = sp.vcw_M(*args), sp.vcw_N(*args, ks[:, None, :])
    return sp.vcyl2car(mm, rcyl), sp.vcyl2car(nn, rcyl)


def _pw_waves(r, basis, k0, material, modetype):
    kvecs = basis.kvecs(k0, material, modetype)
    kx, ky, kz = (jnp.atleast_2d(k)[:, None, :] for k in kvecs)  # (K, 1, N)
    x, y, z = (r[:, i, None] for i in range(3))
    return sp.vpw_M(kx, ky, kz, x, y, z), sp.vpw_N(kx, ky, kz, x, y, z)


def _field(kind, r, basis, k0, material, modetype, poltype, gpol=None):
    material = Material() if material is None else Material(material)
    poltype = _poltype(poltype)
    r = jnp.asarray(r)
    if r.shape[-1] != 3:
        raise ValueError("invalid 'r'")
    shape = r.shape[:-1]
    pts = r.reshape((-1, 3))
    modetype = _default_modetype(basis, modetype)
    mm, nn = _modes(pts, basis, k0, material, modetype)
    pol = np.asarray(basis.pol)
    cm, cn = _coefficients(kind, poltype, pol, gpol)
    res = jnp.asarray(cm)[:, None] * mm + jnp.asarray(cn)[:, None] * nn
    if kind in ("g", "f") and isinstance(basis, SphericalWaveBasis):
        res = res * np.sqrt(2)  # only treams' spherical G and F carry sqrt(2) (D38)
    res = res * _scale(kind, poltype, material, k0, pol)[:, None, :, None]
    data = jnp.swapaxes(res, -1, -2).reshape((res.shape[0], *shape, 3, len(basis)))
    return _wrap(data, shape, basis, k0, material, modetype, poltype)


def _wrap(data, shape, basis, k0, material, modetype, poltype):
    """The field matrix ``(K, *shape, 3, N)`` as an annotated :class:`PhysicsArray`."""
    ndim = len(shape) + 2
    pad = (None,) * (ndim - 1)
    mt = None if isinstance(basis, PlaneWaveBasis) else modetype  # as treams
    return PhysicsArray(
        data, k0, (*pad, basis), (*pad, poltype), (*pad, mt),
        material=(*pad, material),
    )  # fmt: skip


def _field_apply(
    kind, coef, r, *, basis, k0, material=None, modetype=None, poltype=None, gpol=None
):
    """``_field(...) @ coef`` for a coefficient vector ``coef`` (``(K, N)``).

    Spherical waves take the fused path (:func:`_sw_field_coef`); the annotations of
    the result are those of the matrix product, obtained on a ``(K, 1.., 1, N)``
    stand-in of the field matrix.
    """
    material = Material() if material is None else Material(material)
    poltype = _poltype(poltype)
    r = jnp.asarray(r)
    if r.shape[-1] != 3:
        raise ValueError("invalid 'r'")
    if not isinstance(basis, SphericalWaveBasis):
        return _field(kind, r, basis, k0, material, modetype, poltype, gpol) @ coef
    modetype = _default_modetype(basis, modetype)
    shape = r.shape[:-1]
    pol = np.asarray(basis.pol)
    cm, cn = _coefficients(kind, poltype, pol, gpol)
    scale = _scale(kind, poltype, material, k0, pol)  # (K, N)
    if kind in ("g", "f"):
        scale = scale * np.sqrt(2)  # (D38)
    c = coef.data * scale
    e = _sw_field_coef(
        r.reshape((-1, 3)), basis, material.ks(k0), _regular(modetype),
        c * jnp.asarray(cm), c * jnp.asarray(cn),
    )  # fmt: skip
    k = max(c.shape[0], 1)
    stub = jnp.zeros((k, *(1,) * len(shape), 1, len(basis)), c.dtype)
    out = _wrap(stub, shape, basis, k0, material, modetype, poltype) @ coef
    data = e.reshape((e.shape[0], *shape, 3))
    return out._with(data, [out._axes(i) for i in range(out.ndim)])


def _modes(pts, basis, k0, material, modetype):
    """Cartesian ``M``, ``N`` of the basis modes at ``pts``: ``(K, P, N, 3)`` each."""
    if isinstance(basis, SphericalWaveBasis):
        return _sw_waves(pts, basis, material.ks(k0), _regular(modetype))
    if isinstance(basis, CylindricalWaveBasis):
        return _cw_waves(pts, basis, k0, material, _regular(modetype))
    if isinstance(basis, PlaneWaveBasis):
        return _pw_waves(pts, basis, k0, material, modetype)
    raise TypeError("invalid basis")


def _default_modetype(basis, modetype):
    if modetype is not None:
        return modetype
    if isinstance(basis, (SphericalWaveBasis, CylindricalWaveBasis)):
        return "regular"
    if isinstance(basis, PlaneWaveBasisByComp):
        return "up"
    return None


def _regular(modetype):
    if modetype not in ("regular", "singular"):
        raise ValueError(f"invalid modetype '{modetype}'")
    return modetype == "regular"


def _gpol(pol):
    if pol == -1:
        return 0
    if pol not in (0, 1):
        raise ValueError(f"invalid argument pol: '{pol}'")
    return int(pol)


def efield(r, *, basis, k0, material=None, modetype=None, poltype=None):
    """Electric field of the basis modes at the points ``r`` (_operators.py:1457).

    Args:
        r: Evaluation points ``(..., 3)``.
        basis: Basis.
        k0: Vacuum wave number, scalar or ``(K,)``.
        material: :class:`Material` or tuple. Defaults to vacuum.
        modetype: ``regular`` (default) or ``singular``; ``up``/``down`` for
            :class:`PlaneWaveBasisByComp`.
        poltype: ``helicity`` or ``parity``.

    Returns:
        :class:`PhysicsArray` ``(K, *r.shape[:-1], 3, N)``.
    """
    return _field("e", r, basis, k0, material, modetype, poltype)


def hfield(r, *, basis, k0, material=None, modetype=None, poltype=None):
    """Magnetic field in units of ``[E] / Z_0`` (_operators.py:1678)."""
    return _field("h", r, basis, k0, material, modetype, poltype)


def dfield(r, *, basis, k0, material=None, modetype=None, poltype=None):
    """Displacement field in units of ``eps_0 [E]`` (_operators.py:1752)."""
    return _field("d", r, basis, k0, material, modetype, poltype)


def bfield(r, *, basis, k0, material=None, modetype=None, poltype=None):
    """Magnetic flux density in units of ``[E] / c`` (_operators.py:1826)."""
    return _field("b", r, basis, k0, material, modetype, poltype)


def gfield(pol, r, *, basis, k0, material=None, modetype=None, poltype=None):
    """Riemann-Silberstein field G of helicity ``pol`` (_operators.py:2030)."""
    return _field("g", r, basis, k0, material, modetype, poltype, _gpol(pol))


def ffield(pol, r, *, basis, k0, material=None, modetype=None, poltype=None):
    """Riemann-Silberstein field F of helicity ``pol`` (_operators.py:2108)."""
    return _field("f", r, basis, k0, material, modetype, poltype, _gpol(pol))


class FieldOperator(Operator):
    """Field evaluation operator; not invertible (_operators.py:1489)."""

    _KIND = "e"

    def __init__(self, r):
        super().__init__(r)

    @property
    def inv(self):
        """Not available."""
        raise NotImplementedError

    def _apply_vector(self, coef, **kwargs):
        """``self(**kwargs) @ coef`` for coefficients ``coef`` without the matrix."""
        gpol = _gpol(self._args[0]) if len(self._args) == 2 else None
        return _field_apply(self._KIND, coef, self._args[-1], gpol=gpol, **kwargs)


class EField(FieldOperator):
    """Electric field evaluation, see :func:`efield`."""

    _KIND = "e"
    _FUNC = staticmethod(efield)


class HField(FieldOperator):
    """Magnetic field evaluation, see :func:`hfield`."""

    _KIND = "h"
    _FUNC = staticmethod(hfield)


class DField(FieldOperator):
    """Displacement field evaluation, see :func:`dfield`."""

    _KIND = "d"
    _FUNC = staticmethod(dfield)


class BField(FieldOperator):
    """Magnetic flux density evaluation, see :func:`bfield`."""

    _KIND = "b"
    _FUNC = staticmethod(bfield)


class _RSField(FieldOperator):
    def __init__(self, pol, r):
        Operator.__init__(self, pol, r)


class GField(_RSField):
    """Riemann-Silberstein field G evaluation, see :func:`gfield` (takes ``pol, r``)."""

    _KIND = "g"
    _FUNC = staticmethod(gfield)


class FField(_RSField):
    """Riemann-Silberstein field F evaluation, see :func:`ffield` (takes ``pol, r``)."""

    _KIND = "f"
    _FUNC = staticmethod(ffield)


PhysicsArray.efield = OperatorAttribute(EField)
PhysicsArray.hfield = OperatorAttribute(HField)
PhysicsArray.dfield = OperatorAttribute(DField)
PhysicsArray.bfield = OperatorAttribute(BField)
PhysicsArray.gfield = OperatorAttribute(GField)
PhysicsArray.ffield = OperatorAttribute(FField)
