"""Load and save T-matrices in the tmat.h5 format (port of ``treams.io``, #60).

treams stores and returns an object array of T-matrices, one per frequency (and per
any further parameter axis). treax uses one K-batched :class:`treax.TMatrix`:
``save_hdf5`` writes its ``K`` axis as the leading axis of ``/tmatrix`` and
``load_hdf5`` flattens all parameter axes of a file into ``K`` (C order). Needs the
``io`` extra (``h5py``). The gmsh based ``mesh_spheres`` is not ported.
"""

from __future__ import annotations

import sys
from importlib.metadata import PackageNotFoundError, version

import numpy as np

from treax.core import Material, SphericalWaveBasis, TMatrix
from treax.core._util import HashableArray

try:
    import h5py
except ImportError:  # pragma: no cover - optional dependency
    h5py = None

__all__ = ["load_hdf5", "save_hdf5"]

_PREFIXES = {
    "y": 1e-24, "z": 1e-21, "a": 1e-18, "f": 1e-15, "p": 1e-12, "n": 1e-9,
    "u": 1e-6, "µ": 1e-6, "m": 1e-3, "c": 1e-2, "d": 1e-1, "": 1, "da": 1e1,
    "h": 1e2, "k": 1e3, "M": 1e6, "G": 1e9, "T": 1e12, "P": 1e15, "E": 1e18,
    "Z": 1e21, "Y": 1e24,
}  # fmt: skip
#: Length units in metres (io.py:17).
LENGTHS = {p + "m": v for p, v in _PREFIXES.items()}
#: Inverse length units in 1/m.
INVLENGTHS = {p + "m^{-1}": 1 / v for p, v in _PREFIXES.items()}
#: Frequency units in Hz; treams' table has ``"s": 1`` in place of ``"Hz"`` (kept).
FREQUENCIES = (
    {p + "Hz": v for p, v in _PREFIXES.items()}
    | {"s": 1}
    | {p + "s^{-1}": 1 / v for p, v in _PREFIXES.items()}
)
_C = 299792458.0


def _require_h5py():
    if h5py is None:
        raise ImportError("treax.io needs h5py (install the 'io' extra)")


def _translate_polarizations(pols, poltype):
    """Polarization names of tmat.h5 (io.py:169)."""
    if poltype == "helicity":
        names = ["negative", "positive"]
    elif poltype == "parity":
        names = ["magnetic", "electric"]
    else:
        raise ValueError("unrecognized poltype")
    return [names[i] for i in pols]


def _translate_polarizations_inv(pols):
    """Polarization indices and poltype from tmat.h5 names (io.py:193)."""
    helicity = {"plus": 1, "positive": 1, "minus": 0, "negative": 0}
    parity = {"te": 0, "magnetic": 0, "tm": 1, "electric": 1, "M": 0, "N": 1}
    names = [p.decode() if isinstance(p, bytes) else str(p) for p in pols]
    if names[0] in helicity:
        dct, poltype = helicity, "helicity"
    elif names[0] in parity:
        dct, poltype = parity, "parity"
    else:
        raise ValueError(f"unrecognized polarization '{names[0]}'")
    return [dct[n] for n in names], poltype


def _collapse_dims(arr):
    """Drop constant axes (and leading length-1 axes), as treams (io.py:226)."""
    arr = np.asarray(arr)
    for i in range(arr.ndim):
        test = arr[(slice(None),) * i + (slice(1),)]
        if np.all(arr == test):
            arr = test
    shape = arr.shape
    while shape and shape[0] == 1:
        shape = shape[1:]
    return arr.reshape(shape)


def _name_descr_kw(fobj, name, description="", keywords=""):
    for key, val in (("name", name), ("description", description),
                     ("keywords", keywords)):  # fmt: skip
        if str(val) != "":
            fobj.attrs[key] = str(val)


def _save_scatterers(h5file, scatterers, lunit):
    """``/scatterer`` groups (io.py:274)."""
    if isinstance(scatterers, dict):
        scatterers = [scatterers]
    for i, sc in enumerate(scatterers):
        sg = h5file.require_group(
            "scatterer" if len(scatterers) == 1 else f"scatterer_{i}"
        )
        _name_descr_kw(sg, sc.get("name", ""), sc.get("description", ""),
                       sc.get("keywords", ""))  # fmt: skip
        mat, m = sg.require_group("material"), sc.get("material", {})
        _name_descr_kw(mat, m.get("name", ""), m.get("description", ""),
                       m.get("keywords", ""))  # fmt: skip
        for key in ("relative_permittivity", "relative_permeability", "chirality"):
            if key in m:
                mat[key] = m[key]
        geo, g = sg.require_group("geometry"), sc.get("geometry", {})
        _name_descr_kw(geo, g.get("name", ""), g.get("description", ""),
                       g.get("keywords", ""))  # fmt: skip
        if "shape" in g:
            geo.attrs["shape"] = g["shape"]
        geo.attrs["unit"] = g.get("unit", lunit)
        for k, v in g.items():
            if k in ("shape", "unit", "name", "description", "keywords"):
                continue
            geo[k] = v
            geo[k].attrs["unit"] = geo.attrs["unit"]
        if "position" in sc:
            geo["position"] = sc["position"]
            geo["position"].attrs["unit"] = geo.attrs["unit"]


def _software():
    parts = [f"python={sys.version.split()[0]}"]
    for pkg in ("h5py", "treax", "jax", "numpy"):
        try:
            parts.append(f"{pkg}={version(pkg)}")
        except PackageNotFoundError:
            pass
    return ", ".join(parts)


def _save_computation(h5file, computation, lunit, issues):
    """``/computation`` group (io.py:325); meshes are stored as given."""
    comp = h5file.require_group("computation")
    _name_descr_kw(comp, computation.get("name", ""),
                   computation.get("description", ""),
                   computation.get("keywords", ""))  # fmt: skip
    if "method" in computation:
        comp.attrs["method"] = computation["method"]
    comp.attrs["software"] = computation.get("software", "") or _software()
    mesh = computation.get("mesh")
    if isinstance(mesh, dict):
        mg = comp.require_group("mesh")
        mg.attrs["unit"] = lunit
        for name, text in mesh.items():
            mg[name] = text
        h5file["mesh"] = h5py.SoftLink(mg.name)
    elif isinstance(mesh, str):
        with open(mesh, encoding="utf-8") as f:
            text = f.read()
        name = "mesh" + (mesh[mesh.rfind(".") :] if "." in mesh else "")
        comp[name] = text
        comp[name].attrs["unit"] = lunit
        h5file["mesh"] = h5py.SoftLink(comp[name].name)
    elif mesh is None:
        if "semi-analytical" not in str(comp.attrs.get("keywords", "")):
            issues.append("computation without mesh is not 'semi-analytical'")
    else:
        raise ValueError(f"invalid mesh type: {type(mesh)}")
    for item in computation.get("files") or ():
        path = item if isinstance(item, str) else item["path"]
        name = (
            path.rsplit("/", 1)[-1]
            if isinstance(item, str)
            else item.get("name", path.rsplit("/", 1)[-1])
        )
        with open(path, encoding="utf-8") as f:
            comp.require_group("files")[name] = f.read()


def _as_tmatrix(tms):
    """One K-batched TMatrix from a TMatrix or a sequence of them."""
    if isinstance(tms, TMatrix):
        return tms
    tms = list(tms)
    first = tms[0]
    for tm in tms[1:]:
        if tm.poltype != first.poltype or not tm.basis.compatible(first.basis):
            raise ValueError(
                "incompatible T-matrices: mixed poltypes or different bases"
            )
    data = np.concatenate([np.asarray(tm.data) for tm in tms])
    k0 = np.concatenate(
        [np.broadcast_to(np.asarray(tm.k0), tm.data.shape[:1]) for tm in tms]
    )
    params = [
        np.concatenate([np.broadcast_to(np.asarray(getattr(tm.material, n)),
                                        tm.data.shape[:1]) for tm in tms])
        for n in ("epsilon", "mu", "kappa")
    ]  # fmt: skip
    return TMatrix(data, k0, first.basis, material=Material(*params),
                   poltype=first.poltype)  # fmt: skip


def save_hdf5(
    h5file,
    tms,
    name="",
    description="",
    keywords="",
    embedding_group=None,
    embedding_name="",
    embedding_description="",
    embedding_keywords="",
    uuid=None,
    uuid_version=4,
    scatterers=None,
    computation=None,
    lunit="nm",
):
    """Save T-matrices in the tmat.h5 format (io.py:371).

    Args:
        h5file: Open ``h5py.File`` or group.
        tms: A K-batched :class:`TMatrix`, or a sequence of T-matrices with the same
            basis and poltype (concatenated along K).
        name: Name attribute of the file.
        description: Description attribute of the file.
        keywords: Keywords attribute of the file.
        embedding_group: Path of the embedding group (default ``/embedding``).
        embedding_name: Name attribute of the embedding group.
        embedding_description: Description attribute of the embedding group.
        embedding_keywords: Keywords attribute of the embedding group.
        uuid: Optional UUID (bytes).
        uuid_version: Version attribute of the UUID.
        scatterers: Optional dict (or list of dicts) for ``/scatterer`` groups.
        computation: Optional dict for the ``/computation`` group.
        lunit: Length unit of ``k0`` and the positions.

    Returns:
        The list of issues that make the file non-compliant with tmat.h5 v1 (empty if
        compliant; then ``storage_format_version = "v1"`` is set).
    """
    _require_h5py()
    tm = _as_tmatrix(tms)
    basis, poltype = tm.basis, tm.poltype
    data = np.asarray(tm.data)
    kk = data.shape[0]
    issues = []
    h5file["tmatrix"] = data if kk > 1 else data[0]
    if uuid is not None:
        h5file["uuid"] = uuid
        h5file["uuid"].attrs["version"] = uuid_version
    _name_descr_kw(h5file, name, description, keywords)

    def per_k(x):
        return _collapse_dims(np.broadcast_to(np.asarray(x), (kk,)))

    h5file["angular_vacuum_wavenumber"] = per_k(tm.k0)
    h5file["angular_vacuum_wavenumber"].attrs["unit"] = lunit + r"^{-1}"
    h5file["modes/l"] = basis.l
    h5file["modes/m"] = basis.m
    h5file["modes/polarization"] = _translate_polarizations(basis.pol, poltype)
    if np.any(basis.pidx != 0):
        h5file["modes/index"] = basis.pidx
    positions = np.asarray(basis.positions)
    if not np.array_equiv(positions, [[0, 0, 0]]):
        h5file["modes/positions"] = positions
        h5file["modes/positions"].attrs["unit"] = lunit
    group = "embedding" if embedding_group is None else embedding_group.lstrip("/")
    emb = h5file.require_group(group)
    if emb.name != "/embedding":
        issues.append(f"embedding group is '{emb.name}', expected /embedding")
    emb["relative_permittivity"] = per_k(tm.material.epsilon)
    emb["relative_permeability"] = per_k(tm.material.mu)
    if poltype == "helicity":
        emb["chirality"] = per_k(tm.material.kappa)
    _name_descr_kw(emb, embedding_name, embedding_description, embedding_keywords)
    if computation is not None:
        _save_computation(h5file, computation, lunit, issues)
    else:
        issues.append("missing /computation group (method/software)")
    if scatterers is not None:
        _save_scatterers(h5file, scatterers, lunit)
    else:
        issues.append("missing /scatterer or /scatterer_* groups")
    if not issues:
        h5file.attrs["storage_format_version"] = "v1"
    return issues


def _convert_to_k0(x, xtype, xunit, k0unit=r"nm^{-1}"):
    """Angular vacuum wave number in ``k0unit`` from a frequency-like quantity."""
    k0unit = INVLENGTHS[k0unit]
    if xtype == "frequency":
        return 2 * np.pi * x / _C * (FREQUENCIES[xunit] / k0unit)
    if xtype == "angular_frequency":
        return x / _C * (FREQUENCIES[xunit] / k0unit)
    if xtype == "vacuum_wavelength":
        return 2 * np.pi / (x * LENGTHS[xunit] * k0unit)
    if xtype == "vacuum_wavenumber":
        return 2 * np.pi * x * (INVLENGTHS[xunit] / k0unit)
    if xtype == "angular_vacuum_wavenumber":
        return x * (INVLENGTHS[xunit] / k0unit)
    raise ValueError(f"unrecognized frequency/wavenumber/wavelength type: {xtype}")


def load_hdf5(filename, lunit="nm") -> TMatrix:
    """Load a tmat.h5 file as one K-batched :class:`TMatrix` (io.py:539).

    All parameter axes of ``/tmatrix`` (everything but the last two) are flattened
    into ``K`` in C order. Different incident and scattered modes are merged into one
    basis (union), the missing entries are zero.

    Args:
        filename: Path, ``h5py.File`` or group.
        lunit: Length unit for ``k0`` if the file has no positions with a unit.
    """
    _require_h5py()
    if isinstance(filename, h5py.Group):
        return _load_hdf5(filename, lunit)
    with h5py.File(filename, "r") as f:
        return _load_hdf5(f, lunit)


def _get(h5file, keys, default=None):
    for key in keys:
        if key in h5file:
            return h5file[key][()]
    return default


def _load_hdf5(h5file, lunit):
    for freq_type in ("frequency", "angular_frequency", "vacuum_wavelength",
                      "vacuum_wavenumber", "angular_vacuum_wavenumber"):  # fmt: skip
        if freq_type in h5file:
            break
    else:
        raise ValueError("no definition of frequency found")
    if "modes/positions" in h5file:
        k0unit = h5file["modes/positions"].attrs.get("unit", lunit) + r"^{-1}"
    else:
        k0unit = lunit + r"^{-1}"
    tms = h5file["tmatrix"][...]
    k0s = _convert_to_k0(h5file[freq_type][()], freq_type,
                         h5file[freq_type].attrs["unit"], k0unit)  # fmt: skip
    epsilon = _get(h5file, ["embedding/relative_permittivity"])
    mu = _get(h5file, ["embedding/relative_permeability"])
    if epsilon is None and mu is None:
        n = _get(h5file, ["embedding/refractive_index"], np.array(1))
        z = _get(h5file, ["embedding/relative_impedance"], 1 / n)
        epsilon, mu = n / z, n * z
    epsilon = 1 if epsilon is None else epsilon
    mu = 1 if mu is None else mu
    # treams writes "chirality" and "index" but reads "chirality_parameter" and
    # "position_index" (D40): accept both
    kappa = _get(h5file, ["embedding/chirality", "embedding/chirality_parameter"], 0)
    positions = _get(h5file, ["modes/positions"], np.zeros((1, 3)))
    modes = {}
    for side in ("incident", "scattered"):
        modes[side] = [
            _get(h5file, [f"modes/{q}_{side}", f"modes/{q}"])
            for q in ("l", "m", "polarization")
        ]
        if any(x is None for x in modes[side]):
            raise ValueError("mode definition missing")
    pol_inc, poltype = _translate_polarizations_inv(modes["incident"][2])
    pol_sca, poltype_sca = _translate_polarizations_inv(modes["scattered"][2])
    if poltype_sca != poltype:
        raise ValueError("different poltypes for incident and scattered modes")
    l_inc, m_inc = (np.asarray(x) for x in modes["incident"][:2])
    l_sca, m_sca = (np.asarray(x) for x in modes["scattered"][:2])
    pidx_inc = _get(h5file, ["modes/position_index_incident", "modes/position_index",
                             "modes/index"], np.zeros_like(l_inc))  # fmt: skip
    pidx_sca = _get(h5file, ["modes/position_index_scattered", "modes/position_index",
                             "modes/index"], np.zeros_like(l_sca))  # fmt: skip
    rows_inc = [tuple(int(v) for v in r) for r in zip(pidx_inc, l_inc, m_inc, pol_inc,
                                                    strict=True)]  # fmt: skip
    rows_sca = [tuple(int(v) for v in r) for r in zip(pidx_sca, l_sca, m_sca, pol_sca,
                                                    strict=True)]  # fmt: skip
    table = list(dict.fromkeys(rows_inc + rows_sca))
    index = {r: i for i, r in enumerate(table)}
    basis = SphericalWaveBasis(HashableArray(np.array(table, int)), positions)
    shape = tms.shape[:-2]
    kk = int(np.prod(shape, dtype=int))
    data = np.zeros((kk, len(table), len(table)), complex)
    ix_sca = np.array([index[r] for r in rows_sca])[:, None]
    ix_inc = np.array([index[r] for r in rows_inc])[None, :]
    data[:, ix_sca, ix_inc] = tms.reshape((kk, *tms.shape[-2:]))

    def flat(x):
        return np.broadcast_to(np.asarray(x), shape).reshape(kk)

    material = Material(flat(epsilon), flat(mu), flat(kappa))
    return TMatrix(data, flat(k0s), basis, material=material, poltype=poltype)
