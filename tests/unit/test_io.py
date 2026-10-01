"""Tests for treax.io (#60).

References: treams' tests/unit/test_io.py (TestSaveHDF5, TestLoadHdf5; the 4 x 3
parameter grid becomes K = 12) and round trips with files written and read by treams
(oracle).
"""

import numpy as np
import pytest

import treax

h5py = pytest.importorskip("h5py")
from treax import io  # noqa: E402


def _file(name="test.h5"):
    return h5py.File(name, "x", driver="core", backing_store=False)


class TestSave:
    def test_helicity(self):
        with _file() as fp:
            m = np.arange(12 * 16 * 16).reshape((12, 16, 16))
            eps = np.repeat(np.arange(1, 5), 3)
            mu = np.tile(np.arange(1, 4), 4)
            tm = treax.TMatrix(m, k0=7, material=treax.Material(eps, mu, 0.5))
            issues = io.save_hdf5(
                fp, tm, "testname", "testdescr", lunit="µm",
                uuid=b"12345678123456781234567812345678",
            )  # fmt: skip
            assert issues and "storage_format_version" not in fp.attrs
            assert np.all(fp["tmatrix"][...] == m)
            assert fp["angular_vacuum_wavenumber"][...] == 7
            assert np.all(fp["embedding/relative_permittivity"][...] == eps)
            assert np.all(fp["embedding/relative_permeability"][...] == mu)
            assert fp["embedding/chirality"][...] == 0.5
            assert np.all(fp["modes/l"][...] == tm.basis.l)
            assert np.all(fp["modes/m"][...] == tm.basis.m)
            pols = [i.decode() for i in fp["modes/polarization"][...]]
            assert pols == 8 * ["positive", "negative"]
            assert fp["uuid"][()] == b"12345678123456781234567812345678"
            assert fp.attrs["name"] == "testname"
            assert fp.attrs["description"] == "testdescr"
            assert fp["angular_vacuum_wavenumber"].attrs["unit"] == r"µm^{-1}"

    def test_parity_list(self):
        with _file() as fp:
            m = np.arange(4 * 16 * 16).reshape((4, 16, 16))
            tms = [treax.TMatrix(m[i], k0=i + 1, poltype="parity") for i in range(4)]
            io.save_hdf5(fp, tms, "testname", "testdescr")
            assert np.all(fp["tmatrix"][...] == m)
            assert np.all(fp["angular_vacuum_wavenumber"][...] == np.arange(1, 5))
            assert fp["embedding/relative_permittivity"][...] == 1
            assert "embedding/chirality" not in fp
            pols = [i.decode() for i in fp["modes/polarization"][...]]
            assert pols == 8 * ["electric", "magnetic"]

    def test_compliant(self):
        with _file() as fp:
            tm = treax.TMatrix.sphere(1, 2.0, 0.3, [4, 1])
            issues = io.save_hdf5(
                fp, tm, computation={"method": "Mie", "keywords": "semi-analytical"},
                scatterers={"name": "sphere", "geometry": {"shape": "sphere",
                                                           "radius": 0.3}},
            )  # fmt: skip
            assert issues == [] and fp.attrs["storage_format_version"] == "v1"
            assert fp["scatterer/geometry/radius"][()] == 0.3
            assert "software" in fp["computation"].attrs

    def test_incompatible(self):
        a = treax.TMatrix(np.eye(6), k0=1)
        b = treax.TMatrix(np.eye(16), k0=1)
        with _file() as fp, pytest.raises(ValueError):
            io.save_hdf5(fp, [a, b])


class TestLoad:
    def test(self):
        with _file() as fp:
            fp.create_dataset(
                "tmatrix", data=np.arange(4 * 3 * 6 * 4).reshape((4, 3, 6, 4))
            )
            fp.create_dataset("frequency", data=np.arange(1, 5)[:, None])
            fp["frequency"].attrs["unit"] = "THz"
            fp.create_dataset("embedding/refractive_index", data=4)
            fp.create_dataset("modes/positions", data=[[0, 0, 0]])
            fp.create_dataset("modes/l_incident", data=[1, 1, 2, 2])
            fp.create_dataset("modes/l_scattered", data=6 * [1])
            fp.create_dataset("modes/m_incident", data=4 * [0])
            fp.create_dataset("modes/m_scattered", data=[-1, -1, 0, 0, 1, 1])
            fp.create_dataset(
                "modes/polarization_incident", data=2 * ["electric", "magnetic"]
            )
            fp.create_dataset(
                "modes/polarization_scattered", data=3 * ["electric", "magnetic"]
            )
            tm = io.load_hdf5(fp)
        basis = treax.SphericalWaveBasis(
            [(1, 0, 0), (1, 0, 1), (2, 0, 0), (2, 0, 1), (1, -1, 0), (1, -1, 1),
             (1, 1, 0), (1, 1, 1)]
        )  # fmt: skip
        assert tm.data.shape == (12, 8, 8)  # the 4 x 3 grid flattened into K
        k0 = 2 * np.pi / 299792.458
        np.testing.assert_allclose(tm.k0[:4], [k0, k0, k0, 2 * k0], rtol=1e-15)
        assert tm.poltype == "parity"
        assert tm.basis <= basis and basis <= tm.basis
        expect = [
            [272, 273, 274, 275, 0, 0, 0, 0], [276, 277, 278, 279, 0, 0, 0, 0],
            [0] * 8, [0] * 8,
            [264, 265, 266, 267, 0, 0, 0, 0], [268, 269, 270, 271, 0, 0, 0, 0],
            [280, 281, 282, 283, 0, 0, 0, 0], [284, 285, 286, 287, 0, 0, 0, 0],
        ]  # fmt: skip
        np.testing.assert_array_equal(tm.data[11], expect)
        np.testing.assert_allclose(tm.material.n, 4)

    def test_round_trip(self, tmp_path):
        pos = [[0, 0, 0], [0.4, 0.1, -0.2]]
        k0 = np.array([0.8, 1.1, 1.5])
        eps = np.array([4.0 + 0.1j, 5.0, 6.0])
        t = treax.TMatrix.sphere(2, k0, 0.2, [eps, (1.2, 1, 0.05)])
        tm = treax.TMatrix.cluster([t, t], pos).interaction.solve()
        path = tmp_path / "t.h5"
        with h5py.File(path, "w") as fp:
            io.save_hdf5(fp, tm, lunit="um")
        back = io.load_hdf5(path, lunit="um")
        np.testing.assert_allclose(back.data, tm.data, rtol=1e-15)
        np.testing.assert_allclose(back.k0, k0, rtol=1e-15)
        assert back.basis == tm.basis and back.poltype == tm.poltype
        assert back.material == tm.material


@pytest.mark.oracle
@pytest.mark.filterwarnings("ignore")
class TestOracle:
    def test_treams_files(self, tmp_path):
        treams = pytest.importorskip("treams")
        tio = pytest.importorskip("treams.io")
        k0 = [0.8, 1.1]
        refs = [treams.TMatrix.sphere(2, k, 0.3, [4 + 0.1j, (1.2, 1, 0.05)])
                for k in k0]  # fmt: skip
        path = tmp_path / "treams.h5"
        with h5py.File(path, "w") as fp:
            tio.save_hdf5(fp, refs)
        ours = io.load_hdf5(path)
        for i, ref in enumerate(refs):
            np.testing.assert_allclose(ours.data[i], np.asarray(ref), rtol=1e-15)
            assert np.isclose(ours.k0[i], ref.k0)
        assert ours.material == treax.Material(1.2, 1, 0.05)  # D40: treams drops it
        path2 = tmp_path / "treax.h5"
        tm = treax.TMatrix.sphere(2, np.array(k0), 0.3, [4 + 0.1j, (1.2, 1, 0.05)])
        with h5py.File(path2, "w") as fp:
            io.save_hdf5(fp, tm)
        back = tio.load_hdf5(str(path2))
        for i in range(2):
            np.testing.assert_allclose(np.asarray(back[i]), tm.data[i], rtol=1e-15)
            assert np.isclose(back[i].k0, k0[i])
