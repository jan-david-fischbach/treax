"""Tests for treax.TMatrixC (#58).

References: treams' tests/unit/test_tmatrixc.py (ported; values per K entry) and a
K > 1 loop over treams (oracle).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import treax
from treax import TMatrixC


def isclose(a, b, rel_tol=1e-09, abs_tol=0.0):
    a = complex(np.asarray(a).reshape(()))
    return abs(a - b) <= max(rel_tol * max(abs(a), abs(b)), abs_tol)


CHIRAL = [(2 + 1j, 1, 1), (9, 1, 2)]


class TestInit:
    def test_simple(self):
        tm = TMatrixC(np.eye(6), k0=1)
        assert np.all(tm.data == np.eye(6)) and np.all(tm.k0 == 1)
        assert tm.material == (1, 1, 0) and tm.poltype == "helicity"
        assert np.all(np.asarray(tm.basis.positions) == [[0, 0, 0]])
        assert np.all(np.asarray(tm.basis.kz) == 6 * [0])
        assert np.all(tm.basis.m == [-1, -1, 0, 0, 1, 1])
        assert np.all(tm.basis.pol == [1, 0, 1, 0, 1, 0])
        assert np.all(tm.basis.pidx == 0) and np.all(tm.ks == np.array([[1, 1]]))

    def test_complex(self):
        basis = treax.CylindricalWaveBasis([[1, 0, 0], [1, 0, 1]], [1, 0, 0])
        tm = TMatrixC(
            np.diag([1, 2]), k0=3, material=treax.Material(2, 8, 1), basis=basis
        )
        assert np.all(tm.data == np.diag([1, 2])) and tm.material == (2, 8, 1)
        assert np.all(np.asarray(tm.basis.kz) == [1, 1]) and np.all(
            tm.basis.pol == [0, 1]
        )
        assert np.allclose(tm.ks, [[9, 15]], rtol=1e-15)

    def test_invalid(self):
        with pytest.raises(ValueError):
            TMatrixC(np.eye(6), k0=1, basis=treax.SphericalWaveBasis.default(1))


class TestCylinder:
    def test(self):
        tm = TMatrixC.cylinder([1], 2, 3, 4, [(2, 1, 1), (9, 1, 2)])
        m = treax.coeffs.mie_cyl_table(2, 1, 3, [4.0], [2, 9], [1, 1], [1, 2])
        t = np.asarray(tm.data[0])
        for i in range(5):
            blk = t[2 * i : 2 * i + 2, 2 * i : 2 * i + 2]
            np.testing.assert_allclose(blk, np.asarray(m[i])[::-1, ::-1], rtol=1e-15)
        assert np.all(np.abs(t - np.diag(np.diag(t)) - np.diag(np.diag(t, 1), 1)
                             - np.diag(np.diag(t, -1), -1)) == 0)  # fmt: skip
        assert np.all(tm.k0 == 3) and tm.material == (9, 1, 2)
        assert np.all(np.asarray(tm.basis.kz) == 10 * [1])
        assert np.all(tm.basis.m == [-2, -2, -1, -1, 0, 0, 1, 1, 2, 2])
        assert np.all(tm.basis.pol == [int((i + 1) % 2) for i in range(10)])
        assert np.allclose(tm.ks, [[3, 15]], rtol=1e-15)


class TestProperties:
    def test_xw_ext_avg(self):
        tm = TMatrixC.cylinder([-1, 1], 1, 3, [4], CHIRAL)
        assert isclose(tm.xw_ext_avg, 1.2047234457348013)

    def test_xw_ext_avg_kappa_zero(self):
        tm = TMatrixC.cylinder([-1, 1], 1, 3, [4], [(2 + 1j, 3), (9,)])
        assert isclose(tm.xw_ext_avg, 0.6661748147466017)

    def test_xw_sca_avg(self):
        tm = TMatrixC.cylinder([-1, 1], 1, 3, [4], CHIRAL)
        assert isclose(tm.xw_sca_avg, 0.6847986332271352)

    def test_xw_sca_avg_kappa_zero(self):
        tm = TMatrixC.cylinder([-1, 1], 1, 3, [4], [(2 + 1j, 3), (9, 4)])
        assert isclose(tm.xw_sca_avg, 0.18067830829683562)

    def test_krho(self):
        tm = TMatrixC.cylinder([0, 5], 1, 3, [1], [(2 + 1j,), ()])
        ref = [3, 3, 3, 3, 3, 3, 4j, 4j, 4j, 4j, 4j, 4j]
        assert np.all(np.abs(tm.krhos[0] - np.array(ref)) < 1e-15)

    def test_modes(self):
        tm = TMatrixC.cylinder([-1, 1], 1, 3, [4], CHIRAL)
        kz, m, pol = tm.basis.zms
        assert np.all(np.asarray(kz) == 6 * [-1] + 6 * [1])
        assert np.all(m == [-1, -1, 0, 0, 1, 1, -1, -1, 0, 0, 1, 1])
        assert np.all(pol == [int((i + 1) % 2) for i in range(12)])

    def test_fullmodes(self):
        tm = TMatrixC.cylinder([-1, 1], 1, 3, [4], CHIRAL)
        pidx, kz, m, pol = tm.basis[()]
        assert np.all(np.asarray(kz) == 6 * [-1] + 6 * [1]) and np.all(pidx == 0)
        assert np.all(m == [-1, -1, 0, 0, 1, 1, -1, -1, 0, 0, 1, 1])


class TestKAxis:
    def test_cylinder_dispersive_and_grad(self):
        k0 = jnp.array([1.0, 1.5])
        eps = jnp.array([4.0, 5.0 + 0.2j])
        tm = TMatrixC.cylinder([0.1, -0.2], 2, k0, 0.5, [eps, 1])
        assert tm.data.shape == (2, 20, 20)
        for i in range(2):
            ref = TMatrixC.cylinder([0.1, -0.2], 2, k0[i], 0.5, [eps[i], 1])
            np.testing.assert_allclose(tm.data[i], ref.data[0], rtol=1e-13)

        def f(radius):
            t = TMatrixC.cylinder([0.1], 1, k0, radius, [4.0, 1])
            c = TMatrixC.cluster([t, t], [[0, 0, 0], [1.1, 0.3, 0]])
            return jnp.sum(c.interaction.solve().data.real)

        g = jax.grad(f)(0.4)
        h = 1e-6
        np.testing.assert_allclose(g, (f(0.4 + h) - f(0.4 - h)) / (2 * h), rtol=1e-6)


@pytest.mark.oracle
@pytest.mark.filterwarnings("ignore:'where' used without 'out'")
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
class TestOracle:
    def test_k_loop(self):
        treams = pytest.importorskip("treams")
        k0 = np.array([0.9, 1.4])
        eps = np.array([4.0 + 0.1j, 5.0 + 0.05j])
        kz = 0.2
        pos = [[0, 0, 0], [0.8, 0.3, 0]]
        tm = TMatrixC.cylinder([kz], 2, k0, [0.2, 0.3], [eps, (2.25, 1, 0.05), 1.2])
        cl = TMatrixC.cluster([tm, tm], pos).interaction.solve()
        for i in range(2):
            mats = [eps[i], treams.Material(2.25, 1, 0.05), 1.2]
            ref = treams.TMatrixC.cylinder([kz], 2, k0[i], [0.2, 0.3], mats)
            np.testing.assert_allclose(tm.data[i], np.asarray(ref), rtol=1e-12)
            for q in ("xw_ext_avg", "xw_sca_avg"):
                np.testing.assert_allclose(
                    getattr(tm, q)[i], getattr(ref, q), rtol=1e-11
                )
            rcl = treams.TMatrixC.cluster([ref, ref], pos).interaction.solve()
            np.testing.assert_allclose(
                cl.data[i], np.asarray(rcl), rtol=1e-11, atol=1e-15
            )
            # plane wave with the T-matrix kz
            k = k0[i] * 1.2
            kvec = [np.sqrt(k**2 - kz**2), 0, kz]
            ill = treax.plane_wave(kvec, [1, 0], k0=k0[i], material=1.2)
            rill = treams.plane_wave(kvec, [1, 0], k0=k0[i], material=1.2)
            a = treax.TMatrixC(cl.data[i], k0[i], cl.basis, material=1.2).xw(ill)
            b = rcl.xw(rill)
            np.testing.assert_allclose(np.ravel(a), b, rtol=1e-10)

    def test_from_array(self):
        treams = pytest.importorskip("treams")
        tm = treax.TMatrix.sphere(2, 1.2, 0.3, [4, 1])
        rtm = treams.TMatrix.sphere(2, 1.2, 0.3, [4, 1])
        tml = tm.latticeinteraction.solve(treax.Lattice(1.0), 0.1)
        rtml = rtm.latticeinteraction.solve(1.0, 0.1)
        cb = treax.CylindricalWaveBasis.diffr_orders(0.1, 2, 1.0, 4)
        rcb = treams.CylindricalWaveBasis.diffr_orders(0.1, 2, 1.0, 4)
        x = TMatrixC.from_array(tml, cb)
        y = treams.TMatrixC.from_array(rtml, rcb)
        np.testing.assert_allclose(x.data[0], np.asarray(y), rtol=1e-8, atol=1e-11)
        assert x.lattice == tml.lattice
