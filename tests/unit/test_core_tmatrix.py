"""Tests for treax.TMatrix and the illumination helpers (#57).

References: treams' tests/unit/test_tmatrix.py (ported: values per K entry, K = 1),
K > 1 against a loop over treams T-matrices (oracle) and jit/grad checks.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import treax
from treax import TMatrix
from treax.testing import RTOL_TIGHT


def isclose(a, b, rel_tol=1e-09, abs_tol=0.0):
    a = complex(np.asarray(a).reshape(()))
    return abs(a - b) <= max(rel_tol * max(abs(a), abs(b)), abs_tol)


CHIRAL = [(2 + 1j, 1, 1), (9, 1, 2)]


class TestInit:
    def test_simple(self):
        tm = TMatrix(np.eye(6), k0=1)
        assert np.all(tm.data == np.eye(6)) and np.all(tm.k0 == 1)
        assert tm.material == (1, 1, 0)
        assert tm.basis == treax.SphericalWaveBasis.default(1)
        assert tm.poltype == treax._config.POLTYPE
        assert tm.modetypes == ("singular", "regular")

    def test_complex(self):
        basis = treax.SphericalWaveBasis([[1, 0, 0], [1, 0, 1]], [1, 0, 0])
        tm = TMatrix(np.diag([1, 2]), k0=3, material=[2, 8, 1], basis=basis)
        assert np.all(tm.data == np.diag([1, 2])) and np.all(tm.k0 == 3)
        assert tm.material == (2, 8, 1) and tm.basis == basis

    def test_invalid(self):
        with pytest.raises(ValueError, match="shape"):
            TMatrix(np.ones((1, 2, 3)), k0=1)
        with pytest.raises(ValueError, match="modetype"):
            TMatrix(np.eye(6), k0=1, modetype=("regular", "singular"))
        with pytest.raises(ValueError, match="k0"):
            TMatrix(np.eye(6), k0=None)
        with pytest.raises(ValueError):
            TMatrix(np.eye(5), k0=1)


class TestSphere:
    def test(self):
        tm = TMatrix.sphere(2, 3, 4, [(2, 1, 1), (9, 1, 2)])
        m = treax.coeffs.mie_table(2, [12.0], [2, 9], [1, 1], [1, 2])[1:]
        t = np.asarray(tm.data[0])
        d, dm, dp = np.diag(t), np.diag(t, -1), np.diag(t, 1)
        assert np.allclose(d[:6:2], m[0, 1, 1], rtol=1e-15)
        assert np.allclose(d[1:6:2], m[0, 0, 0], rtol=1e-15)
        assert np.allclose(d[6::2], m[1, 1, 1], rtol=1e-15)
        assert np.allclose(d[7::2], m[1, 0, 0], rtol=1e-15)
        assert np.allclose(dm[:6:2], m[0, 0, 1], rtol=1e-15)
        assert np.allclose(dp[:6:2], m[0, 1, 0], rtol=1e-15)
        assert np.allclose(dm[6::2], m[1, 0, 1], rtol=1e-15)
        assert np.allclose(dp[6::2], m[1, 1, 0], rtol=1e-15)
        assert np.all(dm[1:6:2] == 0) and np.all(dp[1:6:2] == 0)
        assert np.all(dm[7::2] == 0) and np.all(dp[7::2] == 0)
        assert np.all(np.triu(t, 2) == 0) and np.all(np.tril(t, -2) == 0)
        assert np.all(tm.k0 == 3) and tm.material == (9, 1, 2)
        assert tm.poltype == "helicity"
        assert tm.basis == treax.SphericalWaveBasis.default(2)

    def test_radii_materials(self):
        with pytest.raises(ValueError, match="radii"):
            TMatrix.sphere(2, 3, [1, 2], [4, 1])


class TestSpheres:
    @pytest.mark.parametrize(
        "radii, mats, poltype",
        [([0.3, 0.4, 0.5], [(4 + 0.1j, 1, 0.1), 1], None),
         ([[0.2, 0.3], [0.1, 0.4]], [jnp.array([4, 5 + 1j]), (2, 1, 0.1), 1.5], None),
         ([0.3, 0.4], [4, 1], "parity")],
    )  # fmt: skip
    def test_equals_sphere(self, radii, mats, poltype):
        k0 = jnp.array([1.0, 1.4])
        many = TMatrix.spheres(3, k0, radii, mats, poltype)
        assert len(many) == len(radii)
        for tm, r in zip(many, radii, strict=True):
            ref = TMatrix.sphere(3, k0, r, mats, poltype)
            assert tm.basis == ref.basis and tm.poltype == ref.poltype
            assert tm.material == ref.material
            np.testing.assert_array_equal(tm.data, ref.data)

    def test_complex_frequency(self):
        k0 = jnp.array([1.0 - 0.05j, 1.4 + 0.02j])
        many = TMatrix.spheres(2, k0, [0.3, 0.4], [4 + 0.1j, 1])
        for tm, r in zip(many, [0.3, 0.4], strict=True):
            ref = TMatrix.sphere(2, k0, r, [4 + 0.1j, 1])
            np.testing.assert_array_equal(tm.k0, ref.k0)
            np.testing.assert_array_equal(tm.data, ref.data)

    def test_grad(self):
        def f(radii):
            tms = TMatrix.spheres(2, 1.1, radii, [4 + 0.1j, 1])
            return sum(jnp.sum(jnp.abs(t.data) ** 2) for t in tms)

        def g(radii):
            tms = [TMatrix.sphere(2, 1.1, r, [4 + 0.1j, 1]) for r in radii]
            return sum(jnp.sum(jnp.abs(t.data) ** 2) for t in tms)

        x = jnp.array([0.3, 0.5])
        np.testing.assert_allclose(jax.grad(f)(x), jax.grad(g)(x), rtol=1e-13)


class TestInteractionBlocks:
    """``1 - T C`` uses the block-diagonal T of a cluster (and falls back)."""

    def _cluster(self):
        k0 = jnp.array([1.0, 1.2])
        tms = TMatrix.spheres(2, k0, [0.3, 0.35, 0.4], [4 + 0.1j, 1])
        return TMatrix.cluster(tms, [[0, 0, 0], [1.2, 0, 0], [0, 1.1, 0.3]])

    def _ref(self, tm):
        c = treax.core._operators.expand(
            tm.basis, ("regular", "singular"), k0=tm.k0, material=tm.material,
            poltype=tm.poltype,
        )  # fmt: skip
        return np.eye(len(tm.basis)) - np.asarray(tm.data) @ np.asarray(c.data)

    @pytest.fixture(autouse=True)
    def _small_blocks(self, monkeypatch):
        # exercise the block path on small systems (its size threshold is 512 modes)
        monkeypatch.setattr(treax.core._tmatrix, "_BLOCK_MIN_MODES", 0)

    def test_block_and_dense(self):
        tm = self._cluster()
        full = tm._like(tm.data + 0.01)  # not block diagonal: dense product
        for t in (tm, full):
            np.testing.assert_allclose(t.interaction().data, self._ref(t),
                                       rtol=1e-13, atol=1e-15)  # fmt: skip
            out = jax.jit(lambda t: t.interaction().data)(t)
            np.testing.assert_allclose(out, self._ref(t), rtol=1e-13, atol=1e-15)
        ref = np.linalg.solve(self._ref(tm), tm.data)
        # against the matrix scale: entries ~1e-8 of the largest one carry the LU's
        # rounding, which differs between numpy's and XLA's LAPACK calls
        atol = RTOL_TIGHT * np.max(np.abs(ref))
        out = tm.interaction.solve().data
        np.testing.assert_allclose(out, ref, rtol=RTOL_TIGHT, atol=atol)

    def test_unequal_blocks(self):
        k0 = 1.0
        tms = [TMatrix.sphere(1, k0, 0.3, [4, 1]), TMatrix.sphere(2, k0, 0.4, [4, 1])]
        tm = TMatrix.cluster(tms, [[0, 0, 0], [1.2, 0, 0]])
        np.testing.assert_allclose(tm.interaction().data, self._ref(tm), rtol=1e-13,
                                   atol=1e-15)  # fmt: skip


class TestProperties:
    def test_xs_ext_avg(self):
        tm = TMatrix.sphere(2, 3, [4], CHIRAL)
        assert isclose(tm.xs_ext_avg, 2.9294930236877077)

    def test_xs_ext_avg_kappa_zero(self):
        tm = TMatrix.sphere(2, 3, [4], [(2 + 1j, 3), (9, 4)])
        assert isclose(tm.xs_ext_avg, 0.15523595021864234)

    def test_xs_sca_avg(self):
        tm = TMatrix.sphere(2, 3, [4], CHIRAL)
        assert isclose(tm.xs_sca_avg, 1.6603264386283758)

    def test_xs_sca_avg_kappa_zero(self):
        tm = TMatrix.sphere(2, 3, [4], [(2 + 1j, 3), (9, 4)])
        assert isclose(tm.xs_sca_avg, 0.08434021223849283)

    def test_cd(self):
        assert isclose(TMatrix.sphere(2, 3, [4], CHIRAL).cd, -0.9230263013362784)

    def test_chi(self):
        assert isclose(TMatrix.sphere(2, 3, [4], CHIRAL).chi, 0.7483463517622965)

    def test_db(self):
        assert isclose(TMatrix.sphere(2, 3, [4], CHIRAL).db, 0.6085814346536764)

    def test_modes(self):
        tm = TMatrix.sphere(2, 3, [4], CHIRAL)
        l, m, pol = tm.basis.lms  # noqa: E741
        assert np.all(l == 6 * [1] + 10 * [2])
        assert np.all(m == [-1, -1, 0, 0, 1, 1, -2, -2, -1, -1, 0, 0, 1, 1, 2, 2])
        assert np.all(pol == [int((i + 1) % 2) for i in range(16)])

    def test_not_global(self):
        tm = TMatrix.cluster(
            [TMatrix.sphere(1, 1, 0.1, [4, 1])] * 2, [[0, 0, 0], [1, 0, 0]]
        )
        with pytest.raises(NotImplementedError):
            _ = tm.xs_ext_avg


class TestXs:
    def test(self):
        tm = TMatrix.sphere(2, 3, [4], CHIRAL)
        illu = treax.plane_wave([0, 0, 1], [0.5, 0], k0=tm.k0, material=tm.material)
        xs = tm.xs(illu, 0.125)
        assert isclose(xs[0], 3.194830855171616) and isclose(xs[1], 5.63547158)


class TestTranslate:
    def test(self):
        tm = TMatrix.sphere(3, 0.1, [0.2], [(2 + 1j, 1.1, 1), (9, 1, 2)])
        rs = np.array([[0.1, 0.2, 0.3], [-0.4, -0.5, -0.4]])
        out = tm.translate(rs[0]).translate(rs[1]).translate(-rs[0] - rs[1])
        assert np.all(np.abs(out.data - tm.data) < 1e-8)

    def test_kappa_zero(self):
        tm = TMatrix.sphere(3, 0.1, [0.2], [(2 + 1j, 1.1), (9, 1)])
        rs = np.array([[0.1, 0.2, 0.3], [-0.4, -0.5, -0.4]])
        out = tm.translate(rs[0]).translate(rs[1]).translate(-rs[0] - rs[1])
        assert np.all(np.abs(out.data - tm.data) < 1e-8)


class TestClusterRotate:
    def test(self):
        tms = [TMatrix.sphere(3, 0.1, [0.1], [i * i, 1]) for i in range(1, 5)]
        rs1 = np.array([[0, 0, 0], [0.2, 0, 0], [0, 0.2, 0], [0, 0, 0.2]])
        b3 = treax.SphericalWaveBasis.default(3)
        tm1 = TMatrix.cluster(tms, rs1).interaction.solve().expand(b3)
        tm1 = tm1.rotate(1, 2, 3)
        a = np.array([[np.cos(1), -np.sin(1), 0], [np.sin(1), np.cos(1), 0], [0, 0, 1]])
        b = np.array([[np.cos(2), 0, np.sin(2)], [0, 1, 0], [-np.sin(2), 0, np.cos(2)]])
        c = np.array([[np.cos(3), -np.sin(3), 0], [np.sin(3), np.cos(3), 0], [0, 0, 1]])
        rs2 = (a @ b @ c @ rs1.T).T
        tm2 = TMatrix.cluster(tms, rs2).interaction.solve().expand(b3)
        assert np.all(np.abs(tm1.data - tm2.data) < 1e-15)


class TestIllumination:
    def test_spherical_wave(self):
        x = treax.spherical_wave(2, -1, 0, k0=1.0)
        assert x.data.shape == (1, 16) and x.data[0, 9] == 1 and np.sum(x.data) == 1

    def test_cylindrical_wave(self):
        x = treax.cylindrical_wave(0.3, -1, 1, k0=1.0)
        assert x.data.shape == (1, 6) and x.data[0, 0] == 1 and np.sum(x.data) == 1

    def test_plane_wave_int(self):
        x = treax.plane_wave([0, 0, 1], 1)  # the basis has the order pol = 1, 0
        np.testing.assert_array_equal(x.data, [[1, 0]])
        x = treax.plane_wave([0.3, 0.4], 0)
        np.testing.assert_array_equal(x.data, [[0, 1]])

    def test_plane_wave_angle(self):
        a = treax.plane_wave_angle(0.3, 0.4, [1, 0.5j, 0], k0=1.0, material=1)
        q = [np.sin(0.3) * np.cos(0.4), np.sin(0.3) * np.sin(0.4), np.cos(0.3)]
        b = treax.plane_wave(q, [1, 0.5j, 0], k0=1.0, material=1)
        np.testing.assert_allclose(a.data, b.data, rtol=1e-14)


class TestKAxis:
    def test_sphere_dispersive(self):
        k0 = jnp.array([1.0, 1.5, 2.0])
        eps = jnp.array([4.0, 5.0 + 0.2j, 6.0])
        tm = TMatrix.sphere(2, k0, 0.5, [eps, 1])
        assert tm.data.shape == (3, 16, 16)
        for i in range(3):
            ref = TMatrix.sphere(2, k0[i], 0.5, [eps[i], 1])
            np.testing.assert_allclose(tm.data[i], ref.data[0], rtol=1e-14)
        assert tm.xs_ext_avg.shape == (3,)

    def test_cluster_solve_jit_grad(self):
        k0 = jnp.array([1.0, 1.5])

        def f(pos, radius):
            t = TMatrix.sphere(2, k0, radius, [4.0, 1])
            tm = TMatrix.cluster([t, t], pos).interaction.solve()
            illu = treax.plane_wave([0, 0, 1], [1, 0], k0=k0, material=1)
            illu = illu.expand(tm.basis)
            return tm.xs(illu)[1]

        pos = jnp.array([[0.0, 0, 0], [0.8, 0.1, 0.2]])
        ref = f(pos, 0.3)
        assert ref.shape == (2,)
        np.testing.assert_allclose(jax.jit(f)(pos, 0.3), ref, rtol=1e-12)
        gp, gr = jax.grad(lambda p, r: jnp.sum(f(p, r)), argnums=(0, 1))(pos, 0.3)
        assert np.all(np.isfinite(gp)) and np.isfinite(gr) and gr != 0
        h = 1e-6
        fd = (jnp.sum(f(pos, 0.3 + h)) - jnp.sum(f(pos, 0.3 - h))) / (2 * h)
        np.testing.assert_allclose(gr, fd, rtol=1e-6)

    def test_block_diag_derivatives(self):
        from jax.test_util import check_grads

        from treax.core._tmatrix import _block_diag

        rng = np.random.default_rng(0)
        blocks = [
            jnp.asarray(rng.random((3, m, m)) + 1j * rng.random((3, m, m)))
            for m in (2, 4, 1)
        ]
        blocks[2] = blocks[2].real  # mixed dtypes
        out = _block_diag(*blocks)
        ref = jax.scipy.linalg.block_diag(*(b[1] for b in blocks))
        np.testing.assert_array_equal(out[1], ref)
        assert out.dtype == jnp.complex128
        check_grads(_block_diag, blocks, order=2, modes=("fwd", "rev"))

        # cluster of unequal blocks: derivatives through the assembly
        k0 = jnp.array([1.0, 1.5])
        t1 = TMatrix.sphere(1, k0, 0.3, [4.0, 1])
        t2 = TMatrix.sphere(2, k0, 0.4, [4.0, 1])

        def g(pos):
            return jnp.abs(TMatrix.cluster([t2, t1], pos).data).sum()

        pos = jnp.array([[0.0, 0, 0], [0.8, 0.1, 0.2]])
        check_grads(g, (pos,), order=1, modes=("fwd", "rev"))


@pytest.mark.oracle
@pytest.mark.filterwarnings("ignore:'where' used without 'out'")
class TestOracle:
    def test_k_loop(self):
        treams = pytest.importorskip("treams")
        k0 = np.array([0.8, 1.3, 1.9])
        # lossy cores: cd of a lossless sphere is 0 / 0 (rounding noise)
        eps = np.array([4.0 + 0.1j, 5.0 + 0.05j, 2.25 + 0.3j])
        pos = [[0, 0, 0], [0.7, 0.2, -0.1]]
        tm = TMatrix.sphere(2, k0, [0.2, 0.3], [eps, (2.25, 1, 0.05), 1.2])
        cl = TMatrix.cluster([tm, tm], pos).interaction.solve()
        illu = treax.plane_wave([0.1, 0.2, 0.9], [1, 0.5j, 0], k0=k0, material=1.2)
        xs = cl.xs(illu)
        for i in range(3):
            mats = [eps[i], treams.Material(2.25, 1, 0.05), 1.2]
            ref = treams.TMatrix.sphere(2, k0[i], [0.2, 0.3], mats)
            np.testing.assert_allclose(tm.data[i], np.asarray(ref), rtol=1e-13)
            for q in ("xs_ext_avg", "xs_sca_avg", "cd", "chi", "db"):
                np.testing.assert_allclose(
                    getattr(tm, q)[i], getattr(ref, q), rtol=1e-11
                )
            rcl = treams.TMatrix.cluster([ref, ref], pos).interaction.solve()
            np.testing.assert_allclose(
                cl.data[i], np.asarray(rcl), rtol=1e-11, atol=1e-15
            )
            rillu = treams.plane_wave(
                [0.1, 0.2, 0.9], [1, 0.5j, 0], k0=k0[i], material=1.2
            )
            np.testing.assert_allclose(illu.data[i], np.asarray(rillu), rtol=1e-14)
            rxs = rcl.xs(rillu)
            np.testing.assert_allclose([xs[0][i], xs[1][i]], rxs, rtol=1e-11)

    def test_parity_and_partial(self):
        treams = pytest.importorskip("treams")
        ours = TMatrix.sphere(2, 1.1, 0.4, [(4, 1, 0), 1], poltype="parity")
        ref = treams.TMatrix.sphere(2, 1.1, 0.4, [(4, 1, 0), 1], poltype="parity")
        np.testing.assert_allclose(
            ours.data[0], np.asarray(ref), rtol=1e-14, atol=1e-16
        )
        for poltype in ("parity", "helicity"):
            a = treax.plane_wave(
                [0.3, 0.2], [0.2, 1, 0.1j], k0=1.1, material=2.25, poltype=poltype
            )
            b = treams.plane_wave(
                [0.3, 0.2], [0.2, 1, 0.1j], k0=1.1, material=2.25, poltype=poltype
            )
            np.testing.assert_allclose(a.data[0], np.asarray(b), rtol=1e-14)
        lat = treax.Lattice.square(0.9)
        tl = ours.latticeinteraction.solve(lat, [0.1, 0.2])
        rl = ref.latticeinteraction.solve(treams.Lattice.square(0.9), [0.1, 0.2])
        np.testing.assert_allclose(tl.data[0], np.asarray(rl), rtol=1e-7, atol=1e-10)
        assert tl.lattice == lat
