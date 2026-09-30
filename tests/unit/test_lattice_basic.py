"""Tests for treax.lattice geometry helpers (#37) and Ewald eta / zero terms (#38).

References: treams golden data (``lattice_basic``), live treams (oracle), and treams'
own unit tests (tests/unit/test_lattice_module.py:398-490, TestArea ... TestCubeEdge).
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from treax import lattice
from treax.testing import (
    assert_allclose_c,
    check_transformations,
    jit_variants,
    load_golden,
    tol,
)

EPSSQ = 4e-16  # treams' test tolerance


@pytest.fixture(scope="module")
def g():
    return load_golden("lattice_basic")


# ---------------------------------------------------------- treams' own unit tests


class TestTreamsUnit:
    def test_area(self):
        assert lattice.area(np.array([[1, 2], [3, 4.0]])) == -2

    def test_volume(self):
        assert lattice.volume(np.array([[1, 2], [3, 4]])) == -2
        assert lattice.volume(np.array([[1, 2, 3], [4, 5, 6], [7, 8, 10]])) == -3
        assert lattice.volume(np.eye(3)) == 1

    def test_reciprocal_2d(self):
        res = lattice.reciprocal(3 * np.eye(2))
        assert np.all(np.abs(res - np.eye(2) * 2 * np.pi / 3) < EPSSQ)

    def test_reciprocal_3d(self):
        a = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 10]])
        res = lattice.reciprocal(a)
        expect = 2 * np.pi / (-3) * np.array([[2, 2, -3], [4, -11, 6], [-3, 6, -3]])
        assert np.all(np.abs(res - expect) < EPSSQ)

    def test_diffr_orders_0(self):
        assert np.array_equal(lattice.diffr_orders_circle(np.eye(2), 0), [[0, 0]])

    def test_diffr_orders_square(self):
        expect = [[0, 0], [0, 1], [0, -1], [1, 0], [-1, 0]]
        expect += [[1, 1], [-1, -1], [1, -1], [-1, 1]]
        assert np.array_equal(lattice.diffr_orders_circle(np.eye(2), 1.5), expect)

    def test_diffr_orders_hex(self):
        res = lattice.diffr_orders_circle([[1, 0], [0.5, np.sqrt(0.75)]], 1.1)
        expect = [[0, 0], [0, 1], [0, -1], [1, 0], [-1, 0], [1, -1], [-1, 1]]
        assert np.array_equal(res, expect)

    def test_diffr_orders_neg(self):
        res = lattice.diffr_orders_circle(np.eye(2), -1)
        assert res.size == 0
        assert res.shape == (0, 2)

    def test_cube(self):
        expect = [[i, j] for i in (-1, 0, 1) for j in (-1, 0, 1)]
        assert np.array_equal(lattice.cube(2, 1), expect)

    def test_cubeedge(self):
        expect = [[-1, -1], [-1, 0], [-1, 1], [0, -1], [0, 1], [1, -1], [1, 0], [1, 1]]
        assert np.array_equal(lattice.cubeedge(2, 1), expect)


# ------------------------------------------------------------------ golden data


class TestGolden:
    @pytest.mark.parametrize("d", [1, 2, 3])
    @pytest.mark.parametrize("n", [0, 1, 2, 5])
    def test_cube(self, g, d, n):
        np.testing.assert_array_equal(lattice.cube(d, n), g[f"cube_{d}_{n}"])
        np.testing.assert_array_equal(lattice.cubeedge(d, n), g[f"cubeedge_{d}_{n}"])

    @pytest.mark.parametrize("name", ["square", "hex", "oblique", "rect"])
    def test_diffr_orders(self, g, name):
        res = lattice.diffr_orders_circle(g[f"diffr_{name}_b"], g[f"diffr_{name}_rmax"])
        np.testing.assert_array_equal(res, g[f"diffr_{name}"])

    @jit_variants
    @pytest.mark.parametrize("d", [2, 3])
    def test_volume_reciprocal(self, g, variant, d):
        a = g[f"a{d}"]
        assert_allclose_c(variant(lattice.volume)(a), g[f"volume{d}"], **tol("lattice"))
        res = variant(lattice.reciprocal)(a)
        assert_allclose_c(res, g[f"reciprocal{d}"], rtol=1e-14, atol=0)

    @jit_variants
    @pytest.mark.parametrize("name", ["zero2d", "zero3d"])
    def test_zero(self, g, variant, name):
        res = variant(getattr(lattice, name))(g["zero_eta"])
        assert_allclose_c(res, g[name], **tol("special.integrals"))

    @jit_variants
    @pytest.mark.parametrize("d", [1, 2, 3])
    def test_eta(self, g, variant, d):
        fn = variant(functools.partial(lattice.ewald_eta, dim=d))
        res = fn(0, g["eta_k"], g[f"eta_a{d}"])
        assert_allclose_c(res, g[f"eta{d}"], rtol=1e-15, atol=0)


# --------------------------------------------------------------------- edge cases


class TestEdge:
    def test_cube_invalid(self):
        for args in [(0, 1), (4, 1), (2, -1)]:
            with pytest.raises(ValueError):
                lattice.cube(*args)
            with pytest.raises(ValueError):
                lattice.cubeedge(*args)

    def test_cube_readonly_cached(self):
        c = lattice.cube(3, 2)
        assert c is lattice.cube(3, 2)
        assert not c.flags.writeable
        assert lattice.cubeedge(3, 2).shape == (5**3 - 3**3, 3)
        assert lattice.cubeedge(1, 0).tolist() == [[0]]

    def test_diffr_orders_shape(self):
        with pytest.raises(ValueError):
            lattice.diffr_orders_circle(np.eye(3), 1)

    def test_vectors_shape(self):
        with pytest.raises(ValueError):
            lattice.volume(np.ones((2, 3)))
        with pytest.raises(ValueError):
            lattice.ewald_eta(0, 1.0, np.eye(2), 3)
        with pytest.raises(ValueError):
            lattice.ewald_eta(0, 1.0, 1.0, 4)

    def test_reciprocal_singular(self):
        # treams raises ValueError (D28); treax returns NaN, with finite gradients
        assert np.all(np.isnan(lattice.reciprocal(np.ones((3, 3)))))
        grad = jax.grad(lambda a: jnp.sum(lattice.reciprocal(a) * 0 + 1))(
            jnp.ones((2, 2))
        )
        assert np.all(np.isfinite(grad))

    def test_eta_explicit(self):
        eta = jnp.array([0.0, 1.5, 0.0, 2 - 1j])
        k = jnp.array([1.0, 2.0, 30.0, 3.0])
        res = lattice.ewald_eta(eta, k, np.eye(2), 2)
        assert res.dtype == jnp.complex128
        assert_allclose_c(res[1::2], eta[1::2], rtol=0, atol=0)
        # the clamp |1/(k sqrt A)| >= 1/8 at k = 30, sqrt(2 pi) / (k sqrt A) at k = 1
        assert_allclose_c(res[::2], np.sqrt(2 * np.pi) * np.array([1, 0.125]))

    def test_eta_complex_k_keeps_phase(self):
        k = 20 * np.exp(0.3j)
        res = lattice.ewald_eta(0, k, 1.0, 1)
        assert_allclose_c(res, np.sqrt(2 * np.pi) * 0.125 * np.exp(-0.3j), rtol=1e-15)

    def test_eta_k_zero(self):
        # treams divides by zero; eta = 0 with k = 0 gives inf, explicit eta passes
        res = lattice.ewald_eta(jnp.array([0.0, 1.0]), 0.0, 1.0, 1)
        assert np.isinf(res[0]) and res[1] == 1
        grad = jax.grad(lambda k: lattice.ewald_eta(1.0, k, 1.0, 1))(0.0)
        assert grad == 0

    def test_zero_branch(self):
        # real eta: -1/(2 eta^2) lies on the branch cut, taken from below (imag -0.0)
        z = np.asarray(lattice.zero2d(np.array([1.0, -1.0])))
        assert_allclose_c(z.real, [-1.0, -1.0], rtol=1e-15)
        z1 = np.asarray(lattice.zero2d(np.array([1 + 0j])))
        np.testing.assert_array_equal(z1, np.asarray(lattice.zero2d(np.array([1.0]))))


# ------------------------------------------------------------- transformations


class TestTransformations:
    @pytest.mark.parametrize("d", [2, 3])
    def test_geometry(self, d):
        a = jnp.asarray(np.random.default_rng(3).normal(size=(4, d, d)))
        check_transformations(lattice.volume, (a,), k_axis_arg=0)
        check_transformations(lattice.reciprocal, (a,), k_axis_arg=0)

    @pytest.mark.parametrize("d", [1, 2, 3])
    def test_eta(self, d):
        # k spans both branches of the clamp (k sqrt A > 8 at the end)
        k = jnp.array([0.2, 1.0, 4.0, 20.0])
        a = jnp.asarray(1.3 if d == 1 else np.eye(d) + 0.1)
        fn = functools.partial(lattice.ewald_eta, 0.0, dim=d)
        check_transformations(fn, (k, a), k_axis_arg=0, vmap_argnums=0)

    # zero3d: same pattern, other incgamma order (incgamma has its own tests)
    @pytest.mark.parametrize(
        "name", ["zero2d", pytest.param("zero3d", marks=pytest.mark.slow)]
    )
    def test_zero(self, name):
        eta = jnp.array([0.4, 1.0, 2.5])  # complex eta: TestGolden.test_zero
        check_transformations(getattr(lattice, name), (eta,), k_axis_arg=0)


# ------------------------------------------------------------------------ oracle


@pytest.mark.oracle
class TestOracle:
    def test_geometry(self):
        la = pytest.importorskip("treams.lattice")
        rng = np.random.default_rng(11)
        for d in (2, 3):
            a = rng.normal(size=(8, d, d))
            assert_allclose_c(lattice.volume(a), la.volume(a), rtol=1e-15, atol=0)
            assert_allclose_c(lattice.reciprocal(a), la.reciprocal(a), rtol=1e-14)
        for d in (1, 2, 3):
            for n in range(8):
                np.testing.assert_array_equal(lattice.cube(d, n), la.cube(d, n))
                np.testing.assert_array_equal(lattice.cubeedge(d, n), la.cubeedge(d, n))
        for _ in range(10):
            b, rmax = rng.normal(size=(2, 2)), rng.uniform(0, 6)
            np.testing.assert_array_equal(
                lattice.diffr_orders_circle(b, rmax), la.diffr_orders_circle(b, rmax)
            )

    @pytest.mark.parametrize("k", [0.1, 1.0, 3.0, 30.0, 2 + 0.5j])
    def test_eta_via_sums(self, k):
        # treams' _check_eta is cdef: its sums with eta = 0 must equal the sums with
        # treax's eta
        la = pytest.importorskip("treams.lattice")
        a2 = np.array([[1.0, 0.2], [0.1, 1.3]])
        a3 = np.array([[1.0, 0.2, 0], [0.1, 1.3, 0], [0, 0.3, 0.9]])
        sums = {
            1: (1.3, lambda e: la.lsumsw1d(3, k, 0.1, 1.3, 0.2, e)),
            2: (a2, lambda e: la.lsumsw2d(3, 1, k, [0.1, 0.2], a2, [0.0, 0.0], e)),
            3: (a3, lambda e: la.lsumsw3d(3, 1, k, [0.1, 0.2, 0], a3, [0, 0, 0.0], e)),
        }
        for d, (a, fn) in sums.items():
            eta = complex(lattice.ewald_eta(0, k, a, d))
            assert_allclose_c(fn(eta), fn(0), rtol=1e-14, atol=0)
