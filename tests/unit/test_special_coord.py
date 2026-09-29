"""Tests for treax.special._coord (coordinate and vector-basis transforms, #29).

References: treams golden data (``coord``), live treams (oracle), round trips, and
treams' own unit tests (tests/unit/test_special.py:1060-1333, TestCar2Cyl ...
TestVCarPol). ``car2sph`` has further tests in test_special_misc.py.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from treax import special
from treax.testing import (
    assert_allclose_c,
    check_transformations,
    jit_variants,
    load_golden,
)

EPSSQ = 4e-16  # treams' test tolerance (sum of absolute errors)

POINT = ["car2cyl", "car2sph", "cyl2car", "cyl2sph", "sph2car", "sph2cyl"]
VECTOR = ["vcar2cyl", "vcar2sph", "vcyl2car", "vcyl2sph", "vsph2car", "vsph2cyl"]


def _positions(g):
    return {
        "car": g["car"],
        "cyl": g["car2cyl"],
        "sph": g["car2sph"],
        "pol": g["car2pol"],
    }


# ---------------------------------------------------------- treams' own unit tests


class TestTreamsUnit:
    def test_points_exact(self):
        # the np.array_equal cases of test_special.py
        eq = np.testing.assert_array_equal
        eq(special.car2cyl(np.array([0.0, 0, 0])), [0, 0, 0])
        eq(special.cyl2car(np.array([0.0, 1, 0])), [0, 0, 0])
        eq(special.cyl2sph(np.array([0.0, 1, 0])), [0, 0, 1])
        eq(special.sph2car(np.array([0.0, 1, 2])), [0, 0, 0])
        eq(special.sph2cyl(np.array([0.0, 0, 1])), [0, 1, 0])
        eq(special.car2pol(np.array([0.0, 0])), [0, 0])
        eq(special.car2pol(np.array([3.0, -4])), [5, -0.9272952180016122])
        eq(special.pol2car(np.array([0.0, 1])), [0, 0])

    def test_points_values(self):
        def close(a, b):
            assert np.sum(np.abs(np.asarray(a) - np.asarray(b))) < EPSSQ * 10

        close(special.car2cyl(np.array([3.0, -4, 1])), [5, -0.9272952180016122, 1])
        close(special.cyl2car(np.array([5, -0.9272952180016122, 1])), [3, -4, 1])
        close(
            special.cyl2sph(np.array([3.0, -4, 1])),
            [np.sqrt(10), np.arctan2(3, 1), -4],
        )
        close(
            special.sph2car(
                np.array([np.sqrt(26), np.arctan2(5, 1), -0.9272952180016122])
            ),
            [3, -4, 1],
        )
        close(
            special.sph2cyl(np.array([np.sqrt(10), np.arctan2(3, 1), -4])), [3, -4, 1]
        )
        close(special.pol2car(np.array([5, -0.9272952180016122])), [3, -4])

    @pytest.mark.parametrize(
        "fn,v,r,expected",
        [
            ("vcar2cyl", [0, 0, 0j], [0, 0, 0], [0, 0, 0]),
            ("vcar2cyl", [1, 0, 0], [0, 0, 0], [1, 0, 0]),
            ("vcyl2car", [0, 0, 0], [0, 0, 0], [0, 0, 0]),
            ("vcyl2car", [1, 0, 0], [0, 0, 0], [1, 0, 0]),
            ("vcar2sph", [0, 0, 0], [0, 0, 0], [0, 0, 0]),
            ("vcar2sph", [1, 0, 0], [0, 0, 0], [0, 1, 0]),
            ("vsph2car", [0, 0, 0], [0, 0, 0], [0, 0, 0]),
            ("vsph2car", [0, 1, 0], [0, 0, 0], [1, 0, 0]),
            ("vcyl2sph", [0, 0, 0], [0, 0, 0], [0, 0, 0]),
            ("vcyl2sph", [1, 0, 0], [0, 0, 0], [0, 1, 0]),
            ("vsph2cyl", [0, 0, 0], [0, 0, 0], [0, 0, 0]),
            ("vsph2cyl", [0, 1, 0], [0, 0, 0], [1, 0, 0]),
            ("vcar2pol", [0, 0], [0, 0], [0, 0]),
            ("vcar2pol", [1, 0], [0, 0], [1, 0]),
            ("vpol2car", [0, 0], [0, 0], [0, 0]),
            ("vpol2car", [1, 0], [0, 0], [1, 0]),
        ],
    )
    def test_vectors_exact(self, fn, v, r, expected):
        out = getattr(special, fn)(
            np.asarray(v, dtype=float if fn != "vcar2cyl" else complex),
            np.asarray(r, dtype=float),
        )
        np.testing.assert_array_equal(out, expected)

    @pytest.mark.parametrize(
        "fwd,back,to_pos",
        [
            ("vcar2cyl", "vcyl2car", "car2cyl"),
            ("vcar2sph", "vsph2car", "car2sph"),
            ("vcyl2sph", "vsph2cyl", "cyl2sph"),
        ],
    )
    def test_vector_round_trip(self, fwd, back, to_pos):
        pos = np.array([3.0, -4, 1])
        vec = np.array([1.0, 2, 3])
        v2 = getattr(special, fwd)(vec, pos)
        out = getattr(special, back)(v2, getattr(special, to_pos)(pos))
        assert np.sum(np.abs(np.asarray(out) - vec)) < EPSSQ * 20

    def test_vector_round_trip_pol(self):
        pos = np.array([3.0, -4])
        vec = np.array([1.0, 2])
        out = special.vpol2car(special.vcar2pol(vec, pos), special.car2pol(pos))
        assert np.sum(np.abs(np.asarray(out) - vec)) < EPSSQ * 20


# ------------------------------------------------------------------------ golden


class TestGolden:
    @pytest.mark.parametrize("name", POINT + ["car2pol", "pol2car"])
    def test_points(self, name):
        g = load_golden("coord")
        pos = _positions(g)
        src = pos["pol"] if name == "pol2car" else pos[name[:3]]
        if name == "car2pol":
            src = g["car"][:, :2]
        assert_allclose_c(getattr(special, name)(src), g[name], rtol=1e-15, atol=1e-15)

    @pytest.mark.parametrize("name", VECTOR)
    @pytest.mark.parametrize("tag", ["", "_real"])
    def test_vectors(self, name, tag):
        g = load_golden("coord")
        pos = _positions(g)[name[1:4]]
        vec = g["vec" + tag]
        out = getattr(special, name)(vec, pos)
        assert out.dtype == (jnp.float64 if tag else jnp.complex128)
        assert_allclose_c(out, g[name + tag], rtol=1e-14, atol=1e-15)

    def test_vectors_pol(self):
        g = load_golden("coord")
        out = special.vcar2pol(g["vec"][:, :2], g["car"][:, :2])
        assert_allclose_c(out, g["vcar2pol"], rtol=1e-14, atol=1e-15)
        out = special.vpol2car(g["vec"][:, :2], g["car2pol"])
        assert_allclose_c(out, g["vpol2car"], rtol=1e-14, atol=1e-15)


@pytest.mark.oracle
def test_oracle_random():
    treams_special = pytest.importorskip("treams.special")
    rng = np.random.default_rng(29)
    car = rng.normal(size=(50, 3)) * 3
    vec = rng.normal(size=(50, 3)) + 1j * rng.normal(size=(50, 3))
    pos = {"car": car, "cyl": np.asarray(special.car2cyl(car)),
           "sph": np.asarray(special.car2sph(car))}  # fmt: skip
    for name in POINT:
        src = pos[name[:3]]
        ref = getattr(treams_special, name)(src)
        assert_allclose_c(getattr(special, name)(src), ref, rtol=1e-15, atol=1e-15)
    for name in VECTOR:
        p = pos[name[1:4]]
        ref = getattr(treams_special, name)(vec, p)
        assert_allclose_c(getattr(special, name)(vec, p), ref, rtol=1e-14, atol=1e-15)


# --------------------------------------------------------------- round trips


class TestRoundTrips:
    def test_points(self):
        car = np.random.default_rng(3).normal(size=(40, 3))
        for a, b in [("car2cyl", "cyl2car"), ("car2sph", "sph2car")]:
            back = getattr(special, b)(getattr(special, a)(car))
            assert_allclose_c(back, car, rtol=0, atol=1e-14)
        cyl = special.car2cyl(car)
        assert_allclose_c(
            special.sph2cyl(special.cyl2sph(cyl)), cyl, rtol=0, atol=1e-14
        )
        pol = special.car2pol(car[:, :2])
        assert_allclose_c(special.pol2car(pol), car[:, :2], rtol=0, atol=1e-14)

    def test_vectors_complex(self):
        rng = np.random.default_rng(4)
        car = rng.normal(size=(40, 3))
        vec = rng.normal(size=(40, 3)) + 1j * rng.normal(size=(40, 3))
        cyl, sph = special.car2cyl(car), special.car2sph(car)
        v = special.vsph2car(special.vcar2sph(vec, car), sph)
        assert_allclose_c(v, vec, rtol=0, atol=1e-14)
        v = special.vcyl2car(special.vcar2cyl(vec, car), cyl)
        assert_allclose_c(v, vec, rtol=0, atol=1e-14)
        v = special.vsph2cyl(special.vcyl2sph(vec, cyl), sph)
        assert_allclose_c(v, vec, rtol=0, atol=1e-14)
        # the norm is invariant
        n = np.linalg.norm(np.asarray(special.vcar2sph(vec, car)), axis=-1)
        assert_allclose_c(n, np.linalg.norm(vec, axis=-1), rtol=1e-14, atol=0)


# ------------------------------------------------------------ transformations


class TestTransformations:
    @jit_variants
    def test_jit(self, variant):
        g = load_golden("coord")
        out = variant(special.vcar2sph)(g["vec"], g["car"])
        assert_allclose_c(out, g["vcar2sph"], rtol=1e-14, atol=1e-15)

    def test_broadcast_k_axis(self):
        # one position set, K vectors (leading K axis); positions broadcast
        rng = np.random.default_rng(5)
        car = rng.normal(size=(7, 3))
        vec = rng.normal(size=(4, 7, 3))
        out = special.vcar2cyl(vec, car)
        assert out.shape == (4, 7, 3)
        for i in range(4):
            assert_allclose_c(out[i], special.vcar2cyl(vec[i], car), rtol=0, atol=0)

    @pytest.mark.parametrize("name", VECTOR)
    def test_transformations(self, name):
        rng = np.random.default_rng(6)
        vec = jnp.asarray(rng.normal(size=(3, 5, 3)))
        pos = jnp.asarray(rng.uniform(0.5, 2.0, size=(5, 3)))
        check_transformations(
            getattr(special, name),
            (vec, pos),
            k_axis_arg=0,
            vmap_argnums=0,
            grad_argnums=(0, 1),
        )

    @pytest.mark.parametrize("name", POINT)
    def test_point_grads(self, name):
        pos = jnp.asarray(np.random.default_rng(7).uniform(0.5, 2.0, size=(4, 5, 3)))
        check_transformations(getattr(special, name), (pos,), k_axis_arg=0)

    def test_grad_value(self):
        # d rho / d x = x / rho
        g = jax.grad(lambda r: special.car2cyl(r)[0])(jnp.array([3.0, -4.0, 1.0]))
        assert_allclose_c(g, [0.6, -0.8, 0.0], rtol=1e-15, atol=0)
