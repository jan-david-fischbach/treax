"""Tests for treax.special.exp1 (issue #20, [2.3]).

treams computes E1 through scipy (``incgamma(0, z)``, treams/special/_integrals.pyx:45).
scipy's complex ``exp1`` (specfun ``E1Z``) loses up to 1.3e-12 near ``|z| = 5``
(D14 in docs/treams_discrepancies.md), so the comparisons with treams use
``RTOL_TREAMS`` and the mpmath comparisons use the issue target ``RTOL_MP``.
"""

import chex
import jax
import jax.numpy as jnp
import mpmath
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from treax import special
from treax.testing import (
    assert_allclose_c,
    check_transformations,
    jit_variants,
    load_golden,
    mp_reference,
    tol,
)
from treax.testing import strategies as tst

# Issue target against mpmath; the implementation reaches 1.2e-14 (module docstring).
RTOL_MP = 1e-13
# Loosened beyond tol("special") = 1e-12 because treams (scipy E1Z) itself is only
# accurate to ~1.3e-12 near |z| = 5 (D14). treams' own test uses rtol 1e-10 for exp1
# (tests/unit/test_special.py:39).
RTOL_TREAMS = 5e-12


def e1_mp(z):
    """mpmath reference (mpc input, upper side of the cut for Im z = 0)."""
    return mpmath.e1(z)


def mp_e1(z, **kwargs):
    """mpmath E1 honouring the sign of a zero imaginary part via E1(z*) = E1(z)*.

    mpmath has no signed zero, so points on the lower side (Im z < 0 or -0.0) are
    evaluated at the conjugate and conjugated back.
    """
    z = np.asarray(z, dtype=complex)
    lower = np.signbit(z.imag)
    ref = mp_reference(e1_mp, np.where(lower, np.conj(z), z), **kwargs)
    return np.where(lower, np.conj(ref), ref)


def _fixed_points():
    """Random points in all quadrants plus the region boundaries of the algorithm."""
    rng = np.random.default_rng(2003)
    n = 300
    z = np.exp(rng.uniform(np.log(1e-4), np.log(600), n)) * np.exp(
        1j * rng.uniform(-np.pi, np.pi, n)
    )
    th = np.linspace(-np.pi, np.pi, 25)[1:-1]
    # |z| = 2 (series/CF), |z| = 40 (asymptotic), |z| + Re z = 4 (series wedge)
    rings = np.concatenate([r * np.exp(1j * th) for r in (1.999, 2.001, 39.99, 40.0)])
    xs = -np.array([3.0, 10.0, 20.0, 39.0])
    ys = np.sqrt(8 * -xs + 16)  # on |z| + x = 4
    wedge = np.concatenate([xs + 1j * ys * f for f in (0.999, 1.001, -0.999, -1.001)])
    near_cut = -np.geomspace(1e-2, 500, 30) + 1j * np.geomspace(1e-14, 1e-1, 30)
    return np.concatenate([z, rings, wedge, near_cut, np.conj(near_cut)])


class TestExp1:
    def test_golden(self):
        g = load_golden("exp1")
        assert_allclose_c(special.exp1(g["z"]), g["exp1_z"], rtol=RTOL_TREAMS)
        assert_allclose_c(special.exp1(g["x"]), g["exp1_x"], **tol("special.expint"))

    @pytest.mark.oracle
    def test_oracle(self, treams):
        rng = np.random.default_rng(7)
        z = np.exp(rng.uniform(-8, 6, 500)) * np.exp(
            1j * rng.uniform(-np.pi, np.pi, 500)
        )
        edges = np.array([0j, 2 + 4j, -3 + 0j, complex(-3, -0.0), -800 + 0j, 1e5j])
        z = np.concatenate([z, edges])
        with np.errstate(invalid="ignore", over="ignore"):
            ref = treams.special.incgamma(0, z)
        assert_allclose_c(special.exp1(z), ref, rtol=RTOL_TREAMS)
        x = np.concatenate([np.exp(rng.uniform(-8, 6.5, 100)), [0.0, -1.0, np.inf]])
        with np.errstate(invalid="ignore"):
            ref = treams.special.incgamma(0, x)
        assert_allclose_c(special.exp1(x), ref, **tol("special.expint"))

    def test_mpmath(self):
        z = _fixed_points()
        assert_allclose_c(special.exp1(z), mp_e1(z), rtol=RTOL_MP)

    def test_mpmath_real(self):
        x = np.geomspace(1e-5, 700, 60)
        ref = mp_reference(e1_mp, x).real
        assert_allclose_c(special.exp1(x), ref, rtol=RTOL_MP)

    @given(
        tst.complex_arrays(
            st.one_of(
                tst.moderate_complex(),
                tst.small_complex(allow_zero=False),
                tst.large_complex(max_abs=700),
                tst.near_negative_real_axis(max_abs=700),
            ),
            shape=(4,),
        )
    )
    @pytest.mark.slow  # mpmath per example; fixed mpmath grids run by default
    def test_hypothesis_mpmath(self, z):
        assert_allclose_c(special.exp1(z), mp_e1(z, cache=False), rtol=RTOL_MP)

    def test_treams_spot_values(self):
        # treams tests/unit/test_special.py:21-34 (incgamma n = 0 is E1)
        assert_allclose_c(
            special.exp1(2 + 4j), 0.006575211740583065 + 0.02614382370007995j
        )
        # test_special.py:23-24, zero_negreal(_branch): -Ei(3) -/+ i pi
        ei3 = 9.933832570625416
        assert_allclose_c(special.exp1(-3 + 0j), -ei3 - 1j * np.pi)
        assert_allclose_c(special.exp1(complex(-3, -0.0)), -ei3 + 1j * np.pi)

    @pytest.mark.parametrize("x", [0.5, 3.0, 20.0, 39.9, 45.0, 300.0])
    def test_branch_cut_signed_zero(self, x):
        up = special.exp1(complex(-x, 0.0))
        lo = special.exp1(complex(-x, -0.0))
        np.testing.assert_allclose(np.imag(up), -np.pi, rtol=1e-15)
        np.testing.assert_allclose(np.imag(lo), np.pi, rtol=1e-15)
        assert np.real(up) == np.real(lo)
        # continuous from each side
        assert_allclose_c(special.exp1(complex(-x, 1e-300)), up, rtol=1e-15)
        assert_allclose_c(special.exp1(complex(-x, -1e-300)), lo, rtol=1e-15)

    def test_conjugate_symmetry(self):
        z = _fixed_points()
        assert_allclose_c(special.exp1(np.conj(z)), np.conj(special.exp1(z)), rtol=0)

    def test_pole_and_nonfinite(self):
        out = special.exp1(np.array([0j, complex(-0.0, 0.0), complex(0.0, -0.0)]))
        assert np.all(np.isposinf(out.real)) and np.all(out.imag == 0)
        assert special.exp1(0.0) == np.inf
        bad = np.array([complex(np.inf, 0), complex(-np.inf, 0), complex(0, np.inf)])
        bad = np.concatenate([bad, [complex(np.nan, 0), complex(0, np.nan)]])
        out = special.exp1(bad)
        assert np.all(np.isnan(out.real)) and np.all(np.isnan(out.imag))

    def test_real_special_values(self):
        # scipy's real exp1: NaN for x < 0, 0 at +inf, inf at 0
        out = special.exp1(np.array([-3.0, -0.0, np.inf, -np.inf, np.nan, 800.0]))
        np.testing.assert_array_equal(out, [np.nan, np.inf, 0.0, np.nan, np.nan, 0.0])

    def test_overflow(self):
        # E1 ~ exp(-z) / z overflows for Re z < -709; treams returns NaN + NaN j (D15)
        out = special.exp1(np.array([-800 + 0j, -1e5 + 1j, -750 - 300j]))
        assert np.all(np.isnan(out.real)) and np.all(np.isnan(out.imag))
        assert np.isfinite(special.exp1(-705 + 0j))

    def test_underflow(self):
        out = special.exp1(np.array([800 + 0j, 1e300 + 1e300j]))
        np.testing.assert_array_equal(out, [0j, 0j])

    def test_real_equals_complex(self):
        x = np.geomspace(1e-4, 700, 50)
        assert_allclose_c(special.exp1(x), special.exp1(x + 0j).real, rtol=0)

    def test_dtypes(self):
        assert special.exp1(1).dtype == jnp.float64
        assert special.exp1(np.arange(1, 4)).dtype == jnp.float64
        assert special.exp1(1.0).dtype == jnp.float64
        assert special.exp1(1j).dtype == jnp.complex128

    @jit_variants
    def test_variants(self, variant):
        z = _fixed_points()
        assert_allclose_c(variant(special.exp1)(z), mp_e1(z), rtol=RTOL_MP)
        x = np.geomspace(1e-5, 700, 60)
        assert_allclose_c(variant(special.exp1)(x), special.exp1(x), rtol=0)

    def test_transformations(self):
        rng = np.random.default_rng(3)
        # (K, N), smooth: away from the pole and the cut
        z = rng.uniform(0.2, 60, (4, 9)) * np.exp(1j * rng.uniform(-2.5, 2.5, (4, 9)))
        out = check_transformations(
            special.exp1, (z,), k_axis_arg=0, check_grads_order=1
        )
        chex.assert_shape(out, (4, 9))
        x = rng.uniform(0.1, 30, (3, 5))
        # order 2: test_special_gradients.py (exp1_real)
        check_transformations(special.exp1, (x,), k_axis_arg=0, check_grads_order=1)

    def test_derivative(self):
        z = _fixed_points()
        z = z[np.abs(z) < 600]
        _, dz = jax.jvp(special.exp1, (jnp.asarray(z),), (jnp.ones_like(z),))
        assert_allclose_c(dz, -np.exp(-z) / z, rtol=1e-14)
        g = jax.grad(special.exp1)(1.5)
        np.testing.assert_allclose(g, -np.exp(-1.5) / 1.5, rtol=1e-15)
        # holomorphic: d/dz from jacfwd on (Re, Im) satisfies Cauchy-Riemann
        z0 = jnp.asarray(2.0 - 3.0j)
        fd = (special.exp1(z0 + 1e-6) - special.exp1(z0 - 1e-6)) / 2e-6
        assert_allclose_c(jax.jvp(special.exp1, (z0,), (1.0 + 0j,))[1], fd, rtol=1e-8)

    def test_grad_near_cut_finite(self):
        # every branch sees only its own region (double where): finite gradients
        # also where other branches would be singular
        z = jnp.array([-3 + 1e-12j, -45 - 1e-12j, 1e-8 + 0j, 2.0 + 0j, 40.0 + 0j])
        g = jax.grad(lambda z: jnp.sum(special.exp1(z).real))(z)
        assert np.all(np.isfinite(g))
