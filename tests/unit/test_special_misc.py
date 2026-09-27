"""Tests for treax.special._misc and _coord (bootstrap example kernels).

Pattern every kernel test should follow (see CONTRIBUTING.md, "Writing a kernel test"):
1. compare against golden data from treams (always runs, CI),
2. compare against live treams (marker `oracle`),
3. compare against mpmath (`treax.testing.mp_reference`) where treams/scipy are not
   accurate enough, and on hypothesis-generated edge inputs
   (`treax.testing.strategies`),
4. edge cases (zeros, poles, branch cuts with ±0j),
5. transformations: jit / no-jit, vmap, leading K axis, finite gradients
   (`treax.testing.check_transformations`); chex for shape asserts.
"""

import chex
import jax
import jax.numpy as jnp
import mpmath
import numpy as np
import pytest

from treax import special
from treax.testing import (
    assert_allclose_c,
    check_transformations,
    jit_variants,
    load_golden,
    mp_reference,
)


def car2sph_mp(x, y, z):
    """High-precision reference for car2sph (inputs are mpf)."""
    rho = mpmath.hypot(x, y)
    return mpmath.hypot(rho, z), mpmath.atan2(rho, z), mpmath.atan2(y, x)


class TestMinusonepow:
    @jit_variants
    def test_values(self, variant):
        f = variant(special.minusonepow)
        l = jnp.arange(-5, 6)  # noqa: E741
        np.testing.assert_array_equal(f(l), np.where(np.arange(-5, 6) % 2, -1, 1))

    def test_transformations(self):
        # integer output: grad check is skipped automatically
        check_transformations(special.minusonepow, (np.arange(-5, 6),), k_axis_arg=0)


class TestCar2Sph:
    def test_golden(self):
        g = load_golden("coord")
        assert_allclose_c(special.car2sph(g["car"]), g["car2sph"])

    @pytest.mark.oracle
    def test_oracle(self, treams):
        r = np.random.default_rng(0).normal(size=(50, 3))
        assert_allclose_c(special.car2sph(r), treams.special.car2sph(r))

    def test_mpmath(self):
        r = np.random.default_rng(4).normal(size=(16, 3))
        ref = mp_reference(car2sph_mp, r[:, 0], r[:, 1], r[:, 2]).real
        assert_allclose_c(special.car2sph(r), ref)

    def test_origin(self):
        assert_allclose_c(special.car2sph(np.zeros(3)), np.zeros(3))

    def test_transformations(self):
        r = np.random.default_rng(1).normal(size=(4, 7, 3))  # (K, N, 3), smooth
        out = check_transformations(special.car2sph, (r,), k_axis_arg=0)
        chex.assert_shape(out, (4, 7, 3))

    def test_roundtrip(self):
        r = np.random.default_rng(3).normal(size=(20, 3))
        assert_allclose_c(special.sph2car(special.car2sph(r)), r, atol=1e-15)

    def test_grad_value(self):
        g = jax.grad(lambda r: special.car2sph(r)[0])(jnp.array([1.0, 2.0, 3.0]))
        assert_allclose_c(g, np.array([1.0, 2.0, 3.0]) / np.sqrt(14))


class TestSph2Car:
    def test_transformations(self):
        rng = np.random.default_rng(5)
        r = np.stack(
            [rng.uniform(0.1, 2, 6), rng.uniform(0, np.pi, 6), rng.normal(size=6)], -1
        )
        check_transformations(special.sph2car, (r,), k_axis_arg=0, check_grads_order=1)


class TestSafeWhere:
    @jit_variants
    def test_values(self, variant):
        x = jnp.array([-1.0, 0.0, 2.0])
        out = variant(lambda x: special.safe_where(x != 0, lambda y: 1 / y, x, 0.0))(x)
        np.testing.assert_array_equal(out, [-1.0, 0.0, 0.5])

    def test_grad_finite_at_masked_point(self):
        def f(x):
            return special.safe_where(x > 0, jnp.log, x, 0.0)

        g = jax.vmap(jax.grad(f))(jnp.array([0.0, -1.0, 2.0]))
        np.testing.assert_array_equal(g, [0.0, 0.0, 0.5])
        # the single-where version is NaN at x = 0: this is what the helper prevents
        naive = jax.grad(lambda x: jnp.where(x > 0, jnp.log(x), 0.0))(0.0)
        assert np.isnan(naive)

    def test_complex_multiple_args(self):
        z = jnp.array([0j, 1 + 1j])
        w = jnp.array([2.0 + 0j, 0.5j])
        out = special.safe_where(
            z != 0, lambda a, b: b / a, (z, w), jnp.nan + 0j, safe_x=(1.0, 0.0)
        )
        assert np.isnan(out[0])
        assert_allclose_c(out[1], 0.5j / (1 + 1j))
        assert out.dtype == jnp.complex128

    def test_preserves_signed_zero(self):
        z = jnp.array([complex(-1.0, -0.0)])
        out = special.safe_where(z != 0, lambda y: y, z, 0j)
        assert np.signbit(np.imag(out[0]))

    def test_mismatched_safe_x(self):
        with pytest.raises(ValueError, match="safe values"):
            special.safe_where(True, lambda a, b: a, (1.0, 2.0), 0.0, safe_x=(1.0,))

    @jit_variants
    def test_batch_k_axis(self, variant):
        x = np.random.default_rng(4).normal(size=(3, 5))  # (K, N)
        out = variant(lambda x: special.safe_where(x > 0, jnp.sqrt, x, 0.0))(x)
        chex.assert_shape(out, (3, 5))
        assert_allclose_c(out, np.where(x > 0, np.sqrt(np.abs(x)), 0.0))


class TestSafeDiv:
    @jit_variants
    def test_values(self, variant):
        out = variant(special.safe_div)(jnp.array([1.0, 2.0]), jnp.array([0.0, 4.0]))
        np.testing.assert_array_equal(out, [0.0, 0.5])

    def test_complex_fallback(self):
        out = special.safe_div(1j, jnp.array([0j, 2j]), fallback=jnp.nan)
        assert np.isnan(out[0])
        assert_allclose_c(out[1], 0.5)

    def test_grad_finite(self):
        g = jax.grad(lambda b: special.safe_div(1.0, b))(0.0)
        assert g == 0.0
        g = jax.grad(lambda a: special.safe_div(a, 0.0))(1.0)
        assert g == 0.0
