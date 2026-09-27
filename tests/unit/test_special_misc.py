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
