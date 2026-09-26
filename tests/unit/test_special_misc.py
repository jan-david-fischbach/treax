"""Tests for treax.special._misc and _coord (bootstrap example kernels).

Pattern every kernel test should follow:
1. compare against golden data from treams (always runs, CI),
2. compare against live treams (marker `oracle`),
3. check jit / no-jit (treax.testing.jit_variants) and vmap; chex for shape asserts,
4. check the leading K batch axis broadcasts.
"""

import chex
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from treax import special
from treax.testing import assert_allclose_c, jit_variants, load_golden


class TestMinusonepow:
    @jit_variants
    def test_values(self, variant):
        f = variant(special.minusonepow)
        l = jnp.arange(-5, 6)  # noqa: E741
        np.testing.assert_array_equal(f(l), np.where(np.arange(-5, 6) % 2, -1, 1))


class TestCar2Sph:
    def test_golden(self):
        g = load_golden("coord")
        assert_allclose_c(special.car2sph(g["car"]), g["car2sph"])

    @pytest.mark.oracle
    def test_oracle(self, treams):
        r = np.random.default_rng(0).normal(size=(50, 3))
        assert_allclose_c(special.car2sph(r), treams.special.car2sph(r))

    def test_origin(self):
        assert_allclose_c(special.car2sph(np.zeros(3)), np.zeros(3))

    @jit_variants
    def test_batch_k_axis(self, variant):
        r = np.random.default_rng(1).normal(size=(4, 7, 3))  # (K, N, 3)
        out = variant(special.car2sph)(r)
        chex.assert_shape(out, (4, 7, 3))
        assert_allclose_c(out[2], special.car2sph(r[2]))

    def test_vmap_matches(self):
        r = np.random.default_rng(2).normal(size=(5, 3))
        assert_allclose_c(jax.vmap(special.car2sph)(r), special.car2sph(r))

    def test_roundtrip(self):
        r = np.random.default_rng(3).normal(size=(20, 3))
        assert_allclose_c(special.sph2car(special.car2sph(r)), r, atol=1e-15)

    def test_grad_finite(self):
        g = jax.grad(lambda r: special.car2sph(r)[0])(jnp.array([1.0, 2.0, 3.0]))
        assert_allclose_c(g, np.array([1.0, 2.0, 3.0]) / np.sqrt(14))
