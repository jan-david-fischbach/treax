"""Tests for the test harness itself (treax.testing)."""

import math

import jax
import jax.numpy as jnp
import mpmath
import numpy as np
import pytest
from hypothesis import given

from treax import special
from treax.testing import (
    assert_allclose_c,
    check_transformations,
    mp_reference,
)
from treax.testing import strategies as tst
from treax.testing._mpmath import mp_cache_key


class TestCheckTransformations:
    def test_elementwise_complex(self):
        z = np.array([0.5 + 0.1j, 1.0 - 2.0j, -3.0 + 0.5j])
        out = check_transformations(jnp.sin, (z,), k_axis_arg=0)
        assert_allclose_c(out, np.sin(z))

    def test_pytree_output_and_static_arg(self):
        def f(n, k):
            return {"a": jnp.exp(1j * n * k), "b": k**n}

        k = np.array([1.0, 2.0, 3.5])
        out = check_transformations(f, (3, k), static_argnums=0, k_axis_arg=1)
        assert_allclose_c(out["b"], k**3)

    def test_k_keepdims(self):
        def f(k):
            assert k.ndim == 1  # kernel requires a K axis
            return jnp.outer(k, jnp.arange(3.0))

        # vmap would hand the kernel a scalar k, so only the K loop applies
        check_transformations(
            f, (np.arange(1.0, 4.0),), k_axis_arg=0, k_keepdims=True, vmap=False
        )

    def test_integer_function_skips_grad(self):
        check_transformations(special.minusonepow, (np.arange(-4, 5),), k_axis_arg=0)

    def test_check_grads(self):
        z = np.array([0.3 + 0.2j, 1.1 - 0.4j])
        check_transformations(jnp.exp, (z,), check_grads_order=1)

    def test_detects_nonfinite_grad(self):
        with pytest.raises(AssertionError, match="non-finite gradient"):
            check_transformations(jnp.sqrt, (np.array([0.0, 1.0]),))

    def test_detects_k_crosstalk(self):
        def f(k):  # couples the batch entries: wrong for a K-axis kernel
            return k * jnp.sum(k)

        with pytest.raises(AssertionError, match="vmap"):
            check_transformations(f, (np.arange(1.0, 4.0),))
        with pytest.raises(AssertionError, match="K axis"):
            check_transformations(f, (np.arange(1.0, 4.0),), vmap=False, k_axis_arg=0)

    def test_detects_jit_difference(self):
        def f(x):
            if isinstance(x, jax.core.Tracer):
                return x + 1.0
            return x

        with pytest.raises(AssertionError, match="jit"):
            check_transformations(f, (np.ones(2),), vmap=False)

    def test_rejects_static_k_axis(self):
        with pytest.raises(ValueError, match="static"):
            check_transformations(
                jnp.sin, (np.ones(2),), static_argnums=0, k_axis_arg=0
            )


class TestMpReference:
    def test_values_broadcast(self):
        n = np.arange(3)[:, None]
        z = np.array([0.5 + 0.5j, 2.0 + 0j])
        out = mp_reference(mpmath.besselj, n, z, cache=False)
        assert out.shape == (3, 2)
        assert out.dtype == np.complex128
        assert_allclose_c(out[2, 1], complex(mpmath.besselj(2, 2.0)))

    def test_argument_types(self):
        seen = []

        def f(n, x, z):
            seen.append((type(n), type(x), type(z)))
            return x

        mp_reference(f, np.array([1]), np.array([0.5]), np.array([1j]), cache=False)
        assert seen == [(int, mpmath.mpf, mpmath.mpc)]

    def test_tuple_output(self):
        out = mp_reference(
            lambda x: (x, 2 * x), np.arange(4.0), name="pair", cache=False
        )
        assert out.shape == (4, 2)
        assert_allclose_c(out[:, 1], 2 * np.arange(4.0))

    def test_dps(self):
        # 1 + 1e-20 - 1 needs more than double precision
        def f(x):
            return (1 + x) - 1

        lo = mp_reference(f, np.array(1e-20), dps=15, cache=False)
        hi = mp_reference(f, np.array(1e-20), dps=30, cache=False)
        assert lo == 0
        assert_allclose_c(hi, 1e-20)

    def test_cache_roundtrip(self, tmp_path):
        z = np.linspace(0.1, 2, 5) + 0.3j
        out = mp_reference(mpmath.exp, z, cache_dir=tmp_path)
        files = list(tmp_path.glob("mp_*.npz"))
        assert len(files) == 1
        assert files[0].name.startswith("mp_exp_")

        def boom(z):
            raise RuntimeError("cache miss")

        # same name + inputs -> cache hit, mpmath is not called
        again = mp_reference(boom, z, name="exp", cache_dir=tmp_path)
        np.testing.assert_array_equal(again, out)
        # different inputs -> miss
        with pytest.raises(RuntimeError, match="cache miss"):
            mp_reference(boom, z + 1, name="exp", cache_dir=tmp_path)

    def test_cache_key_deterministic(self):
        a = np.array([1.0, 2.0])
        assert mp_cache_key("f", [a], 30) == mp_cache_key("f", [a.copy()], 30)
        assert mp_cache_key("f", [a], 30) != mp_cache_key("f", [a], 40)
        assert mp_cache_key("f", [a], 30) != mp_cache_key("g", [a], 30)
        assert mp_cache_key("f", [a], 30) != mp_cache_key("f", [a.astype(complex)], 30)
        # signed zeros are distinct inputs
        z0 = np.array([complex(-1, 0.0)])
        z1 = np.array([complex(-1, -0.0)])
        assert mp_cache_key("f", [z0], 30) != mp_cache_key("f", [z1], 30)

    def test_lambda_needs_name(self, tmp_path):
        with pytest.raises(ValueError, match="name"):
            mp_reference(lambda x: x, np.ones(2), cache_dir=tmp_path)

    def test_jax_matches_mpmath_sqrt_upper_side(self):
        # mpmath has no signed zero: -1 - 0j is evaluated on the upper side.
        z = np.array([-1 + 0j, -4 + 1e-30j, 2 + 3j])
        assert_allclose_c(jnp.sqrt(z), mp_reference(mpmath.sqrt, z, cache=False))


class TestStrategies:
    @given(tst.small_complex(max_abs=1e-3))
    def test_small(self, z):
        assert abs(z) <= 1e-3 * (1 + 1e-12)

    @given(tst.large_complex(min_abs=1e3, max_abs=1e5))
    def test_large(self, z):
        assert 1e3 * (1 - 1e-12) <= abs(z) <= 1e5 * (1 + 1e-12)

    @given(tst.near_negative_real_axis(max_imag=1e-10))
    def test_negative_axis(self, z):
        assert z.real < 0
        assert abs(z.imag) <= 1e-10

    @given(tst.near_real_k(max_imag=1e-6))
    def test_near_real_k(self, k):
        assert k.real > 0
        assert 0 <= k.imag <= 1e-6

    @given(tst.complex_arrays(tst.moderate_complex(), shape=(2, 3)))
    def test_arrays(self, z):
        assert z.shape == (2, 3)
        assert z.dtype == np.complex128

    @given(tst.k_axis(max_size=4))
    def test_k_axis(self, k):
        assert k.ndim == 1 and 1 <= k.shape[0] <= 4

    def test_signed_zeros_reachable(self):
        # both sides of the cut must be generated
        seen = set()

        @given(tst.near_negative_real_axis())
        def collect(z):
            if z.imag == 0:
                seen.add(math.copysign(1.0, z.imag))

        collect()
        assert seen == {1.0, -1.0}

    @given(tst.complex_arrays(tst.complex_args(), shape=(4,)))
    def test_exp_matches_mpmath(self, z):
        # example use: a JAX kernel against mpmath over all regions
        # avoid overflow and results near the denormal range (XLA flushes them)
        z = np.clip(z.real, -600, 600) + 1j * z.imag
        ref = mp_reference(mpmath.exp, z, cache=False, dps=20)
        assert_allclose_c(jnp.exp(z), ref, rtol=1e-12, atol=0)
