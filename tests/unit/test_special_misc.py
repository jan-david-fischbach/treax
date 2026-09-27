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

import cmath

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


def _assert_same_zeros_and_specials(actual, desired):
    """Signed zeros, infinities and NaNs of real and imaginary parts coincide."""
    a = np.asarray(actual)
    d = np.asarray(desired)
    for pa, pd in [(a.real, d.real), (a.imag, d.imag)]:
        np.testing.assert_array_equal(np.isnan(pa), np.isnan(pd))
        special_ = (pd == 0) | np.isinf(pd)
        np.testing.assert_array_equal(pa[special_], pd[special_])
        np.testing.assert_array_equal(
            np.signbit(pa[special_]), np.signbit(pd[special_])
        )


class TestIpow:
    def test_golden(self):
        g = load_golden("misc")
        out = special.ipow(g["ipow_base"], g["ipow_exp"])
        assert out.dtype == jnp.int64
        np.testing.assert_array_equal(out, g["ipow"])  # includes int64 wrap-around

    @jit_variants
    def test_values(self, variant):
        base = np.arange(-4, 5)[:, None]
        exp = np.arange(0, 8)[None, :]
        out = variant(special.ipow)(base, exp)
        chex.assert_shape(out, (9, 8))
        np.testing.assert_array_equal(out, base**exp)

    def test_zero_to_zero(self):
        assert special.ipow(0, 0) == 1  # like the treams loop (res = 1)

    def test_negative_exponent_concrete_raises(self):
        # treams: ValueError("negative exponent") (_misc.pyx:89-90)
        with pytest.raises(ValueError, match="negative exponent"):
            special.ipow(2, -1)
        with pytest.raises(ValueError, match="negative exponent"):
            special.ipow(np.array([2, 3]), jnp.array([1, -2]))

    def test_negative_exponent_traced_is_zero(self):
        # traced invalid input cannot raise (ADR-004); integers have no NaN
        out = jax.jit(special.ipow)(jnp.array([2, 3]), jnp.array([3, -1]))
        np.testing.assert_array_equal(out, [8, 0])

    def test_transformations(self):
        base = np.arange(1, 7).reshape(3, 2)  # (K, N)
        exp = np.array([0, 5])  # (N,), broadcast over K
        check_transformations(special.ipow, (base, exp), k_axis_arg=0, vmap_argnums=0)


def factorial_ratio_sqrt_mp(a, b):
    return mpmath.sqrt(mpmath.factorial(a) / mpmath.factorial(b))


class TestFactorialRatioSqrt:
    def test_golden(self):
        # reference: treams' exp(0.5 * (lgamma(a + 1) - lgamma(b + 1))) with libc lgamma
        g = load_golden("misc")
        a, b = g["fr_a"], g["fr_b"]
        out = special.factorial_ratio_sqrt(a, b)
        small = (np.maximum(a, b) <= 40) & (np.minimum(a, b) >= 0)
        assert_allclose_c(out[small], g["factorial_ratio_sqrt"][small])
        # up to order 200 both treams and treax lose eps * lgamma(201) ~ 2e-13
        assert_allclose_c(out, g["factorial_ratio_sqrt"], rtol=1e-12, atol=0.0)

    def test_mpmath(self):
        a, b = (
            x.ravel() for x in np.meshgrid(np.arange(0, 61, 3), np.arange(0, 61, 4))
        )
        ref = mp_reference(factorial_ratio_sqrt_mp, a, b).real
        assert_allclose_c(special.factorial_ratio_sqrt(a, b), ref)

    @pytest.mark.oracle
    @pytest.mark.filterwarnings("ignore:.*sph_harm.*:DeprecationWarning")  # D9
    def test_oracle(self, treams):
        # csph_harm (_waves.pyx:66-75) normalises with this factor for a = l - m,
        # b = l + m; at theta = pi / 2, phi = 0, m = +-l the rest is closed form.
        l = np.arange(0, 16)  # noqa: E741
        for sign in (1, -1):
            m = sign * l
            ref = treams.special.sph_harm(m, l, 0.0, np.pi / 2)
            dfact = np.array([np.prod(np.arange(2 * n - 1, 0, -2.0)) for n in l])
            # P_l^l(0) = (-1)^l (2l-1)!!, P_l^-l = (-1)^l (l-l)!/(l+l)! P_l^l
            p = special.minusonepow(l) * dfact
            if sign < 0:
                p = (
                    special.minusonepow(l)
                    * p
                    * special.factorial_ratio_sqrt(0, 2 * l) ** 2
                )
            norm = np.sqrt((2 * l + 1) / (4 * np.pi))
            out = norm * special.factorial_ratio_sqrt(l - m, l + m) * p
            assert_allclose_c(out, ref)

    def test_poles(self):
        # libc lgamma is +inf at the poles: inf / 0 / nan like treams' formula
        out = special.factorial_ratio_sqrt(np.array([-1, 2, -3]), np.array([2, -1, -2]))
        np.testing.assert_array_equal(out, [np.inf, 0.0, np.nan])

    def test_dtype(self):
        assert special.factorial_ratio_sqrt(3, 1).dtype == jnp.float64
        assert special.factorial_ratio_sqrt(
            np.float32(3), np.float32(1)
        ).dtype == jnp.result_type(np.float32(3), 1.0)

    def test_transformations(self):
        rng = np.random.default_rng(7)
        a = rng.uniform(0.2, 12, (3, 5))  # real arguments: Gamma(a + 1), smooth
        b = rng.uniform(0.2, 12, 5)  # (N,), broadcast over K
        out = check_transformations(
            special.factorial_ratio_sqrt,
            (a, b),
            k_axis_arg=0,
            vmap_argnums=0,
            check_grads_order=1,
        )
        chex.assert_shape(out, (3, 5))

    def test_grad_value(self):
        # d/da sqrt(Gamma(a+1)/Gamma(b+1)) = 0.5 * digamma(a + 1) * value
        g = jax.grad(special.factorial_ratio_sqrt)(2.5, 1.0)
        v = special.factorial_ratio_sqrt(2.5, 1.0)
        assert_allclose_c(g, 0.5 * jax.scipy.special.digamma(3.5) * v)


class TestCsqrt:
    def test_golden(self):
        # reference: C csqrt through numpy.sqrt (glibc), what treams calls
        g = load_golden("misc")
        out = special.csqrt(g["csqrt_z"])
        assert out.dtype == jnp.complex128
        # glibc is correctly rounded; treax is within 2 ulp (4.4e-16 relative)
        assert_allclose_c(out, g["csqrt"], rtol=5e-16, atol=0.0)
        _assert_same_zeros_and_specials(out, g["csqrt"])

    @jit_variants
    def test_branch_cut_signed_zero(self, variant):
        f = variant(special.csqrt)
        z = np.array([complex(-4.0, 0.0), complex(-4.0, -0.0), complex(4, -0.0)])
        out = f(z)
        _assert_same_zeros_and_specials(out, [2j, complex(0, -2), complex(2, -0.0)])
        assert_allclose_c(out, [2j, -2j, 2])
        # jnp.sqrt drops the sign of the zero: this is why csqrt exists
        assert np.imag(jnp.sqrt(jnp.asarray(z[1]))) > 0

    def test_matches_cmath(self):
        # cmath.sqrt is an independent C99 implementation (1 ulp from glibc)
        rng = np.random.default_rng(3)
        z = rng.normal(size=64) + 1j * rng.normal(size=64)
        z[:4] = [complex(-2, 0.0), complex(-2, -0.0), complex(0.0, -0.0), -1e300 - 0j]
        ref = np.array([cmath.sqrt(v) for v in z])
        out = special.csqrt(z)
        assert_allclose_c(out, ref, rtol=5e-16, atol=0.0)
        _assert_same_zeros_and_specials(out, ref)

    def test_real_input_promoted(self):
        out = special.csqrt(np.array([-4.0, 9.0, -0.0]))
        assert out.dtype == jnp.complex128
        _assert_same_zeros_and_specials(out, [2j, 3 + 0j, 0j])
        assert_allclose_c(out, [2j, 3, 0])

    def test_conjugate_symmetry(self):
        z = jnp.asarray(np.random.default_rng(5).normal(size=(20, 2)) @ [1, 1j])
        assert_allclose_c(special.csqrt(jnp.conj(z)), jnp.conj(special.csqrt(z)))

    def test_squares_back(self):
        z = np.random.default_rng(6).normal(size=50) * np.exp(
            1j * np.linspace(-3, 3, 50)
        )
        w = special.csqrt(z)
        assert np.all(np.real(w) >= 0)
        assert_allclose_c(w * w, z, rtol=1e-15, atol=1e-15)

    @pytest.mark.oracle
    @pytest.mark.filterwarnings("ignore:.*sph_harm.*:DeprecationWarning")  # D9
    def test_oracle_sph_harm(self, treams):
        # treams' clpmv uses csqrt(1 - z^2) (_waves.pyx:43); for m = l,
        # sph_harm(l, l, phi, theta) = N_ll (-1)^l (2l-1)!! w^l e^{i l phi}
        rng = np.random.default_rng(11)
        theta = np.concatenate(
            [rng.normal(size=20) + 1j * rng.normal(size=20), [1j, -2j, np.pi + 1j]]
        )
        phi = rng.uniform(-np.pi, np.pi, theta.size)
        for l in range(0, 11):  # noqa: E741
            ref = treams.special.sph_harm(l, l, phi, theta)
            assert_allclose_c(_sph_harm_ll(l, phi, theta), ref, rtol=1e-13)

    def test_golden_sph_harm(self):
        g = load_golden("misc")
        for l, ref in zip(g["sph_harm_l"], g["sph_harm_ll"], strict=True):  # noqa: E741
            out = _sph_harm_ll(int(l), g["sph_harm_phi"], g["sph_harm_theta"])
            assert_allclose_c(out, ref, rtol=1e-13)

    def test_transformations(self):
        rng = np.random.default_rng(8)
        z = rng.normal(size=(4, 6)) + 1j * rng.normal(size=(4, 6))
        z = np.where(np.abs(np.imag(z)) < 0.1, z + 0.5j, z)  # away from the cut
        out = check_transformations(
            special.csqrt, (z,), k_axis_arg=0, check_grads_order=1
        )
        chex.assert_shape(out, (4, 6))

    def test_grad_value(self):
        # holomorphic: d csqrt / dz = 1 / (2 csqrt(z)); jvp along a complex tangent
        z = jnp.array(-3.0 + 0.5j)
        _, t = jax.jvp(special.csqrt, (z,), (jnp.array(1.0 + 2.0j),))
        assert_allclose_c(t, (1 + 2j) / (2 * np.sqrt(-3 + 0.5j)))
        # real input, real tangent: derivative 1 / (2 sqrt(x))
        g = jax.grad(lambda x: jnp.real(special.csqrt(x)))(4.0)
        assert_allclose_c(g, 0.25)


def _sph_harm_ll(l, phi, theta):  # noqa: E741
    """treams' csph_harm for m = l, written with the #18 helpers (_waves.pyx:30-75)."""
    z = jnp.cos(jnp.asarray(theta))
    w = special.csqrt(1 - z * z)
    dfact = np.prod(np.arange(2 * l - 1, 0, -2.0))
    norm = np.sqrt((2 * l + 1) / (4 * np.pi)) * special.factorial_ratio_sqrt(0, 2 * l)
    return norm * special.minusonepow(l) * dfact * w**l * jnp.exp(1j * l * phi)
