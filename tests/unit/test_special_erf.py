"""Tests for treax.special.erfc and treax.special.wofz (issue #19, E2.2).

References: golden data from scipy as used by treams (``tests/golden/erfc.npz``,
``scripts/gen_golden.py``), live scipy/treams (``oracle``), and mpmath with 30 digits
(``treax.testing.mp_reference``, cached in ``tests/golden/mp_*.npz``). treax is
checked against mpmath at 1e-13, tighter than the module tolerance.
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

TOL = tol("special.erf")
#: Accuracy target of issue #19 against mpmath (tighter than TOL). No absolute
#: floor: erfc spans many orders of magnitude.
RTOL_MP = 1e-13


def erfc_mp(z):
    return mpmath.erfc(z)


def wofz_mp(z):
    return mpmath.exp(-z * z) * mpmath.erfc(-1j * z)


def _polar(n, lo, hi, seed, phase=(-np.pi, np.pi)):
    rng = np.random.default_rng(seed)
    r = 10 ** rng.uniform(lo, hi, n)
    return r * np.exp(1j * rng.uniform(*phase, n))


_erfc_jit = jax.jit(special.erfc)
_wofz_jit = jax.jit(special.wofz)
_VMAPPED = (
    (jax.jit(jax.vmap(special.erfc)), _erfc_jit),
    (jax.jit(jax.vmap(special.wofz)), _wofz_jit),
)


def _padded(z, n=64):
    """Pad a flat array to ``n`` entries so hypothesis examples reuse one compile."""
    z = np.ravel(z)
    return np.concatenate([z, np.ones(n - z.size, dtype=z.dtype)])


def _in_range(z):
    """Drop points where |erfc| or |w| over- or underflows (|y^2 - x^2| > 700)."""
    return z[np.abs(z.imag**2 - z.real**2) < 700]


class TestGolden:
    def test_erfc(self):
        g = load_golden("erfc")
        assert_allclose_c(special.erfc(g["z"]), g["erfc"], **TOL)

    def test_wofz(self):
        g = load_golden("erfc")
        assert_allclose_c(special.wofz(g["z"]), g["wofz"], **TOL)

    def test_real(self):
        g = load_golden("erfc")
        out = special.erfc(g["x"])
        assert out.dtype == jnp.float64
        assert_allclose_c(out, g["erfc_real"], **TOL)
        assert_allclose_c(special.wofz(g["x"]), g["wofz_real"], **TOL)

    def test_incgamma_half(self):
        # treams: incgamma(1/2, z) = sqrt(pi) erfc(sqrt(z)) (_integrals.pyx:49). The
        # square root is taken on the host: jnp.sqrt ignores the sign of -0j on the
        # branch cut (NumPy and treams do not), which is csqrt's job (#18), not erfc's.
        g = load_golden("erfc")
        out = np.sqrt(np.pi) * special.erfc(np.sqrt(g["incgamma_z"]))
        assert_allclose_c(out, g["incgamma_half"], **TOL)


@pytest.mark.oracle
class TestOracle:
    def test_random(self):
        from scipy import special as sc

        z = _in_range(_polar(4000, -8, 1.5, seed=1))
        assert_allclose_c(special.erfc(z), sc.erfc(z), **TOL)
        assert_allclose_c(special.wofz(z), sc.wofz(z), **TOL)

    def test_incgamma_half(self, treams):
        z = _in_range(_polar(500, -3, 2.5, seed=2))
        out = np.sqrt(np.pi) * special.erfc(np.sqrt(z))
        assert_allclose_c(out, treams.special.incgamma(0.5, z), **TOL)

    @given(tst.complex_arrays())
    def test_hypothesis(self, z):
        from scipy import special as sc

        z = _in_range(z)
        # the diagonal region |z| >~ 30 is where scipy itself loses digits (D12)
        z = _padded(z[np.abs(z) < 30])
        assert_allclose_c(_erfc_jit(z), sc.erfc(z), **TOL)
        assert_allclose_c(_wofz_jit(z), sc.wofz(z), **TOL)

    def test_more_accurate_than_scipy_on_diagonal(self):
        """D12: scipy loses ~1e-11 near |x| = |y| at |z| ~ 1e3; treax does not."""
        from scipy import special as sc

        z = np.array([707.1 - 707.1j, -707.1 - 707.1j, 1000 + 999.9j, 600 + 599.5j])
        ref = mp_reference(erfc_mp, z)
        err = lambda v: np.max(np.abs(v - ref) / np.abs(ref))  # noqa: E731
        assert err(np.asarray(special.erfc(z))) < RTOL_MP
        assert err(sc.erfc(z)) > 1e-12


class TestMpmath:
    """Accuracy target of #19: 1e-13 relative for |z| in [1e-8, 1e3], all quadrants."""

    def test_erfc_all_quadrants(self):
        z = _in_range(_polar(1500, -8, 3, seed=3))
        assert_allclose_c(special.erfc(z), mp_reference(erfc_mp, z), rtol=RTOL_MP)

    def test_wofz_all_quadrants(self):
        z = _in_range(_polar(1500, -8, 3, seed=4))
        assert_allclose_c(special.wofz(z), mp_reference(wofz_mp, z), rtol=RTOL_MP)

    def test_diagonals(self):
        # |x| ~ |y|: |exp(-z^2)| ~ 1 with a phase up to 2e6 (error-free products)
        r = np.geomspace(10, 1e3, 40)
        d = np.exp(1j * np.pi / 4) * (1 + 1e-4 * np.linspace(-1, 1, 40))
        z = np.concatenate([r * d * s for s in (1, 1j, -1, -1j)])
        assert_allclose_c(special.erfc(z), mp_reference(erfc_mp, z), rtol=RTOL_MP)
        assert_allclose_c(special.wofz(z), mp_reference(wofz_mp, z), rtol=RTOL_MP)

    def test_wofz_components_near_real_axis(self):
        # Re w = exp(-x^2) is tiny next to Im w; both parts must be accurate
        # separately (Taylor strip and continued fraction with the Gaussian term)
        x = np.linspace(-26, 26, 105)
        y = np.array([0.0, 1e-10, 1e-5, 1e-3, 0.03, 0.049, 0.051, 0.2, 1.0])
        z = (x[:, None] + 1j * y[None, :]).ravel()
        ref = mp_reference(wofz_mp, z)
        out = np.asarray(special.wofz(z))
        # a few ulp of exp(-x^2) with x^2 ~ 700 (exp amplifies the rounding of x)
        assert_allclose_c(out.real, ref.real, rtol=RTOL_MP)
        assert_allclose_c(out.imag, ref.imag, rtol=RTOL_MP)

    def test_erfc_components_near_imaginary_axis(self):
        # erfc(x + iy) for tiny x: Re is about 1 next to a huge Im
        y = np.linspace(-26, 26, 105)
        x = np.array([0.0, 1e-10, 1e-5, 1e-3, 0.03, 0.2])
        z = (x[None, :] + 1j * y[:, None]).ravel()
        ref = mp_reference(erfc_mp, z)
        out = np.asarray(special.erfc(z))
        assert_allclose_c(out.real, ref.real, rtol=RTOL_MP)
        assert_allclose_c(out.imag, ref.imag, rtol=RTOL_MP, atol=1e-300)

    def test_small(self):
        z = _polar(200, -300, -2, seed=5)
        assert_allclose_c(special.wofz(z), mp_reference(wofz_mp, z), rtol=RTOL_MP)
        assert_allclose_c(special.erfc(z), mp_reference(erfc_mp, z), rtol=RTOL_MP)
        # the imaginary part 2z/sqrt(pi) of w is resolved even for tiny real z
        x = np.array([1e-300, 1e-100, 1e-20, 1e-8])
        assert_allclose_c(special.wofz(x).imag, 2 * x / np.sqrt(np.pi), rtol=RTOL_MP)


class TestEdges:
    @jit_variants
    def test_signed_zeros(self, variant):
        z = np.array([0j, complex(0, -0.0), complex(-0.0, 0), complex(-0.0, -0.0)])
        e = np.asarray(variant(special.erfc)(z))
        w = np.asarray(variant(special.wofz)(z))
        np.testing.assert_array_equal(e.real, 1.0)
        np.testing.assert_array_equal(w.real, 1.0)
        # erfc(conj z) = conj erfc(z): Im erfc on the real axis has the sign of -Im z
        np.testing.assert_array_equal(np.signbit(e.imag), [True, False, True, False])
        # w(-conj z) = conj w(z): Im w on the imaginary axis has the sign of Re z
        np.testing.assert_array_equal(np.signbit(w.imag), [False, False, True, True])

    def test_axes(self):
        x = np.linspace(-26, 26, 53)
        e = np.asarray(special.erfc(x + 0j))
        np.testing.assert_array_equal(e.imag, 0.0)
        assert_allclose_c(e.real, np.asarray(special.erfc(x)), **TOL)
        # erfc(iy) = 1 - i erfi(y): the real part is exactly 1
        e = np.asarray(special.erfc(1j * x))
        np.testing.assert_array_equal(e.real, 1.0)
        # w(iy) is real
        np.testing.assert_array_equal(np.asarray(special.wofz(1j * x)).imag, 0.0)

    def test_symmetries(self):
        z = _in_range(_polar(300, -4, 1.4, seed=6))
        e, w = special.erfc, special.wofz
        assert_allclose_c(e(np.conj(z)), np.conj(e(z)), **TOL)
        # erfc(z) + erfc(-z) = 2, up to the rounding of the (possibly huge) terms
        resid = np.abs(e(z) + e(-z) - 2) / np.maximum(1, np.abs(e(z)))
        assert np.all(resid < 1e-13)
        assert_allclose_c(w(-np.conj(z)), np.conj(w(z)), **TOL)
        # w(z) = exp(-z^2) erfc(-iz)
        assert_allclose_c(w(z), np.exp(-(z**2)) * e(-1j * z), rtol=1e-12)

    def test_zeros_of_erfc(self):
        # first zero of erfc (Fettis, Caslin & Cramer 1973): only an absolute bound
        z0 = mpmath.findroot(mpmath.erfc, mpmath.mpc(-1.3548, 1.9915))
        z = np.array([complex(z0)])
        assert np.abs(special.erfc(z)[0]) < 1e-15

    def test_special_values(self):
        inf, nan = np.inf, np.nan
        z = np.array([complex(inf, 0), complex(-inf, 0), complex(0, 30), 30 + 0j])
        e = np.asarray(special.erfc(z))
        np.testing.assert_array_equal(e.real, [0.0, 2.0, 1.0, 0.0])
        assert e.imag[2] == -inf  # overflow, like scipy
        w = np.asarray(special.wofz(np.array([complex(inf, 0), -30j, complex(0, inf)])))
        np.testing.assert_array_equal(w, [0, inf, 0])
        assert np.all(np.isnan(special.erfc(np.array([complex(nan, 0), nan * 1j]))))
        assert np.all(np.isnan(special.wofz(np.array([complex(nan, 0)]))))

    def test_region_boundaries_continuous(self):
        # |v| = 8 (continued fraction), Im v = 0.05 (Taylor strip), |v| = 1e-3
        eps = 1e-9
        pts = [8.0 + 0.01j, 5.66 + 5.66j, 8j, 3 + 0.05j, 1e-3 + 0j, 7e-4 + 7e-4j]
        for p in pts:
            z = np.array([p * (1 - eps), p * (1 + eps)])
            w = np.asarray(special.wofz(z))
            assert abs(w[1] - w[0]) < 1e-8 * abs(w[0])

    def test_dtypes(self):
        assert special.erfc(np.array([1.0])).dtype == jnp.float64
        assert special.erfc(np.array([1])).dtype == jnp.float64
        assert special.erfc(np.array([1j])).dtype == jnp.complex128
        assert special.wofz(np.array([1.0])).dtype == jnp.complex128
        assert special.wofz(np.array([1])).dtype == jnp.complex128


class TestTransformations:
    def test_erfc(self):
        z = _polar(4 * 7, -2, 1, seed=7).reshape(4, 7)  # (K, N)
        out = check_transformations(special.erfc, (z,), k_axis_arg=0)
        chex.assert_shape(out, (4, 7))

    def test_wofz(self):
        z = _polar(4 * 7, -2, 1.3, seed=8).reshape(4, 7)
        check_transformations(special.wofz, (z,), k_axis_arg=0)

    def test_real(self):
        x = np.random.default_rng(9).normal(size=(3, 5))
        check_transformations(special.erfc, (x,), k_axis_arg=0, check_grads_order=1)

    def test_grads_numerical(self):
        # one point per region: Maclaurin, Taylor strip, Weideman, continued fraction
        # (values of order one, so finite differences at 1e-5 are meaningful)
        z = np.array([1e-4 + 2e-4j, 2 + 0.01j, 1 - 1j, -3 + 2j, 9 + 0.5j, 0.3 + 1.5j])
        for f in (special.erfc, special.wofz):
            check_transformations(f, (z,), check_grads_order=1, jit=False, vmap=False)

    @jit_variants
    def test_jvp_values(self, variant):
        z = jnp.array([0j, 1 + 1j, -2 + 0.01j, 9 - 1j, 0.5j])
        t = jnp.ones_like(z)
        _, de = variant(lambda z: jax.jvp(special.erfc, (z,), (t,)))(z)
        assert_allclose_c(de, -2 / np.sqrt(np.pi) * np.exp(-(z**2)), **TOL)
        w, dw = variant(lambda z: jax.jvp(special.wofz, (z,), (t,)))(z)
        assert_allclose_c(dw, -2 * z * w + 2j / np.sqrt(np.pi), **TOL)

    def test_grad_finite_everywhere(self):
        # masked branches must not leak NaN into gradients (ADR-004)
        z = np.array([0j, 8 + 0j, 1e-3 + 0j, 3 + 0.05j, -0.0 - 2j, 25j, -25 + 0j])

        def loss(z):
            return jnp.sum(jnp.abs(special.wofz(z))) + jnp.sum(
                jnp.abs(special.erfc(z)) * 1e-300
            )

        g = jax.grad(loss)(jnp.asarray(z))
        assert np.all(np.isfinite(g))

    @given(st.lists(tst.complex_args(), min_size=8, max_size=8))
    def test_vmap_equals_broadcast(self, zs):
        z = jnp.asarray(np.array(zs, dtype=complex))
        for fv, fj in _VMAPPED:
            assert_allclose_c(fv(z), fj(z), rtol=0, atol=0)
