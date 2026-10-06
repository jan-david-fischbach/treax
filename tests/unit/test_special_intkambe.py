"""Tests for treax.special.intkambe / intkambe_table (Kambe integral, #27).

References: mpmath quadrature of the defining integral (30 digits, cached
``tests/golden/mp_kambe_mp_*.npz``), treams golden data (``intkambe``) and live
treams (oracle) in the region where treams is accurate, and treams' own unit tests
(tests/unit/test_special.py: TestIntkambe).
"""

from math import isclose

import chex
import jax
import jax.numpy as jnp
import mpmath
import numpy as np
import pytest

from treax import special
from treax.testing import (
    assert_allclose_c,
    jit_variants,
    load_golden,
    mp_reference,
    tol,
)

TOL = tol("special.integrals")  # rel 1e-9, treams' own tests


def kambe_mp(n, z, eta):
    """I_n(z, eta) by quadrature along t = eta + s conj(z)/|z| (Re z >= 0)."""
    z = mpmath.mpc(z)
    eta = mpmath.mpc(eta)
    if mpmath.re(z) < 0:
        z = -z
    d = mpmath.conj(z) / abs(z)

    def f(s):
        t = eta + s * d
        return t**n * mpmath.exp(-z * z * t * t / 2 + 1 / (2 * t * t)) * d

    # decay scale of exp(-z^2 t^2 / 2) away from t = eta
    scale = 1 / max(abs(z) * abs(z * eta), abs(z), mpmath.mpf(1e-3))
    cuts = (0.05, 0.2, 0.5, 1, 2, 4, 8, 16, 40)
    return mpmath.quad(f, [0] + [scale * c for c in cuts] + [mpmath.inf])


def rel_err(actual, desired):
    a = np.asarray(actual)
    d = np.asarray(desired)
    return np.abs(a - d) / np.abs(d)


# ---------------------------------------------------------- treams' own unit tests

TREAMS_LITERALS = [
    # (n, z, eta, value, rel_tol); treams uses math.isclose (1e-9, 1e-5 for 0.3/0.3)
    (-3, 0.8, 1.2, 0.1536931539507005, 1e-9),
    (-3, 0.3, 0.3, 256.2213077991314, 1e-5),
    (-3, 5, 4, 2.208658257800406e-91, 1e-9),
    (-3, 1 + 1j, 2 - 1.1j, -0.00009809435152495933 - 0.00015139494926761342j, 1e-9),
    (-2, 0.8, 1.2, 0.2340296298080376, 1e-9),
    (-2, 0.3, 0.3, 87.3244612483742, 1e-5),
    (-2, 5, 4, 8.8564460016641e-91, 1e-9),
    (-2, 1 + 1j, 2 - 1.1j, -0.00039153718178222677 - 0.00019654173190154122j, 1e-9),
    (-1, 0.8, 1.2, 0.373562480945606, 1e-9),
    (-1, 0.3, 0.3, 31.60318167885612, 1e-5),
    (-1, 5, 4, 3.55134657134584e-90, 1e-9),
    (-1, 1 + 1j, 2 - 1.1j, -0.001064442613991556 + 0.00007284003446857335j, 1e-9),
    (0, 0.8, 1.2, 0.6329973232058413, 1e-9),
    (0, 0.3, 0.3, 14.50548439475395, 1e-9),
    (0, 5, 4, 1.424063216552536e-89, 1e-9),
    (0, 1 + 1j, 2 - 1.1j, -0.002143348723888108 + 0.0014826182600382856j, 1e-9),
]


@pytest.mark.parametrize("n,z,eta,expected,rtol", TREAMS_LITERALS)
def test_treams_literals(n, z, eta, expected, rtol):
    out = complex(special.intkambe(n, z, eta))
    assert abs(out - expected) <= rtol * abs(expected)


# ------------------------------------------------------------------ mpmath quadrature

MP_Z = np.array(
    [0.8, 0.3, 5.0, 1 + 1j, 2 + 0.5j, 3 - 1j, 0.5 + 2j, 0.05, 10.0, 2.0, 1.0, 0.7, 3.0]
    + [0.4 - 0.3j, 6 + 2j, 8 + 1j, 15.0]
)
MP_ETA = np.array(
    [1.2, 0.3, 4.0, 2 - 1.1j, -0.7j, -1.3j, 0.4 + 0.3j, 1.0, 0.5, 3.0, 0.4, 0.35, 1.5]
    + [0.9 + 0.2j, 0.6 - 0.1j, 0.45, 0.3]
)
MP_N = np.array([-20, -13, -8, -5, -4, -3, -2, -1, 0, 1, 2, 3, 6, 11, 20])


@pytest.fixture(scope="module")
def mp_ref():
    ref = mp_reference(
        kambe_mp,
        MP_N[None, :],
        MP_Z.astype(complex)[:, None],
        MP_ETA.astype(complex)[:, None],
        dps=30,
    )
    return ref


class TestMpmath:
    def test_table(self, mp_ref):
        tab = special.intkambe_table(
            -20, 20, MP_Z.astype(complex), MP_ETA.astype(complex)
        )
        chex.assert_shape(tab, (MP_Z.size, 41))
        out = np.asarray(tab)[:, MP_N + 20]
        err = rel_err(out, mp_ref)
        # measured max 1.5e-11 (z = 5, eta = 4, n = -20, I ~ 1e-90) and 2.2e-12
        # (z = 8 + i, eta = 0.45, n = -20: downward recursion); 1.2e-11 for |n| <= 11
        assert err.max() < 5e-11, err.max()
        assert err[:, np.abs(MP_N) <= 11].max() < 2e-11

    def test_scalar_matches_table(self, mp_ref):
        out = special.intkambe(MP_N[None, :], MP_Z[:, None], MP_ETA[:, None])
        assert rel_err(out, mp_ref).max() < 1e-10

    def test_more_accurate_than_treams(self, mp_ref):
        # D23 (downward recursion for large eta), D24 (branch for Re(z eta) < 0), D4
        # (21 series terms at small eta): treams is off by O(1) at some of these points
        treams_special = pytest.importorskip("treams.special")
        ref = treams_special.intkambe(
            MP_N[None, :],
            MP_Z.astype(complex)[:, None],
            MP_ETA.astype(complex)[:, None],
        )
        assert rel_err(ref, mp_ref).max() > 0.5
        out = special.intkambe(MP_N[None, :], MP_Z[:, None], MP_ETA[:, None])
        assert rel_err(out, mp_ref).max() < 1e-10


# ------------------------------------------------------------------- treams data


def _treams_region(z, eta):
    """Where treams is accurate: Re(z eta) >= 0, 0.45 <= |eta| <= 0.9 (D4, D23, D24)."""
    return (np.real(z * eta) >= 0) & (np.abs(eta) >= 0.45) & (np.abs(eta) <= 0.9)


class TestGolden:
    def test_complex(self):
        g = load_golden("intkambe")
        n = g["orders"]
        out = special.intkambe_table(int(n[0]), int(n[-1]), g["z"], g["eta"])
        assert_allclose_c(out, g["complex"], **TOL)

    def test_real(self):
        g = load_golden("intkambe")
        n = g["orders"]
        out = special.intkambe_table(int(n[0]), int(n[-1]), g["x"], g["eta_real"])
        assert out.dtype == jnp.float64
        assert_allclose_c(out, g["real"], **TOL)


@pytest.mark.oracle
def test_oracle_random():
    treams_special = pytest.importorskip("treams.special")
    rng = np.random.default_rng(27)
    z = rng.uniform(0.1, 8, 60) * np.exp(1j * rng.uniform(-1.2, 1.2, 60))
    eta = rng.uniform(0.45, 0.9, 60) * np.exp(1j * rng.uniform(-0.3, 0.3, 60))
    keep = _treams_region(z, eta)
    z, eta = z[keep], eta[keep]
    n = np.arange(-10, 11)
    ref = treams_special.intkambe(n[None, :], z[:, None], eta[:, None])
    assert_allclose_c(special.intkambe_table(-10, 10, z, eta), ref, **TOL)


# ------------------------------------------------------------------ special values


class TestSpecialValues:
    def test_eta_zero(self):
        out = special.intkambe_table(-4, 2, 1.3, 0.0)
        assert np.all(np.isinf(np.asarray(out)))

    def test_z_zero(self):
        eta = 0.8
        out = np.asarray(special.intkambe_table(-8, 2, 0.0, eta))
        n = np.arange(-8, 3)
        # I_n(0, eta) = int_0^(1/eta) u^(-n-2) exp(u^2 / 2) du (u = 1/t), n <= -2
        for i, nn in enumerate(n):
            if nn >= -1:
                assert np.isinf(out[i])
                continue
            ref = mpmath.quad(
                lambda u, nn=nn: u ** (-nn - 2) * mpmath.exp(u * u / 2), [0, 1 / eta]
            )
            assert isclose(out[i], float(ref), rel_tol=1e-12), (nn, out[i], ref)

    def test_z_zero_odd_finite(self):
        # D25: treams returns NaN for odd n <= -5 at z = 0 (0 * inf in the recursion)
        out = np.asarray(special.intkambe_table(-9, -5, 0.0, 1.1))
        assert np.all(np.isfinite(out))

    def test_even_in_z(self):
        z = np.array([1.5 + 0.3j, 0.7 - 2j])
        a = special.intkambe_table(-6, 6, z, 0.8)
        b = special.intkambe_table(-6, 6, -z, 0.8)
        assert_allclose_c(a, b, rtol=0, atol=0)

    def test_real_dtype(self):
        assert special.intkambe_table(-2, 2, 1.0, 0.7).dtype == jnp.float64
        assert special.intkambe_table(-2, 2, 1.0 + 0j, 0.7).dtype == jnp.complex128
        assert special.intkambe_table(-2, 2, 1.0, 0.7 + 0j).dtype == jnp.complex128

    def test_invalid(self):
        with pytest.raises(ValueError):
            special.intkambe_table(2, 1, 1.0, 1.0)
        with pytest.raises(ValueError):
            special.intkambe_table(0, 1.5, 1.0, 1.0)
        with pytest.raises(ValueError):
            special.intkambe_table(0, 1, 1.0, 1.0, nterms=0)
        with pytest.raises(ValueError):
            special.intkambe(0.5, 1.0, 1.0)
        with pytest.raises(ValueError):
            jax.jit(lambda n: special.intkambe(n, 1.0, 1.0))(1)

    def test_nterms_convergence(self):
        # the default 48 terms are converged for |eta| >= 0.25: more terms change
        # nothing, treams' 21 terms lose ~1e-7 at eta = 0.3 (D4)
        z, eta = 0.9 + 0.2j, 0.3
        a = np.asarray(special.intkambe_table(-3, -1, z, eta))
        b = np.asarray(special.intkambe_table(-3, -1, z, eta, nterms=80))
        c = np.asarray(special.intkambe_table(-3, -1, z, eta, nterms=21))
        assert rel_err(a, b).max() < 1e-14
        assert rel_err(c, b).max() > 1e-9


# --------------------------------------------------------------- transformations


class TestTransformations:
    @jit_variants
    def test_jit_variants(self, variant, mp_ref):
        out = variant(lambda a, b: special.intkambe_table(-20, 20, a, b))(
            MP_Z.astype(complex), MP_ETA.astype(complex)
        )
        assert rel_err(np.asarray(out)[:, MP_N + 20], mp_ref).max() < 1e-10

    def test_k_axis_and_vmap(self):
        # leading K axis broadcast against a P axis of eta
        z = np.array([0.5, 1.5 + 0.2j, 4.0])[:, None]  # (K, 1)
        eta = np.array([0.6, 0.9, 1.4, 2.5])[None, :]  # (1, P)
        tab = special.intkambe_table(-8, 8, z, eta)
        chex.assert_shape(tab, (3, 4, 17))
        each = jax.vmap(lambda zz: special.intkambe_table(-8, 8, zz, eta[0]))(z[:, 0])
        assert_allclose_c(tab, each, rtol=1e-14, atol=0)

    @pytest.mark.parametrize(
        "z,eta", [(1.3 + 0.2j, 0.8 + 0.1j), (0.6, 1.5), (4.0, 0.5)]
    )
    def test_jvp_matches_finite_differences(self, z, eta):
        z = jnp.asarray(z, dtype=complex)
        eta = jnp.asarray(eta, dtype=complex)

        def f(zz, ee):
            return special.intkambe_table(-6, 6, zz, ee)

        h = 1e-6
        for dz, de in [(1.0 + 0j, 0j), (0j, 1.0 + 0j)]:
            _, tan = jax.jvp(f, (z, eta), (jnp.asarray(dz), jnp.asarray(de)))
            fd = (f(z + h * dz, eta + h * de) - f(z - h * dz, eta - h * de)) / (2 * h)
            assert_allclose_c(tan, fd, rtol=1e-7, atol=0)

    def test_grad_real(self):
        g = jax.grad(lambda z: special.intkambe(2, z, 0.7))(1.3)
        # dI_n/dz = -z I_{n+2}
        ref = -1.3 * special.intkambe(4, 1.3, 0.7)
        assert isclose(float(g), float(ref), rel_tol=1e-12)
        ge = jax.grad(lambda e: special.intkambe(-3, 1.3, e))(0.7)
        assert np.isfinite(float(ge))


# ------------------------------------- tiny z with imaginary eta (lattice sums, #109)


def _kambe_ray_mp(n, z, eta):
    """I_n by quadrature along t = eta + u e^(-i arg z), with wide cuts for tiny z."""
    z, eta = mpmath.mpc(z), mpmath.mpc(eta)
    d = mpmath.exp(-1j * mpmath.arg(z))

    def f(u):
        t = eta + u * d
        return t**n * mpmath.exp(-z * z * t * t / 2 + 1 / (2 * t * t)) * d

    with mpmath.workdps(30):
        cuts = [0, 1, 4, 16, 100, 1e3, 1e4, 1e5, 1e6, 1e8, mpmath.inf]
        return complex(mpmath.quad(f, cuts))


@pytest.mark.parametrize(
    "z,eta",
    [(1e-5, -5.8j), (1e-7, -0.5j), (3e-4 + 1e-4j, -9j), (1e-3, -2j)],
)
def test_tiny_z_imaginary_eta(z, eta):
    # (z^2 / 4)^mu underflowed while Gamma(-mu, x) overflowed: NaN for I_-1, I_-3,
    # I_1 and wrong n <= -4 (treams: NaN or rel. error up to 1e11). Measured <= 6.4e-13.
    ns = np.arange(-12, 3)
    ref = np.array([_kambe_ray_mp(int(n), z, eta) for n in ns])
    out = np.asarray(special.intkambe_table(-12, 2, complex(z), complex(eta)))
    assert np.all(np.isfinite(out))
    assert rel_err(out, ref).max() < 5e-12


class TestParityTable:
    """``step=2``: one parity only, from the seeds of that parity (#150)."""

    @pytest.mark.parametrize("eta", [0.3, 0.8, 2.0 - 0.5j, -1j / 0.7])
    @pytest.mark.parametrize(
        "orders", [(0, 12), (-1, 11), (-12, 0), (-13, -1), (-7, 5)]
    )
    def test_equals_full_table(self, eta, orders):
        rng = np.random.default_rng(3)
        z = rng.uniform(0.05, 8, 64) * np.exp(1j * rng.uniform(-1.5, 1.5, 64))
        z[:3] = [0, 1e-12, 2.0]
        full = special.intkambe_table(*orders, z, eta)[..., ::2]
        part = special.intkambe_table(*orders, z, eta, step=2)
        np.testing.assert_array_equal(part, full)

    def test_gradient(self):
        def f(z, step):
            t = special.intkambe_table(0, 8, z, 0.6 + 0.1j, step=step)
            return jnp.sum(jnp.abs(t if step == 2 else t[..., ::2]) ** 2)

        z = 1.3 + 0.2j
        np.testing.assert_allclose(jax.grad(f)(z, 2), jax.grad(f)(z, 1), rtol=1e-14)

    def test_invalid_step(self):
        with pytest.raises(ValueError, match="step"):
            special.intkambe_table(0, 3, 1.0, 0.5, step=2)
