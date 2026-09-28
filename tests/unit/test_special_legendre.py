"""Tests for treax.special._legendre (lpmv, sph_harm, pi_fun, tau_fun; #24).

References: treams golden data (``legendre``), live treams (oracle), scipy
(``lpmv``, ``sph_harm_y``), mpmath (``legenp``, ``spherharm`` and a 40-digit
recurrence for complex arguments up to l = 60), and treams' own unit tests
(tests/unit/test_special.py: TestLpmv, TestSphHarm, TestPiFun, TestTauFun).
"""

from math import isclose

import chex
import jax
import jax.numpy as jnp
import mpmath
import numpy as np
import pytest
import scipy.special as ssc

from treax import special
from treax.testing import (
    assert_allclose_c,
    check_transformations,
    jit_variants,
    load_golden,
    mp_reference,
    tol,
)

TOL = tol("special.legendre")  # treams' own tests: rel 1e-9


def lm_grid(lmax):
    l = np.arange(lmax + 1)[:, None]  # noqa: E741
    m = np.arange(-lmax, lmax + 1)[None, :]
    return l, m, np.abs(m) <= l


def rel_close(actual, desired, rtol, mask=None, floor=1e-280):
    """Relative error where the reference is finite and not tiny."""
    a = np.asarray(actual)
    d = np.asarray(desired)
    ok = np.isfinite(d) & (np.abs(d) > floor)
    if mask is not None:
        ok &= np.broadcast_to(mask, ok.shape)
    with np.errstate(all="ignore"):
        err = np.where(ok, np.abs(a - d) / np.where(ok, np.abs(d), 1.0), 0.0)
    err = np.where(np.isnan(err), np.inf, err)
    worst = np.unravel_index(np.argmax(err), err.shape)
    assert err.max() <= rtol, f"{err.max():.2e} at {worst}: {a[worst]} vs {d[worst]}"


# ------------------------------------------------------------------------ golden


class TestGolden:
    @pytest.mark.parametrize("tag", ["", "_c"])
    @pytest.mark.parametrize(
        "name,fn",
        [
            ("lpmv", special.lpmv_table),
            ("pi", special.pi_fun_table),
            ("tau", special.tau_fun_table),
        ],
    )
    def test_tables(self, name, fn, tag):
        g = load_golden("legendre")
        lmax = int(g["lmax"])
        x = g["x" if tag == "" else "xc"]
        _, _, inside = lm_grid(lmax)
        out = np.asarray(fn(lmax, x))
        ref = g[name + tag]
        # |m| <= l: treams' values; the tables are 0 outside
        scale = np.max(
            np.abs(np.where(inside & np.isfinite(ref), ref, 0)), axis=(-2, -1)
        )
        err = np.abs(out - ref) / scale[:, None, None]
        err = np.where(inside & np.isfinite(ref), err, 0)
        assert err.max() <= TOL["rtol"], err.max()
        rel_close(
            out, ref, 1e-9, mask=inside & (np.abs(ref) > 1e-6 * scale[:, None, None])
        )
        np.testing.assert_array_equal(
            np.isnan(out)[..., inside], np.isnan(ref)[..., inside]
        )
        np.testing.assert_array_equal(out[..., ~inside], 0)

    @pytest.mark.parametrize("tag", ["", "_c"])
    def test_sph_harm(self, tag):
        g = load_golden("legendre")
        lmax = int(g["lmax"])
        _, _, inside = lm_grid(lmax)
        th = g["theta" if tag == "" else "thetac"]
        ph = g["phi" if tag == "" else "phic"]
        out = special.sph_harm_table(lmax, ph, th)
        rel_close(out, g["sph_harm" + tag], 1e-9, mask=inside)

    def test_scalar_wrappers(self):
        g = load_golden("legendre")
        lmax = int(g["lmax"])
        l, m, inside = lm_grid(lmax)  # noqa: E741
        xc = g["xc"][:, None, None]
        rel_close(special.lpmv(m, l, xc), g["lpmv_c"], 1e-9, mask=inside)
        rel_close(special.pi_fun(l, m, xc), g["pi_c"], 1e-9, mask=inside)
        rel_close(special.tau_fun(l, m, xc), g["tau_c"], 1e-9, mask=inside)
        ref = g["sph_harm_c"]
        out = special.sph_harm(
            m, l, g["phic"][:, None, None], g["thetac"][:, None, None]
        )
        rel_close(out, ref, 1e-9)
        np.testing.assert_array_equal(np.isnan(out), np.isnan(ref))  # NaN for |m| > l


@pytest.mark.oracle
class TestOracle:
    def test_random(self, treams):
        rng = np.random.default_rng(9)
        n = 40
        l = rng.integers(0, 15, n)  # noqa: E741
        m = rng.integers(-15, 16, n)
        x = rng.normal(size=n) + 1j * rng.normal(size=n)
        xr = rng.uniform(-1, 1, n)
        for f in ["lpmv", "pi_fun", "tau_fun"]:
            args = (m, l) if f == "lpmv" else (l, m)
            for arg in (x, xr):
                ref = getattr(treams.special, f)(*args, arg)
                if f == "tau_fun":
                    ref = np.where(np.abs(m) <= l, ref, 0)  # D18
                rel_close(getattr(special, f)(*args, arg), ref, 1e-9)
        th = rng.normal(size=n) + 1j * rng.normal(size=n)
        ph = rng.uniform(-3, 3, n)
        ok = np.abs(m) <= l
        rel_close(
            special.sph_harm(m, l, ph, th),
            treams.special.sph_harm(m, l, ph, th),
            1e-9,
            mask=ok,
        )

    def test_branch_real_axis(self, treams):
        # clpmv: w = +i sqrt(x^2 - 1) on both sides of the real axis |x| > 1
        z = np.array([1.5 + 0j, complex(1.5, -0.0), -1.3 + 0j, complex(-1.3, -0.0)])
        for m, l in [(1, 2), (-1, 2), (-5, 12), (3, 7)]:  # noqa: E741
            assert_allclose_c(
                special.lpmv(m, l, z), treams.special.lpmv(m, l, z), rtol=1e-13
            )


# ------------------------------------------------------------------------ mpmath

LMAX_MP = 60


def legendre_table_mp(x):
    """40-digit P_l^m(x), l <= 60, |m| <= l (l-major, m ascending), clpmv's scheme."""
    w = mpmath.sqrt((1 - x) * (1 + x))
    out = {}
    for m in range(-LMAX_MP, LMAX_MP + 1):
        am = abs(m)
        if m >= 0:
            p = (-1) ** m * mpmath.fac2(2 * m - 1) * w**m
        else:
            p = w**am / (2**am * mpmath.factorial(am))
        pm2, pm1 = mpmath.mpf(0), p
        out[am, m] = p
        for l in range(am + 1, LMAX_MP + 1):  # noqa: E741
            p = ((2 * l - 1) * x * pm1 - (l + m - 1) * pm2) / (l - m)
            pm2, pm1 = pm1, p
            out[l, m] = p
    return tuple(out[l, m] for l in range(LMAX_MP + 1) for m in range(-l, l + 1))  # noqa: E741


X_MP = np.array([0.3, -0.87, 1 - 1e-9, 0.05, 0.7 + 0.2j, -2.1 + 1.3j, 1.5 + 0j, 3j])


@pytest.fixture(scope="module")
def mp_tables():
    return mp_reference(legendre_table_mp, X_MP, dps=40)


class TestMpmath:
    def test_lpmv_lmax60(self, mp_tables):
        _, _, inside = lm_grid(LMAX_MP)
        out = np.asarray(special.lpmv_table(LMAX_MP, X_MP))[:, inside]
        # same recurrence as treams: rounding errors grow with l (4.6e-13 at l = 60)
        rel_close(out, mp_tables, 1e-12)

    def test_real_dtype_matches(self, mp_tables):
        _, _, inside = lm_grid(LMAX_MP)
        xr = X_MP[:4].real
        out = np.asarray(special.lpmv_table(LMAX_MP, xr))[:, inside]
        assert out.dtype == np.float64
        rel_close(out, mp_tables[:4].real, 1e-12)

    def test_normalized_lmax60(self, mp_tables):
        l, m, inside = lm_grid(LMAX_MP)  # noqa: E741
        norm = np.array(
            [
                float(
                    mpmath.sqrt(
                        (2 * ll + 1)
                        / (4 * mpmath.pi)
                        * mpmath.factorial(ll - mm)
                        / mpmath.factorial(ll + mm)
                    )
                )  # fmt: skip
                for ll in range(LMAX_MP + 1)
                for mm in range(-ll, ll + 1)
            ]
        )
        out = np.asarray(special.lpmv_table(LMAX_MP, X_MP, normalized=True))[:, inside]
        # the float64 reference underflows below 1e-280 before normalisation
        ok = np.abs(mp_tables) > 1e-280
        rel_close(out, mp_tables * norm, 1e-12, mask=ok)

    def test_legenp_independent(self):
        # mpmath.legenp uses the hypergeometric function, not a recurrence
        for x in [0.3, -0.87, 0.999]:
            for l, m in [(0, 0), (5, 3), (5, -3), (40, 17), (60, -60), (60, 1)]:  # noqa: E741
                ref = float(mpmath.legenp(l, m, x, type=2))
                assert isclose(float(special.lpmv(m, l, x)), ref, rel_tol=1e-12)

    def test_spherharm(self):
        th = np.array([0.1, 1.2, 2.9, 1e-7])
        ph = np.array([0.3, -2.0, 1.0, 0.5])
        out = special.sph_harm_table(20, ph, th)
        for i in range(th.size):
            for l, m in [(0, 0), (3, -2), (20, 7), (20, -20), (15, 1)]:  # noqa: E741
                ref = complex(mpmath.spherharm(l, m, th[i], ph[i]))
                if abs(ref) > 1e-280:
                    assert abs(out[i, l, 20 + m] - ref) <= 1e-13 * max(abs(ref), 1e-3)


class TestScipy:
    def test_lpmv(self):
        rng = np.random.default_rng(2)
        x = rng.uniform(-1, 1, 30)
        l, m, inside = lm_grid(25)  # noqa: E741
        ref = ssc.lpmv(m, l, x[:, None, None])
        rel_close(special.lpmv_table(25, x), ref, 1e-10, mask=inside)

    def test_sph_harm_y(self):
        rng = np.random.default_rng(3)
        th = rng.uniform(0, np.pi, 30)
        ph = rng.uniform(-np.pi, np.pi, 30)
        l, m, inside = lm_grid(25)  # noqa: E741
        ref = ssc.sph_harm_y(l, m, th[:, None, None], ph[:, None, None])
        # scipy itself: ~1e-11 relative for small values
        rel_close(special.sph_harm_table(25, ph, th), ref, 1e-10, mask=inside)


# ------------------------------------------------------------- treams unit tests


class TestTreamsUnitValues:
    """Ports of treams tests/unit/test_special.py (scipy/clpmn references)."""

    def test_lpmv(self):
        assert special.lpmv(1, 2, 0.3).dtype == jnp.float64
        assert special.lpmv(1, 2, 0.3 + 0j).dtype == jnp.complex128
        assert isclose(
            float(special.lpmv(1, 2, 0.3)), ssc.lpmv(1, 2, 0.3), rel_tol=1e-14
        )
        assert special.lpmv(2, 1, 0j) == 0
        assert special.lpmv(0, 0, 4j) == 1
        assert special.lpmv(0, 1, 3 + 0j) == 3
        cases = [
            ((0, 14, 1 / np.sqrt(2) + 0j), ssc.lpmv(0, 14, 1 / np.sqrt(2))),
            ((0, 13, -1.2 + 0j), ssc.clpmn(0, 13, -1.2, type=2)[0][0, 13]),
            ((0, 13, -1.2 - 1j), ssc.clpmn(0, 13, -1.2 - 1j, type=2)[0][0, 13]),
            ((3, 3, 0.1 + 0j), ssc.clpmn(3, 3, -0.1 + 0j, type=2)[0][3, 3]),
            ((-5, 12, -1.3 + 0j), ssc.clpmn(-5, 12, -1.3 + 1e-16j, type=2)[0][5, 12]),
            (
                (-5, 12, complex(-1.3, -0.0)),
                ssc.clpmn(-5, 12, complex(-1.3, 0), type=2)[0][5, 12],
            ),
            ((-4, 13, 1.3 - 3j), ssc.clpmn(-4, 13, 1.3 - 3j, type=2)[0][4, 13]),
            ((5, 12, 0.4 + 0j), ssc.clpmn(5, 12, 0.4 + 0j, type=2)[0][5, 12]),
            ((5, 12, 1.3 - 1j), ssc.clpmn(5, 12, 1.3 - 1j, type=2)[0][5, 12]),
        ]
        for args, ref in cases:
            assert_allclose_c(special.lpmv(*args), ref, **TOL)

    def test_sph_harm(self):
        with np.errstate(all="ignore"):
            ref = ssc.sph_harm(1, 2, 3, 4) if hasattr(ssc, "sph_harm") else None
        if ref is not None:
            assert_allclose_c(special.sph_harm(1, 2, 3, 4), ref, rtol=1e-13)
        ref = np.sqrt(5 / (24 * np.pi)) * ssc.clpmn(1, 2, np.cos(4j), type=2)[0][1, 2]
        assert_allclose_c(special.sph_harm(1, 2, 3, 4j), ref * np.exp(3j), **TOL)

    def test_pi_fun(self):
        assert special.pi_fun(1, -1, 1) == -0.5
        assert special.pi_fun(3, 1, -1) == -6
        assert special.pi_fun(3, 3, 1) == 0
        assert_allclose_c(
            special.pi_fun(4, 2, np.cos(1 + 1j)),
            51.9022970181194 - 253.1942074716320j,
            **TOL,
        )

    def test_tau_fun(self):
        assert special.tau_fun(1, -1, 1) == 0.5
        assert_allclose_c(special.tau_fun(3, 3, np.cos(0.2)), -1.740723332980088, **TOL)
        assert_allclose_c(
            special.tau_fun(4, 2, np.cos(1 + 1j)),
            -568.1643037179911 - 456.9245589672897j,
            **TOL,
        )

    def test_non_integer_orders_raise(self):
        # treams returns NaN for non-integer l or m (D18): static input raises here
        for f, args in [
            (special.lpmv, (0, 0.5, 1j)),
            (special.lpmv, (0.5, 1, 1j)),
            (special.sph_harm, (0, 0.5, 0, 1j)),
            (special.pi_fun, (0.5, 0, 1j)),
            (special.tau_fun, (1, 0.5, 1j)),
        ]:
            with pytest.raises(ValueError, match="integers"):
                f(*args)


# ------------------------------------------------------------------------- edges


class TestEdgeCases:
    def test_outside_zero(self):
        _, _, inside = lm_grid(6)
        for f in [special.lpmv_table, special.pi_fun_table, special.tau_fun_table]:
            t = np.asarray(f(6, np.array([0.3, 0.2 + 1j])))
            np.testing.assert_array_equal(t[..., ~inside], 0)
        t = np.asarray(special.sph_harm_table(6, 0.3, 0.5))
        np.testing.assert_array_equal(t[..., ~inside], 0)

    def test_scalar_outside(self):
        assert special.lpmv(0, -2, 0.3) == 0  # treams: |m| > l gives 0, also l < 0
        assert special.pi_fun(3, -4, 0.3) == 0
        assert special.tau_fun(3, 5, 0.3) == 0
        assert np.isnan(special.sph_harm(3, 2, 0.1, 0.4))  # treams: NaN
        assert np.isnan(special.sph_harm(3, 2, 0.1, 0.4 + 0j))

    def test_sph_harm_out_of_range_asymmetry(self):
        # D19: csph_harm's lgamma poles make m > l give NaN but m < -l give 0, for
        # complex theta only; scipy (real theta) gives NaN on both sides.
        assert np.isnan(special.sph_harm(6, 5, 0.3, 0.7))
        assert np.isnan(special.sph_harm(-6, 5, 0.3, 0.7))
        assert np.isnan(special.sph_harm(6, 5, 0.3, 0.7 + 0.1j))
        assert special.sph_harm(-6, 5, 0.3, 0.7 + 0.1j) == 0

    def test_real_outside_interval(self):
        # scipy: NaN for |x| > 1 and m != 0, the Legendre polynomial for m = 0
        t = special.lpmv_table(3, 1.5)
        assert np.isnan(t[2, 3 + 1]) and np.isnan(t[3, 3 - 2])
        assert_allclose_c(t[2, 3], 2.875)
        assert np.isnan(special.pi_fun(3, 1, 1.5)) and np.isnan(
            special.tau_fun(3, 1, 1.5)
        )

    def test_pi_poles(self):
        l = np.arange(6)  # noqa: E741
        for x in [1.0, -1.0, 1 + 0j]:
            t = np.asarray(special.pi_fun_table(5, x))
            assert_allclose_c(t[:, 5 + 1], -(x ** (l + 1)) * l * (l + 1) / 2)
            assert_allclose_c(t[1:, 5 - 1], -(x ** (l[1:] + 1)) / 2)
            np.testing.assert_array_equal(np.delete(t, [4, 6], axis=1), 0)

    def test_normalized_no_overflow(self):
        t = np.asarray(special.lpmv_table(200, 0.3, normalized=True))
        assert np.all(np.isfinite(t))
        assert np.isinf(special.lpmv_table(200, 0.3)).any()  # unnormalised overflows
        # N_l^m P_l^m with normalised pi and tau equal N times the plain tables
        norm = np.asarray(special.lpmv_table(8, 0.3, normalized=True)) / np.where(
            special.lpmv_table(8, 0.3) == 0, 1, special.lpmv_table(8, 0.3)
        )
        for f in [special.pi_fun_table, special.tau_fun_table]:
            assert_allclose_c(
                f(8, 0.4 - 0.1j, normalized=True), norm * f(8, 0.4 - 0.1j), rtol=1e-12
            )

    def test_sph_harm_near_pole_accurate(self):
        # |sin theta| instead of sqrt(1 - cos^2): exact at theta = 1e-8
        th = 1e-8
        ref = complex(mpmath.spherharm(2, 1, th, 0.3))
        assert_allclose_c(special.sph_harm(1, 2, 0.3, th), ref, rtol=1e-14)

    def test_sph_harm_conjugation(self):
        _, m, _ = lm_grid(10)
        t = special.sph_harm_table(10, 0.7, 1.1)
        assert_allclose_c(t[:, ::-1], (-1.0) ** m * np.conj(t))

    def test_invalid_lmax(self):
        with pytest.raises(ValueError, match=">= 0"):
            special.lpmv_table(-1, 0.3)
        with pytest.raises(TypeError, match="static"):
            jax.jit(special.lpmv)(1, 2, 0.3)

    @jit_variants
    def test_nmax_zero(self, variant):
        f = variant(lambda x: special.lpmv_table(0, x))
        np.testing.assert_array_equal(f(jnp.array([0.3, 2 + 1j])), [[[1]], [[1]]])


class TestTransformations:
    @pytest.mark.parametrize(
        "fn", [special.lpmv_table, special.pi_fun_table, special.tau_fun_table]
    )
    def test_tables(self, fn):
        rng = np.random.default_rng(4)
        xr = rng.uniform(-0.9, 0.9, (3, 4))
        out = check_transformations(
            fn, (6, xr), static_argnums=0, k_axis_arg=1, check_grads_order=2
        )
        chex.assert_shape(out, (3, 4, 7, 13))
        xc = rng.normal(size=(3, 4)) + 1j * rng.normal(size=(3, 4))
        check_transformations(
            fn, (6, xc), static_argnums=0, k_axis_arg=1, check_grads_order=1
        )

    def test_sph_harm_table(self):
        rng = np.random.default_rng(5)
        th = rng.uniform(0.2, 3.0, (3, 4))  # (K, N)
        ph = rng.uniform(-3, 3, 4)
        check_transformations(
            special.sph_harm_table,
            (5, ph, th),
            static_argnums=0,
            k_axis_arg=2,
            vmap_argnums=2,
            check_grads_order=1,
        )

    def test_grad_finite_at_poles(self):
        for x in [1.0, -1.0]:
            g = jax.grad(lambda x: special.lpmv_table(4, x).sum())(x)
            assert np.isfinite(g)
            g = jax.grad(lambda x: special.pi_fun_table(4, x).sum())(x)
            assert np.isfinite(g)

    def test_grad_value(self):
        # d/dx P_2^0 = 3x
        g = jax.grad(lambda x: special.lpmv(0, 2, x))(0.4)
        assert_allclose_c(g, 1.2)
