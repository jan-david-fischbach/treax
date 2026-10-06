"""Tests for treax.special._bessel_sph (spherical Bessel/Hankel order tables, #22).

References: treams golden data (``bessel_sph``, scipy/AMOS through treams), live
treams (oracle), mpmath (40 digits, cached) and treams' own unit tests
(tests/unit/test_special.py, TestSphericalJn ... TestSphericalHankel2D).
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
    tol,
)

NMAX_MP = 60
TABLES = {
    "jn": special.spherical_jn_table,
    "yn": special.spherical_yn_table,
    "h1": special.spherical_hankel1_table,
    "h2": special.spherical_hankel2_table,
    "jn_d": special.spherical_jn_d_table,
    "yn_d": special.spherical_yn_d_table,
    "h1_d": special.spherical_hankel1_d_table,
    "h2_d": special.spherical_hankel2_d_table,
}
SCALARS = {
    "jn": special.spherical_jn,
    "yn": special.spherical_yn,
    "h1": special.spherical_hankel1,
    "h2": special.spherical_hankel2,
    "jn_d": special.spherical_jn_d,
    "yn_d": special.spherical_yn_d,
    "h1_d": special.spherical_hankel1_d,
    "h2_d": special.spherical_hankel2_d,
}


def _finite_rel_close(actual, desired, rtol, floor=1e-290, ceil=1e300):
    """Relative comparison where the reference is a normal, finite number."""
    a = np.asarray(actual)
    d = np.asarray(desired)
    ok = np.isfinite(d) & (np.abs(d) > floor) & (np.abs(d) < ceil)
    with np.errstate(all="ignore"):
        err = np.where(ok, np.abs(a - d) / np.where(ok, np.abs(d), 1.0), 0.0)
    err = np.where(np.isnan(err), np.inf, err)
    worst = np.unravel_index(np.argmax(err), err.shape)
    assert err.max() <= rtol, (
        f"max rel err {err.max():.3e} > {rtol:.1e} at {worst}: {a[worst]} vs {d[worst]}"
    )
    return err.max()


# ------------------------------------------------------------------ mpmath reference


def sph_bessel_mp(n, z):
    """j, y, h1, h2, j', h1' at 40 digits (DLMF 10.47.3, 10.51.2).

    mpmath's principal branches of sqrt(pi / 2z) and J_{n+1/2}(z) do not combine to
    the single-valued j_n on the negative real axis, so Re z < 0 is mapped with
    DLMF 10.47.16: j_n(-w) = (-1)^n j_n(w), y_n(-w) = (-1)^(n+1) y_n(w),
    h1_n(-w) = (-1)^n h2_n(w).
    """
    flip = mpmath.re(z) < 0
    w = -z if flip else z
    pre = mpmath.sqrt(mpmath.pi / (2 * w))

    def fn(f, m):
        return pre * f(m + mpmath.mpf(1) / 2, w)

    j, y, h1, h2 = (fn(f, n) for f in (mpmath.besselj, mpmath.bessely,
                                       mpmath.hankel1, mpmath.hankel2))  # fmt: skip
    dj = n * j / w - fn(mpmath.besselj, n + 1)
    dh1 = n * h1 / w - fn(mpmath.hankel1, n + 1)
    dh2 = n * h2 / w - fn(mpmath.hankel2, n + 1)
    if not flip:
        return j, y, h1, h2, dj, dh1
    s = (-1) ** n
    return s * j, -s * y, s * h2, s * h1, -s * dj, -s * dh2


def _mp_inputs():
    # same arguments as the golden data (scripts/gen_golden.py: bessel_sph_inputs)
    z = load_golden("bessel_sph")["z"]
    # a few large |Im z| and the regression points of the region rule (#22)
    extra = np.array([90 + 38j, 13 + 41j, 150 + 150j, 300j, 60.5 + 50j, 700 - 300j])
    return np.concatenate([z, extra])


@pytest.fixture(scope="module")
def mp_ref():
    z = _mp_inputs()
    n = np.arange(NMAX_MP + 1)
    out = mp_reference(sph_bessel_mp, n[None, :], z[:, None], dps=40)
    return z, dict(
        zip(
            ["jn", "yn", "h1", "h2", "jn_d", "h1_d"],
            np.moveaxis(out, -1, 0),
            strict=True,
        )
    )


def _envelope(ref, name):
    """|h1| + |h2|: the size of the functions around a zero of j or y."""
    if name.endswith("_d"):
        return np.abs(ref["h1_d"]) + np.abs(2 * ref["jn_d"] - ref["h1_d"])
    return np.abs(ref["h1"]) + np.abs(ref["h2"])


class TestMpmath:
    @pytest.mark.parametrize("name", ["jn", "yn", "h1", "h2", "jn_d", "h1_d"])
    def test_table(self, mp_ref, name):
        # relative error <= 1e-13 except next to zeros of j and y (|f| < 1e-3 of the
        # envelope), where no float evaluation keeps relative accuracy; there the
        # error is bounded relative to the envelope (test_near_zeros)
        z, ref = mp_ref
        out = TABLES[name](NMAX_MP, z)
        chex.assert_shape(out, (z.size, NMAX_MP + 1))
        d = ref[name]
        away = np.abs(d) >= 1e-3 * _envelope(ref, name)
        _finite_rel_close(np.where(away, out, 1.0), np.where(away, d, 1.0), 1e-13)

    @pytest.mark.parametrize("name", ["jn", "yn", "jn_d"])
    def test_near_zeros(self, mp_ref, name):
        z, ref = mp_ref
        out = np.asarray(TABLES[name](NMAX_MP, z))
        env = _envelope(ref, name)
        ok = np.isfinite(env) & (env < 1e300) & (env > 1e-290)
        err = np.abs(out - ref[name])[ok] / env[ok]
        assert err.max() < 1e-14

    def test_region_rule_regressions(self, mp_ref):
        # the spike's "upward j for |z| > nmax" gives 4e-3 at z = 90 + 38i; upward
        # h2 for Im z > 0 gives 1e16 at z = 13 + 41i (ADR-002 amendment, #22)
        z, ref = mp_ref
        sel = np.isin(z, [90 + 38j, 13 + 41j, 150 + 150j, 300j])
        for name in ["jn", "h2", "yn"]:
            out = TABLES[name](NMAX_MP, z[sel])
            _finite_rel_close(out, ref[name][sel], rtol=1e-13)


# ---------------------------------------------------------------------- treams data


class TestGolden:
    # scipy/AMOS (treams) itself deviates from mpmath by up to 7e-11 (jn near its
    # zeros, large |z|), so the comparison uses treams' own test tolerance
    @pytest.mark.parametrize("name", list(TABLES))
    def test_complex(self, name):
        g = load_golden("bessel_sph")
        out = TABLES[name](int(g["nmax"]), g["z"])
        _finite_rel_close(out, g[name], rtol=tol("special.bessel")["rtol"])

    @pytest.mark.parametrize("name", ["jn", "yn", "jn_d", "yn_d"])
    def test_real(self, name):
        g = load_golden("bessel_sph")
        out = TABLES[name](int(g["nmax"]), g["x"])
        assert out.dtype == jnp.float64
        ref = g[f"{name}_real"]
        _finite_rel_close(out, ref, rtol=tol("special.bessel")["rtol"])
        # infinities (y at 0) and NaNs (y' at 0) as in scipy
        np.testing.assert_array_equal(np.isnan(out), np.isnan(ref))
        np.testing.assert_array_equal(out[np.isinf(ref)], ref[np.isinf(ref)])

    @pytest.mark.parametrize("name", list(SCALARS))
    def test_scalar_wrappers(self, name):
        g = load_golden("bessel_sph")
        n = np.arange(int(g["nmax"]) + 1)
        out = SCALARS[name](n, g["z"][:, None])
        _finite_rel_close(out, g[name], rtol=tol("special.bessel")["rtol"])


@pytest.mark.oracle
class TestOracle:
    @pytest.mark.parametrize("name", list(SCALARS))
    def test_random(self, treams, name):
        rng = np.random.default_rng(5)
        z = rng.uniform(0.01, 40, 50) * np.exp(1j * rng.uniform(-np.pi, np.pi, 50))
        n = rng.integers(0, 25, 50)
        ref = getattr(treams.special, _treams_name(name))(n, z)
        _finite_rel_close(SCALARS[name](n, z), ref, rtol=tol("special.bessel")["rtol"])

    def test_negative_real_axis_signed_zero(self, treams):
        # h_n is single-valued: no branch cut, both sides of -x agree with treams
        z = np.array([complex(-2, 0.0), complex(-2, -0.0), -2.0 + 0j])
        for name in ["h1", "h2", "jn", "yn"]:
            ref = getattr(treams.special, _treams_name(name))(3, z)
            _finite_rel_close(SCALARS[name](3, z), ref, rtol=1e-13)


def _treams_name(name):
    return {
        "jn": "spherical_jn",
        "yn": "spherical_yn",
        "h1": "spherical_hankel1",
        "h2": "spherical_hankel2",
        "jn_d": "spherical_jn_d",
        "yn_d": "spherical_yn_d",
        "h1_d": "spherical_hankel1_d",
        "h2_d": "spherical_hankel2_d",
    }[name]


class TestTreamsUnitValues:
    """Values from treams tests/unit/test_special.py (isclose, rel_tol 1e-9)."""

    def test_hankel(self):
        assert_allclose_c(
            special.spherical_hankel1(1, 2 + 1j),
            0.0589704984384257 - 0.1995739736279250j,
            **tol("special.bessel"),
        )
        assert_allclose_c(
            special.spherical_hankel2(1, 2 + 1j),
            1.0624415871431773 + 0.2312289984789762j,
            **tol("special.bessel"),
        )

    def test_hankel_d(self):
        cases = [
            (
                special.spherical_hankel1_d,
                0,
                3,
                -0.3456774997623560 - 0.0629591636023160j,
            ),
            (
                special.spherical_hankel1_d,
                2,
                3 + 4j,
                0.005890898262660627 - 0.003935166138594885j,
            ),
            (
                special.spherical_hankel2_d,
                0,
                3,
                -0.3456774997623560 + 0.0629591636023160j,
            ),
            (
                special.spherical_hankel2_d,
                2,
                3 + 4j,
                2.193962713943190 - 5.312458889454144j,
            ),
        ]
        for f, n, z, ref in cases:
            assert_allclose_c(f(n, z), ref, **tol("special.bessel"))

    def test_jn_yn_types(self):
        assert special.spherical_jn(1, 3.0).dtype == jnp.float64
        assert special.spherical_yn(1, 3.0).dtype == jnp.float64
        assert special.spherical_jn(1, 3 + 0j).dtype == jnp.complex128
        assert special.spherical_hankel1(1, 3.0).dtype == jnp.complex128
        assert special.spherical_jn(1, 3).dtype == jnp.float64  # int argument

    def test_jn_d_at_zero(self):
        # treams TestSphericalJnD.test_zero_arg(_2): scipy's values at z = 0
        np.testing.assert_array_equal(special.spherical_jn_d(3, 0.0), 0.0)
        assert_allclose_c(special.spherical_jn_d(1, 0.0), 1 / 3)


# ----------------------------------------------------------------------- edge cases


class TestEdgeCases:
    @jit_variants
    def test_zero_argument(self, variant):
        n = 5
        j = variant(lambda z: special.spherical_jn_table(n, z))
        np.testing.assert_array_equal(j(0.0), [1, 0, 0, 0, 0, 0])
        np.testing.assert_array_equal(j(0j), [1, 0, 0, 0, 0, 0])
        dj = special.spherical_jn_d_table(n, 0.0)
        np.testing.assert_array_equal(dj, [0, 1 / 3, 0, 0, 0, 0])
        assert np.signbit(dj[0])  # scipy: -0.0
        # scipy: y_n(0) = -inf (real), nan (complex); y_0'(0) = inf, else nan
        np.testing.assert_array_equal(special.spherical_yn_table(n, 0.0), -np.inf)
        assert np.all(np.isnan(special.spherical_yn_table(n, 0j)))
        dy = np.asarray(special.spherical_yn_d_table(n, 0.0))
        assert dy[0] == np.inf and np.all(np.isnan(dy[1:]))
        # treams raises ZeroDivisionError; treax returns NaN (D14)
        for f in ["h1", "h2", "h1_d", "h2_d"]:
            assert np.all(np.isnan(TABLES[f](n, 0.0))), f

    def test_real_infinity(self):
        # scipy: j_n(inf) = y_n(inf) = 0
        for f in [special.spherical_jn_table, special.spherical_yn_table]:
            np.testing.assert_array_equal(f(3, np.array([np.inf, -np.inf])), 0.0)

    def test_nan(self):
        for f in TABLES.values():
            assert np.all(np.isnan(f(3, np.nan)))

    def test_small_argument(self):
        # j_n(z) ~ z^n / (2n+1)!! for |z| << 1; upward recurrence would give 1e243
        z = 1e-6
        out = special.spherical_jn_table(10, z)
        n = np.arange(11)
        dfact = np.array([np.prod(np.arange(2 * k + 1, 0, -2.0)) for k in n])
        assert_allclose_c(
            out, z**n / dfact * (1 - z**2 / (2 * (2 * n + 3))), rtol=1e-14
        )

    def test_nmax_zero_and_one(self):
        z = np.array([0.3 + 0.1j, 5.0, 40 - 3j])
        for name, f in TABLES.items():
            t2 = f(2, z)
            assert_allclose_c(f(0, z), t2[..., :1], rtol=0, atol=0, err_msg=name)
            assert_allclose_c(f(1, z), t2[..., :2], rtol=1e-15, atol=0, err_msg=name)

    def test_symmetries(self):
        rng = np.random.default_rng(3)
        z = rng.normal(size=20) * 5 + 1j * rng.normal(size=20) * 5
        n = np.arange(16)
        sgn = (-1) ** n
        j = special.spherical_jn_table(15, z)
        h1 = special.spherical_hankel1_table(15, z)
        h2 = special.spherical_hankel2_table(15, z)
        y = special.spherical_yn_table(15, z)
        assert_allclose_c(special.spherical_jn_table(15, np.conj(z)), np.conj(j))
        assert_allclose_c(special.spherical_jn_table(15, -z), sgn * j)
        assert_allclose_c(special.spherical_hankel1_table(15, np.conj(z)), np.conj(h2))
        assert_allclose_c(special.spherical_hankel1_table(15, -z), sgn * h2)
        # h1 + h2 = 2 j and h1 - h2 = 2i y, up to eps of the envelope |h1| + |h2|
        env = np.abs(h1) + np.abs(h2)
        assert np.all(np.abs(h1 + h2 - 2 * j) <= 1e-15 * env)
        assert np.all(np.abs(h1 - h2 - 2j * y) <= 1e-15 * env)
        # Wronskian j y' - j' y = 1 / z^2, up to eps of |j y'| + |j' y|
        dj = special.spherical_jn_d_table(15, z)
        dy = special.spherical_yn_d_table(15, z)
        w = j * dy - dj * y
        scale = np.abs(j * dy) + np.abs(dj * y)
        assert np.all(np.abs(w - 1 / z[:, None] ** 2) <= 1e-14 * scale)

    def test_real_equals_complex_on_axis(self):
        x = np.array([-7.5, -0.3, 0.2, 3.0, 25.0, 150.0])
        for name in ["jn", "yn", "jn_d", "yn_d"]:
            real = TABLES[name](20, x)
            cplx = TABLES[name](20, x + 0j)
            assert_allclose_c(real, np.real(cplx), rtol=1e-13, atol=0, err_msg=name)

    def test_invalid_orders(self):
        with pytest.raises(ValueError, match=">= 0"):
            special.spherical_jn(-1, 1.0)
        with pytest.raises(ValueError, match="integers"):
            special.spherical_hankel1(0.5, 1.0)
        with pytest.raises(ValueError, match=">= 0"):
            special.spherical_jn_table(-2, 1.0)
        with pytest.raises(TypeError, match="static"):
            special.spherical_jn_table(2.0, 1.0)
        with pytest.raises(TypeError, match="static"):
            jax.jit(special.spherical_jn)(1, 1.0)

    def test_broadcast_orders(self):
        n = np.array([[0], [3], [7]])
        z = np.array([0.5, 2.0 + 1j, 30.0])
        out = special.spherical_hankel1(n, z)
        chex.assert_shape(out, (3, 3))
        t = special.spherical_hankel1_table(7, z)
        assert_allclose_c(out, t[np.arange(3)[None, :], n], rtol=0, atol=0)


# ------------------------------------------------------------------ transformations


class TestHankelBranches:
    """``h1``/``h2`` skip ``j_n`` when every element is on the decaying side."""

    def test_mixed_equals_separate(self):
        z = np.array([0.5 + 0.2j, 3.0 + 0j, 12.0 - 0.3j, 0.7 - 2.0j, 8 + 1j])
        for table in (special.spherical_hankel1_table, special.spherical_hankel2_table):
            mixed = table(12, z)  # both sides: the j_n branch
            single = np.stack([table(12, zi[None])[0] for zi in z])
            np.testing.assert_allclose(mixed, single, rtol=1e-14)
            np.testing.assert_allclose(jax.jit(table, static_argnums=0)(12, z),
                                       mixed, rtol=1e-14)  # fmt: skip
            vm = jax.vmap(lambda x, t=table: t(12, x))(z[:, None])[:, 0]
            np.testing.assert_allclose(vm, mixed, rtol=1e-14)


class TestTransformations:
    @pytest.mark.parametrize("name", ["jn", "yn", "h1", "h2"])
    def test_table(self, name):
        rng = np.random.default_rng(11)
        z = rng.uniform(0.5, 30, (3, 4)) * np.exp(1j * rng.uniform(-1.4, 1.4, (3, 4)))
        out = check_transformations(
            TABLES[name], (12, z), static_argnums=0, k_axis_arg=1, check_grads_order=1
        )
        chex.assert_shape(out, (3, 4, 13))

    @pytest.mark.parametrize("name", ["jn", "yn"])
    def test_table_real(self, name):
        x = np.random.default_rng(12).uniform(0.3, 20, (3, 5))
        check_transformations(
            TABLES[name], (8, x), static_argnums=0, k_axis_arg=1, check_grads_order=1
        )

    @pytest.mark.parametrize("name", ["jn", "yn", "h1", "h2"])
    def test_jvp_is_derivative_table(self, name):
        z = jnp.array([0.7 + 0.2j, 12.0 - 3j, 55 + 40j])
        dz = jnp.array([1.0 + 0.5j, -0.3j, 2.0])
        _, t = jax.jvp(lambda z: TABLES[name](10, z), (z,), (dz,))
        d = TABLES[name + "_d"](10, z)
        assert_allclose_c(t, d * dz[:, None])

    def test_grad_finite_at_zero(self):
        # j_n is entire: the gradient at z = 0 is j_n'(0), not NaN
        g = jax.grad(lambda x: special.spherical_jn_table(4, x).sum())(0.0)
        assert_allclose_c(g, 1 / 3)
        g2 = jax.grad(jax.grad(lambda x: special.spherical_jn(0, x)))(0.0)
        assert np.isfinite(g2)

    def test_scalar_wrapper_under_jit(self):
        f = jax.jit(lambda z: special.spherical_hankel1(np.array([0, 2, 5]), z))
        z = jnp.array([1.0 + 1j, 2.0, 3.0 - 1j])
        assert_allclose_c(
            f(z), special.spherical_hankel1_table(5, z)[[0, 1, 2], [0, 2, 5]]
        )
