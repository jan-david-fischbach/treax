"""Tests for treax.special._bessel_cyl (cylindrical Bessel/Hankel order tables, #23).

References: treams golden data (``bessel_cyl``, scipy/AMOS through treams), live
treams (oracle), mpmath (40 digits, cached) and treams' own unit tests
(tests/unit/test_special.py, TestBesselj ... TestHankel2D).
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
    "jv": special.jv_table,
    "yv": special.yv_table,
    "h1": special.hankel1_table,
    "h2": special.hankel2_table,
    "jv_d": special.jv_d_table,
    "yv_d": special.yv_d_table,
    "h1_d": special.hankel1_d_table,
    "h2_d": special.hankel2_d_table,
}
SCALARS = {
    "jv": special.jv,
    "yv": special.yv,
    "h1": special.hankel1,
    "h2": special.hankel2,
    "jv_d": special.jv_d,
    "yv_d": special.yv_d,
    "h1_d": special.hankel1_d,
    "h2_d": special.hankel2_d,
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


def cyl_bessel_mp(m, z):
    """J, Y, H1, H2, J', H1' at 40 digits (DLMF 10.6.1).

    Unlike the spherical case (#22), integer-order J_m is entire (no reflection
    needed) and mpmath's besselj/bessely/hankel1/hankel2 already use the upper-side
    convention on the negative real axis for a (mpmath has no signed) zero imaginary
    part, matching AMOS (D21): no branch mapping is needed here.
    """
    fns = (mpmath.besselj, mpmath.bessely, mpmath.hankel1, mpmath.hankel2)
    j, y, h1, h2 = (f(m, z) for f in fns)
    dj = (mpmath.besselj(m - 1, z) - mpmath.besselj(m + 1, z)) / 2
    dh1 = (mpmath.hankel1(m - 1, z) - mpmath.hankel1(m + 1, z)) / 2
    return j, y, h1, h2, dj, dh1


_MP_DPS = 50  # 40 is not enough: mpmath's own besselj loses digits for tiny |z| at
# moderate order (verified: besselj(17, 0.001) needs dps >= 48 to be stable to 1e-13;
# dps 40 is off by 2.4e-2). This is a limitation of mpmath's internal algorithm, not
# of the golden argument range, so the fixture also compensates for the higher cost
# with fewer points (every other golden argument) rather than dropping tiny |z|.


def _mp_inputs():
    # a subsample of the golden data (scripts/gen_golden.py: bessel_cyl_inputs) to
    # keep the higher dps affordable, plus a few large |Im z| and the region-rule
    # regression points of #22 (same rule and constants: a_m = 2m/z is the same
    # recurrence form as the spherical a_n)
    z = load_golden("bessel_cyl")["z"][::2]
    extra = np.array([90 + 38j, 13 + 41j, 150 + 150j, 300j, 60.5 + 50j, 700 - 300j])
    return np.concatenate([z, extra])


@pytest.fixture(scope="module")
def mp_ref():
    z = _mp_inputs()
    m = np.arange(NMAX_MP + 1)
    out = mp_reference(cyl_bessel_mp, m[None, :], z[:, None], dps=_MP_DPS)
    return z, dict(
        zip(
            ["jv", "yv", "h1", "h2", "jv_d", "h1_d"],
            np.moveaxis(out, -1, 0),
            strict=True,
        )
    )


def _envelope(ref, name):
    """|h1| + |h2|: the size of the functions around a zero of J or Y."""
    if name.endswith("_d"):
        return np.abs(ref["h1_d"]) + np.abs(2 * ref["jv_d"] - ref["h1_d"])
    return np.abs(ref["h1"]) + np.abs(ref["h2"])


def _pad_neg(pos, kind):
    """Extend a 0..nmax array to -nmax..nmax with f_{-m} = (-1)^m f_m."""
    m = np.arange(pos.shape[-1])
    sgn = (-1.0) ** m
    if kind in ("h1", "h2"):
        sgn = sgn.astype(complex)
    neg = (sgn * pos)[..., :0:-1]
    return np.concatenate([neg, pos], axis=-1)


class TestMpmath:
    @pytest.mark.parametrize("name", ["jv", "yv", "h1", "h2", "jv_d", "h1_d"])
    def test_table(self, mp_ref, name):
        # relative error <= 3e-13 (measured 1.7e-13 at J_57(80), after 57 steps of
        # upward recurrence) where |f| >= 1/4 of the envelope |h1| + |h2|. Closer
        # to the zeros of J and Y no float evaluation keeps relative accuracy; there
        # the error relative to the envelope is bounded instead (test_near_zeros),
        # for example J_12(80) = 3.6e-4 (envelope 0.18) is off by 6.9e-13 relative
        z, ref = mp_ref
        out = TABLES[name](NMAX_MP, z)
        chex.assert_shape(out, (z.size, 2 * NMAX_MP + 1))
        d = _pad_neg(ref[name], name)
        away = np.abs(d) >= 0.25 * _pad_neg(_envelope(ref, name), name)
        _finite_rel_close(np.where(away, out, 1.0), np.where(away, d, 1.0), 3e-13)

    @pytest.mark.parametrize("name", ["jv", "yv", "jv_d"])
    def test_near_zeros(self, mp_ref, name):
        z, ref = mp_ref
        out = np.asarray(TABLES[name](NMAX_MP, z))
        env = _pad_neg(_envelope(ref, name), name)
        ok = np.isfinite(env) & (env < 1e300) & (env > 1e-290)
        d = _pad_neg(ref[name], name)
        err = np.abs(out - d)[ok] / env[ok]
        # measured max 2.1e-14 (z = 80, after 60 orders of upward H1 recurrence)
        assert err.max() < 5e-14

    def test_region_rule_regressions(self, mp_ref):
        # same region rule and constants as #22: upward J for |z| > mmax loses
        # accuracy at z = 90 + 38i, upward H2 for Im z > 0 at z = 13 + 41i
        z, ref = mp_ref
        sel = np.isin(z, [90 + 38j, 13 + 41j, 150 + 150j, 300j])
        for name in ["jv", "h2", "yv"]:
            out = TABLES[name](NMAX_MP, z[sel])
            d = _pad_neg(ref[name], name)[sel]
            _finite_rel_close(out, d, rtol=1e-13)


# ---------------------------------------------------------------------- treams data


class TestGolden:
    @pytest.mark.parametrize("name", list(TABLES))
    def test_complex(self, name):
        g = load_golden("bessel_cyl")
        out = TABLES[name](int(g["mmax"]), g["z"])
        _finite_rel_close(out, g[name], rtol=tol("special.bessel")["rtol"])

    @pytest.mark.parametrize("name", ["jv", "yv", "jv_d", "yv_d"])
    def test_real(self, name):
        g = load_golden("bessel_cyl")
        out = TABLES[name](int(g["mmax"]), g["x"])
        assert out.dtype == jnp.float64
        ref = g[f"{name}_real"]
        _finite_rel_close(out, ref, rtol=tol("special.bessel")["rtol"])
        np.testing.assert_array_equal(np.isnan(out), np.isnan(ref))
        np.testing.assert_array_equal(out[np.isinf(ref)], ref[np.isinf(ref)])

    @pytest.mark.parametrize("name", list(SCALARS))
    def test_scalar_wrappers(self, name):
        g = load_golden("bessel_cyl")
        mmax = int(g["mmax"])
        m = np.arange(-mmax, mmax + 1)
        out = SCALARS[name](m, g["z"][:, None])
        _finite_rel_close(out, g[name], rtol=tol("special.bessel")["rtol"])


@pytest.mark.oracle
class TestOracle:
    @pytest.mark.parametrize("name", list(SCALARS))
    def test_random(self, treams, name):
        rng = np.random.default_rng(6)
        z = rng.uniform(0.01, 40, 50) * np.exp(1j * rng.uniform(-np.pi, np.pi, 50))
        m = rng.integers(-25, 25, 50)
        ref = getattr(treams.special, _treams_name(name))(m, z)
        _finite_rel_close(SCALARS[name](m, z), ref, rtol=tol("special.bessel")["rtol"])

    def test_negative_real_axis_signed_zero(self, treams):
        # D21: AMOS ignores the sign of a zero imaginary part on the negative real
        # axis for yv/hankel1/hankel2 (which do have a branch cut there, unlike the
        # spherical Hankel functions of D17); both signs give the upper-side value
        z = np.array([complex(-2, 0.0), complex(-2, -0.0), -2.0 + 0j])
        for name in ["h1", "h2", "jv", "yv"]:
            ref = getattr(treams.special, _treams_name(name))(3, z)
            _finite_rel_close(SCALARS[name](3, z), ref, rtol=1e-13)


def _treams_name(name):
    return {
        "jv": "jv",
        "yv": "yv",
        "h1": "hankel1",
        "h2": "hankel2",
        "jv_d": "jv_d",
        "yv_d": "yv_d",
        "h1_d": "hankel1_d",
        "h2_d": "hankel2_d",
    }[name]


class TestTreamsUnitValues:
    """Values from treams tests/unit/test_special.py (isclose, rel_tol 1e-9)."""

    def test_hankel(self):
        # scipy.special.hankel1(1, 2 + 1j), hankel2(1, 2 + 1j)
        assert_allclose_c(
            special.hankel1(1, 2 + 1j),
            0.19121655078657473 - 0.09624813198824854j,
            **tol("special.bessel"),
        )
        assert_allclose_c(
            special.hankel2(1, 2 + 1j),
            1.3900302343202822 - 0.0636172563473034j,
            **tol("special.bessel"),
        )

    def test_jv_yv_hankel_types(self):
        assert special.jv(1, 3.0).dtype == jnp.float64
        assert special.yv(1, 3.0).dtype == jnp.float64
        assert special.jv(1, 3 + 0j).dtype == jnp.complex128
        assert special.hankel1(1, 3.0).dtype == jnp.complex128
        assert special.jv(1, 3).dtype == jnp.float64  # int argument

    def test_negative_orders(self):
        # J_{-m} = (-1)^m J_m, Y_{-m} = (-1)^m Y_m, H^(1,2)_{-m} = (-1)^m H^(1,2)_m
        z = np.array([2.0 + 1j, -3.0, 5.0])
        for m in [1, 2, 3, 4]:
            sgn = (-1.0) ** m
            for name in ["jv", "yv", "h1", "h2"]:
                assert_allclose_c(
                    SCALARS[name](-m, z), sgn * SCALARS[name](m, z), rtol=1e-14
                )


# ----------------------------------------------------------------------- edge cases


class TestEdgeCases:
    @jit_variants
    def test_zero_argument(self, variant):
        # order axis is m = -3..3; J_0(0) = 1, J_m(0) = 0 (reflected with (-1)^m)
        m = 3
        j = variant(lambda z: special.jv_table(m, z))
        np.testing.assert_array_equal(j(0.0), [-0.0, 0.0, -0.0, 1.0, 0.0, 0.0, 0.0])
        # y_m(0) = -inf, reflected with (-1)^m for negative m
        y = np.asarray(special.yv_table(m, 0.0))
        expect_y = [np.inf, -np.inf, np.inf, -np.inf, -np.inf, -np.inf, -np.inf]
        np.testing.assert_array_equal(y, expect_y)
        # complex z = 0: same (real) infinities, zero imaginary part (never NaN)
        yc = np.asarray(TABLES["yv"](m, 0j))
        np.testing.assert_array_equal(yc.real, expect_y)
        np.testing.assert_array_equal(yc.imag, 0.0)
        for f in ["h1", "h2", "h1_d", "h2_d"]:
            assert np.all(np.isnan(TABLES[f](m, 0.0))), f

    def test_real_negative_axis_yields_nan(self):
        # scipy: y_m(x) = nan for real x < 0 (log singularity), j_m stays real
        out = special.yv_table(4, np.array([-1.0, -5.0]))
        assert np.all(np.isnan(out))
        jout = np.asarray(special.jv_table(4, np.array([-1.0, -5.0])))
        assert np.all(np.isfinite(jout))

    def test_nan(self):
        for f in TABLES.values():
            assert np.all(np.isnan(f(3, np.nan)))

    def test_mmax_zero_and_one(self):
        z = np.array([0.3 + 0.1j, 5.0, 40 - 3j])
        for name, f in TABLES.items():
            t2 = f(2, z)
            assert_allclose_c(f(0, z), t2[..., 2:3], rtol=0, atol=0, err_msg=name)
            assert_allclose_c(f(1, z), t2[..., 1:4], rtol=1e-14, atol=0, err_msg=name)

    def test_symmetries(self):
        rng = np.random.default_rng(4)
        z = rng.normal(size=20) * 5 + 1j * rng.normal(size=20) * 5
        mmax = 15
        j = special.jv_table(mmax, z)
        h1 = special.hankel1_table(mmax, z)
        h2 = special.hankel2_table(mmax, z)
        y = special.yv_table(mmax, z)
        assert_allclose_c(special.jv_table(mmax, np.conj(z)), np.conj(j))
        assert_allclose_c(special.hankel1_table(mmax, np.conj(z)), np.conj(h2))
        # h1 + h2 = 2 j and h1 - h2 = 2i y, up to eps of the envelope |h1| + |h2|
        env = np.abs(h1) + np.abs(h2)
        assert np.all(np.abs(h1 + h2 - 2 * j) <= 1e-14 * env)
        assert np.all(np.abs(h1 - h2 - 2j * y) <= 1e-14 * env)

    def test_real_equals_complex_on_axis(self):
        x = np.array([0.2, 3.0, 25.0, 150.0])  # y is NaN for x < 0 on the real axis
        for name in ["jv", "yv", "jv_d", "yv_d"]:
            real = TABLES[name](20, x)
            cplx = TABLES[name](20, x + 0j)
            assert_allclose_c(real, np.real(cplx), rtol=1e-13, atol=0, err_msg=name)

    def test_invalid_orders(self):
        # unlike the spherical case, negative integer orders are valid (reflection)
        with pytest.raises(ValueError, match="integer"):
            special.jv(0.5, 1.0)
        with pytest.raises(TypeError, match="static"):
            special.jv_table(2.0, 1.0)
        with pytest.raises(ValueError, match=">= 0"):
            special.jv_table(-2, 1.0)
        with pytest.raises(TypeError, match="static"):
            jax.jit(special.jv)(1, 1.0)

    def test_broadcast_orders(self):
        m = np.array([[0], [-3], [7]])
        z = np.array([0.5, 2.0 + 1j, 30.0])
        out = special.hankel1(m, z)
        chex.assert_shape(out, (3, 3))
        t = special.hankel1_table(7, z)
        assert_allclose_c(out, t[np.arange(3)[None, :], m + 7], rtol=0, atol=0)

    def test_large_order(self):
        # large m, moderate |z|: J_m tiny (Miller region), H1_m large
        z = np.array([5.0 + 2j, 40.0])
        m = 80
        jout = np.asarray(special.jv(m, z))
        assert np.all(np.isfinite(jout))
        h1out = np.asarray(special.hankel1(m, z))
        assert np.all(np.isfinite(h1out))


# ------------------------------------------------------------------ transformations


class TestTransformations:
    @pytest.mark.parametrize("name", ["jv", "yv", "h1", "h2"])
    def test_table(self, name):
        rng = np.random.default_rng(13)
        z = rng.uniform(0.5, 30, (3, 4)) * np.exp(1j * rng.uniform(-1.4, 1.4, (3, 4)))
        out = check_transformations(
            TABLES[name], (12, z), static_argnums=0, k_axis_arg=1, check_grads_order=1
        )
        chex.assert_shape(out, (3, 4, 25))

    @pytest.mark.parametrize("name", ["jv", "yv"])
    def test_table_real(self, name):
        x = np.random.default_rng(14).uniform(0.3, 20, (3, 5))
        check_transformations(
            TABLES[name], (8, x), static_argnums=0, k_axis_arg=1, check_grads_order=1
        )

    @pytest.mark.parametrize("name", ["jv", "yv", "h1", "h2"])
    def test_jvp_is_derivative_table(self, name):
        z = jnp.array([0.7 + 0.2j, 12.0 - 3j, 55 + 40j])
        dz = jnp.array([1.0 + 0.5j, -0.3j, 2.0])
        _, t = jax.jvp(lambda z: TABLES[name](10, z), (z,), (dz,))
        d = TABLES[name + "_d"](10, z)
        assert_allclose_c(t, d * dz[:, None])

    def test_grad_finite_away_from_branch_cut(self):
        g = jax.grad(lambda x: special.jv_table(4, x).sum())(3.0)
        assert np.isfinite(g)
        g2 = jax.grad(jax.grad(lambda x: special.jv(0, x)))(2.0)
        assert np.isfinite(g2)

    def test_scalar_wrapper_under_jit(self):
        f = jax.jit(lambda z: special.hankel1(np.array([0, -2, 5]), z))
        z = jnp.array([1.0 + 1j, 2.0, 3.0 - 1j])
        assert_allclose_c(f(z), special.hankel1_table(5, z)[[0, 1, 2], [5, 3, 10]])
