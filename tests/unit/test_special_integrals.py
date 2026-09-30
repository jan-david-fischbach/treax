"""Tests for treax.special.incgamma and incgamma_table (issue #21, [2.4]).

References:

* golden data from treams (``tests/golden/incgamma.npz``, ``scripts/gen_golden.py``):
  ``|z| <= 2`` at the tight tolerance, ``2 < |z| <= 10`` at treams' own 1e-9 (treams'
  downward recursion loses digits beyond, D18);
* the hard-coded values of treams' ``TestIncgamma`` (tests/unit/test_special.py:18-157)
  and ``tests/datadir/test_many.npz``, with treams' own tolerances;
* mpmath (``gammainc``, 30 digits, cached ``tests/golden/mp_*.npz``) at 1e-12 over
  ``|z|`` in ``[1e-3, 150]``, all quadrants, both sides of the cut, orders -40..1 and
  -100..100.
"""

import chex
import jax
import jax.numpy as jnp
import mpmath
import numpy as np
import pytest

from treax import special
from treax.testing import (
    ATOL_ZERO,
    RTOL_TIGHT,
    assert_allclose_c,
    check_transformations,
    jit_variants,
    load_golden,
    mp_reference,
    tol,
)

TOL = tol("special.integrals")  # ceiling (treams' 1e-9); tighter where possible
TIGHT = {"rtol": RTOL_TIGHT, "atol": 0.0}
# Gamma(n, z) of positive integer order is a polynomial times exp(-z) with exact
# zeros (Gamma(2, -1) = 0); golden comparisons get treams' EPSSQ as floor
GOLDEN = {"rtol": RTOL_TIGHT, "atol": ATOL_ZERO}
EPSSQ = 4e-14  # treams tests/unit/test_special.py
EPS = 2e-7


def incgamma_mp(a, x, y, s):
    """mpmath reference; ``s`` picks the side of the cut at ``y == 0`` (no -0)."""
    if y == 0 and x < 0:
        y = s * mpmath.mpf(10) ** -60
    return mpmath.gammainc(a, mpmath.mpc(x, y))


def _mp_table(orders, z):
    z = np.asarray(z)
    side = np.where(np.signbit(z.imag), -1.0, 1.0)
    a = np.asarray(orders, dtype=float)[None, :]
    return mp_reference(incgamma_mp, a, z.real[:, None], z.imag[:, None], side[:, None])


def _polar(n, rmin, rmax, seed):
    rng = np.random.default_rng(seed)
    r = np.exp(rng.uniform(np.log(rmin), np.log(rmax), n))
    return r * np.exp(1j * rng.uniform(-np.pi, np.pi, n))


def _near_cut(rmax, seed):
    """Points near and on the negative real axis, both sides."""
    r = np.geomspace(1, rmax, 12)
    d = np.array([1e-6, 0.02, 0.1, 0.4])
    z = -(r[:, None] * np.exp(1j * d[None, :])).ravel()
    z = np.concatenate([z, np.conj(z), -r + 0j, -r - 0j])
    return z


def _finite_ref(ref):
    return np.isfinite(ref) & (np.abs(ref) > 1e-290) & (np.abs(ref) < 1e290)


class TestGolden:
    @pytest.mark.parametrize("half", [False, True], ids=["int", "half"])
    def test_small(self, half):
        g = load_golden("incgamma")
        key = "half" if half else "int"
        out = special.incgamma_table(-12, 3, g["z_small"], half=half)
        assert_allclose_c(out, g[f"{key}_small"], **GOLDEN)

    @pytest.mark.parametrize("half", [False, True], ids=["int", "half"])
    def test_mid(self, half):
        # treams loses up to 5e-11 (half) / 3e-12 (int) here (downward recursion, D18)
        g = load_golden("incgamma")
        key = "half" if half else "int"
        out = special.incgamma_table(-12, 3, g["z_mid"], half=half)
        assert_allclose_c(out, g[f"{key}_mid"], **TOL)

    @pytest.mark.parametrize("half", [False, True], ids=["int", "half"])
    def test_real(self, half):
        g = load_golden("incgamma")
        key = "half" if half else "int"
        out = special.incgamma_table(-12, 3, g["x_real"], half=half)
        assert out.dtype == jnp.float64
        assert_allclose_c(out, g[f"{key}_real"], **GOLDEN)  # includes D3's NaNs

    def test_zero(self):
        g = load_golden("incgamma")
        for half, key in ((False, "zero_int"), (True, "zero_half")):
            out = special.incgamma_table(-12, 3, jnp.zeros((), complex), half=half)
            assert_allclose_c(out, g[key], **TIGHT)


class TestTreamsHardcoded:
    """treams tests/unit/test_special.py:18-157 (values and tolerances)."""

    # (n, z, value, rtol); treams' test_many (tests/datadir/test_many.npz) first
    CASES = [
        (0, -3 + 0j, -9.933832570625416 - 3.141592653589793j, EPSSQ),
        (0, complex(-3, -0.0), -9.933832570625416 + 3.141592653589793j, EPSSQ),
        (0.5, 1.5, 0.1475825132040965, EPSSQ),
        (0.5, 2 + 4j, -0.01415763494202476 + 0.05873166523866827j, EPSSQ),
        (0.5, -3 + 0j, 1.7724538509055159 - 14.626171384019086j, EPSSQ),
        (0.5, complex(-3, -0.0), 1.7724538509055159 + 14.626171384019086j, EPSSQ),
        (1, 1.5, 0.22313016014842982, EPSSQ),
        (1, 2 + 4j, -0.08846104456538201 + 0.10242208005667372j, EPSSQ),
        (0, 1.5, 0.10001958240663265, EPSSQ),
        (-10, 2 + 4j, -3.1094577033439155e-09 - 9.738493560673314e-10j, 1e-10),
        (0, 2 + 4j, 0.006575211740583065 + 0.02614382370007995j, 1e-10),
        (1, -3, 20.085536923187668, EPSSQ),
        (1, complex(-3, -0.0), 20.085536923187668, EPSSQ),
        (10, 1.5, 362878.5130988457, EPSSQ),
        (10, 2 + 4j, 345166.2033113096 - 45890.997544067905j, EPSSQ),
        (10, -3, 270070.1294691813, EPSSQ),
        (10, complex(-3, -0.0), 270070.1294691813, EPSSQ),
        (-10, 1.5, 0.0003324561166899859, EPSSQ),
        (-10, -3 + 0j, 0.00005342780082756921 - 8.657387162670285e-7j, EPSSQ),
        (-10, complex(-3, -0.0), 0.00005342780082756921 + 8.657387162670285e-7j, EPSSQ),
        (100, 120 - 42j, -4.4658781836612545e156 + 1.1325309029755172e155j, EPS),
        (100, 1e-12 + 1e-3j, 9.332621544394404e155 + 9.901988480274498e-306j, EPSSQ),
        (-100, 42 - 12j, -2.2632633469219943e-185 + 3.010799952817908e-185j, EPS),
        (-100, 1e-2 + 1e-2j, -8.792072241883211e182 + 8.881173950746141e180j, EPS),
        (99.5, 120 - 42j, -3.9035577320280324e155 - 5.255135904002826e154j, EPSSQ),
        (99.5, 1e-8 + 1e-3j, 9.367802114655592e154 + 2.249528564769392e-301j, EPS),
        (-99.5, 42 - 12j, -1.2102237586206635e-184 + 2.1853661691833773e-184j, EPS),
        (-99.5, 1e-2 + 1e-2j, -9.748868790182211e181 - 3.9232159891109815e181j, EPS),
        (4, 0.0, 6.0, 1e-9),
    ]

    @pytest.mark.parametrize("n, z, value, rtol", CASES)
    def test_value(self, n, z, value, rtol):
        out = np.asarray(special.incgamma(n, z))
        # treams' isclose is symmetric; rtol * |value| is equivalent at these rtols
        assert np.abs(out - value) <= rtol * np.abs(value), (out, value)

    def test_zero(self):
        for n in (0, -1):
            for z in (0.0, 0j):
                out = np.asarray(special.incgamma(n, z))
                assert np.isinf(out.real) and out.imag == 0

    def test_error(self):
        # treams raises ValueError for n that is neither integer nor half-integer
        with pytest.raises(ValueError, match="neither integer nor half-integer"):
            special.incgamma(0.4, 1.0)


class TestMpmath:
    @pytest.mark.parametrize("half", [False, True], ids=["int", "half"])
    def test_lattice_range(self, half):
        # the orders the lattice sums need (and more): -40..1, all quadrants
        z = np.concatenate([_polar(150, 1e-3, 150, seed=1 + half), _near_cut(150, 3)])
        orders = np.arange(-40, 2 - half) + 0.5 * half
        ref = _mp_table(orders, z)
        out = np.asarray(special.incgamma_table(-40, 1 - half, z, half=half))
        ok = _finite_ref(ref)
        assert_allclose_c(np.where(ok, out, 0), np.where(ok, ref, 0), **TIGHT)

    @pytest.mark.parametrize("half", [False, True], ids=["int", "half"])
    def test_large_orders(self, half):
        # |n| up to 100 (treams' test_huge/test_tiny): treams itself is off by up to
        # 1e42 here for large |z| (D18)
        z = _polar(30, 1e-3, 150, seed=4 + half)
        z = np.concatenate([z, [120 - 42j, 42 - 12j]])
        orders = np.arange(-100, 101 - half) + 0.5 * half
        ref = _mp_table(orders, z)
        out = np.asarray(special.incgamma_table(-100, 100 - half, z, half=half))
        ok = _finite_ref(ref)
        assert_allclose_c(np.where(ok, out, 0), np.where(ok, ref, 0), **TIGHT)

    def test_scalar_orders(self):
        # single-order calls take the same stable path as the tables
        z = _polar(40, 1e-2, 60, seed=6)
        for n in (-30, -7.5, 0, 0.5, 7, 25.5):
            ref = _mp_table([n], z)[:, 0]
            assert_allclose_c(special.incgamma(n, z), ref, **TIGHT)

    @pytest.mark.oracle
    def test_more_accurate_than_treams(self, treams):
        """D18: treams' downward recursion from n = 0 loses digits for |z| > 2."""
        z = np.array([42 - 12j, 15 + 3j, -20 + 1j])
        n = -30
        ref = _mp_table([n], z)[:, 0]
        ours = np.asarray(special.incgamma(n, z))
        theirs = treams.special.incgamma(n, z)
        assert np.max(np.abs(ours - ref) / np.abs(ref)) < RTOL_TIGHT
        assert np.max(np.abs(theirs - ref) / np.abs(ref)) > 1e-6


@pytest.mark.oracle
class TestOracle:
    @pytest.mark.parametrize("half", [False, True], ids=["int", "half"])
    def test_random(self, treams, half):
        z = np.concatenate([_polar(300, 1e-4, 2.0, seed=7), [-1.5 + 0j, -1.5 - 0j]])
        orders = np.arange(-15, 5) + 0.5 * half
        out = special.incgamma_table(-15, 4, z, half=half)
        assert_allclose_c(out, treams.special.incgamma(orders, z[:, None]), **GOLDEN)
        z = _polar(300, 2.0, 8.0, seed=8)
        out = special.incgamma_table(-15, 4, z, half=half)
        assert_allclose_c(out, treams.special.incgamma(orders, z[:, None]), **TOL)

    def test_real(self, treams):
        x = np.linspace(-6, 8, 57)
        for n in (-3, -0.5, 0, 0.5, 1, 2, 3.5):
            with np.errstate(invalid="ignore"):
                ref = treams.special.incgamma(n, x)
            assert_allclose_c(special.incgamma(n, x), ref, **GOLDEN)


class TestApi:
    def test_orders_and_shape(self):
        z = _polar(12, 0.1, 5, seed=9).reshape(3, 4)
        t = special.incgamma_table(-4, 2, z)
        chex.assert_shape(t, (3, 4, 7))
        th = special.incgamma_table(-4, 2, z, half=True)
        # the scalar API compiles one table per order: check the ends and order 0
        for j, n in [(0, -4), (4, 0), (6, 2)]:
            assert_allclose_c(t[..., j], special.incgamma(n, z), **TIGHT)
            assert_allclose_c(th[..., j], special.incgamma(n + 0.5, z), **TIGHT)

    def test_positive_only_range(self):
        # the internal table always contains order 0 (or 1/2); slicing is exact
        z = _polar(20, 0.1, 30, seed=10)
        assert_allclose_c(
            special.incgamma_table(3, 6, z),
            special.incgamma_table(-2, 6, z)[..., 5:],
            rtol=0,
            atol=0,
        )

    def test_array_orders_broadcast(self):
        n = np.array([[-2.5], [0], [3]])  # (3, 1), mixed integer / half-integer
        z = _polar(5, 0.1, 5, seed=11)  # (5,)
        out = special.incgamma(n, z)
        chex.assert_shape(out, (3, 5))
        for i in range(3):
            assert_allclose_c(out[i], special.incgamma(float(n[i, 0]), z), **TIGHT)

    def test_static_validation(self):
        with pytest.raises(ValueError, match="nmax"):
            special.incgamma_table(2, 1, 1.0)
        with pytest.raises(ValueError, match="static integer"):
            special.incgamma_table(0.5, 1, 1.0)
        with pytest.raises(ValueError, match="static"):
            jax.jit(lambda n, z: special.incgamma(n, z))(1.0, 2.0)
        with pytest.raises(ValueError, match="neither"):
            special.incgamma(np.array([1, 1.25]), 1.0)

    def test_real_quirk(self):
        # D3: real z < 0 gives NaN unless n is a positive integer (treams)
        x = np.array([-2.0])
        assert np.isnan(special.incgamma(0.5, x)[0])
        assert np.isnan(special.incgamma(0, x)[0])
        assert np.isnan(special.incgamma(-3, x)[0])
        assert_allclose_c(special.incgamma(2, x), [-np.exp(2.0)], **TIGHT)
        # the complex value is finite on both sides of the cut
        assert np.all(np.isfinite(special.incgamma(0.5, np.array([-2 + 0j, -2 - 0j]))))


class TestTransformations:
    @jit_variants
    def test_jit(self, variant):
        z = jnp.asarray(_polar(16, 1e-2, 40, seed=12))
        f = variant(lambda z: special.incgamma_table(-6, 2, z, half=True))
        assert_allclose_c(f(z), special.incgamma_table(-6, 2, z, half=True), **TIGHT)

    def test_table(self):
        z = _polar(3 * 5, 0.2, 6, seed=13).reshape(3, 5)  # (K, N)
        out = check_transformations(
            lambda z: special.incgamma_table(-5, 2, z), (z,), k_axis_arg=0
        )
        chex.assert_shape(out, (3, 5, 8))

    @pytest.mark.slow  # eager numerical check_grads; also in test_special_gradients.py
    def test_grads_numerical(self):
        # one point per region: series, continued fraction, near the cut, top series
        z = np.array([0.3 + 0.2j, 5 + 3j, -6 + 0.5j, 0.8 - 1.5j])
        for half in (False, True):
            check_transformations(
                lambda z, h=half: special.incgamma_table(-3, 2, z, half=h),
                (z,),
                check_grads_order=1,
                jit=False,
                vmap=False,
            )

    def test_jvp_value(self):
        z = jnp.array([0.5 + 0.5j, 3 - 2j, -4 + 1j])
        t = jnp.ones_like(z)
        _, d = jax.jvp(lambda z: special.incgamma_table(-2, 2, z), (z,), (t,))
        for j, n in enumerate(range(-2, 3)):
            assert_allclose_c(d[:, j], -(z ** (n - 1)) * jnp.exp(-z), **TIGHT)

    def test_real_grad(self):
        x = jnp.array([0.5, 2.0, 7.0])
        g = jax.vmap(jax.grad(lambda x: special.incgamma(1.5, x)))(x)
        assert_allclose_c(g, -jnp.sqrt(x) * jnp.exp(-x), **TIGHT)

    def test_grad_finite_at_zero_for_positive_orders(self):
        g = jax.grad(lambda x: special.incgamma(2, x))(0.0)
        assert g == 0.0
        g = jax.grad(lambda x: special.incgamma(1, x))(0.0)
        assert g == -1.0
