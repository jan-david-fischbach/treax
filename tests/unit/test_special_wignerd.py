"""Tests for treax.special._wignerd (Wigner small-d and D matrices, #26).

References: exact values from the explicit sum (60 digits, cached
``tests/golden/mp_wignerd_exact_*.npz``), treams golden data (``wignerd``), live treams
(oracle) and treams' own unit tests (tests/unit/test_special.py: TestWignerD).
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

TOL = tol("special.wignerd")
# comparisons with treams: its Dachsel recursion is off by up to 4e-13 absolute
# (2e-10 relative) already at l = 16 (D26), treax by < 5e-14 from the exact values;
# treams' own tests use rel 1e-9
TOL_TREAMS = dict(rtol=1e-9, atol=1e-12)


def wignerd_exact(l, m, k, theta):  # noqa: E741
    """d^l_{mk}(theta) by the explicit sum (treams' / Wikipedia's convention)."""
    c, s = mpmath.cos(theta / 2), mpmath.sin(theta / 2)
    f = mpmath.factorial
    pre = mpmath.sqrt(f(l + m) * f(l - m) * f(l + k) * f(l - k))
    tot = 0
    for j in range(max(0, k - m), min(l + k, l - m) + 1):
        tot += (
            (-1) ** (m - k + j)
            * c ** (2 * l + k - m - 2 * j)
            * s ** (m - k + 2 * j)
            / (f(l + k - j) * f(j) * f(m - k + j) * f(l - m - j))
        )
    return pre * tot


def lmk_grid(lmax):
    l = np.arange(lmax + 1)[:, None, None]  # noqa: E741
    m = np.arange(-lmax, lmax + 1)[:, None]
    return l, m, m.T


# ---------------------------------------------------------- treams' own unit tests


@pytest.mark.parametrize(
    "args,expected",
    [
        ((1, 0, 2, 0), 0),  # test_warning: |k| > l
        ((1, 0, 0, 0), 1),
        ((1, 1, 0, 2 * np.pi), 0),
        ((2, 1, -1, np.pi), -1),
        ((2, 1, 0, 2 * np.pi), 0),
        ((2, 0, -2, np.pi + 1e-18), 0),  # test_11
    ],
)
def test_treams_exact(args, expected):
    assert complex(special.wignersmalld(*args)) == expected


@pytest.mark.parametrize(
    "args,expected",
    [
        ((4, 3, 2, 1), -0.07526360176530718),
        ((16, 8, -4, 2), -0.06370185806824848),
        ((15, -7, -4, 4), -0.3126274668164052),
        ((2, -1, 1, 6), 0.05815816395893696),
        ((2, 0, -2, 7 + 1j), 0.14867417641112 + 1.1000641894940703j),
    ],
)
def test_treams_literals(args, expected):
    out = complex(special.wignersmalld(*args))
    assert abs(out - expected) <= 1e-9 * abs(expected)  # treams: math.isclose


@pytest.mark.parametrize(
    "theta,expected",
    [
        (2.0, -0.0011756123083512 - 0.2656305961739311j),
        (2j, -250.9892374159303 + 1.1108134417492j),
    ],
)
def test_treams_wignerd(theta, expected):
    out = complex(special.wignerd(4, 2, 3, 1.0, theta, 3.0))
    assert abs(out - expected) <= 1e-9 * abs(expected)


def test_invalid():
    # treams raises ValueError for l < 0 (its test is skipped, the ufunc does raise)
    with pytest.raises(ValueError):
        special.wignersmalld(-1, 0, 0, 0.3)
    with pytest.raises(ValueError):
        special.wignersmalld(1.5, 0, 0, 0.3)
    with pytest.raises(TypeError):
        jax.jit(lambda l: special.wignersmalld(l, 0, 0, 0.3))(1)  # noqa: E741
    with pytest.raises(ValueError):
        special.wignersmalld_table(-1, 0.3)


# ------------------------------------------------------------------- exact values

LMAX_EXACT = 60
THETAS = np.array([1e-3, 0.3, 1.0, 1.57, 2.5, np.pi - 1e-3, 4.0, 5.9])


def _exact_sample():
    rng = np.random.default_rng(26)
    shape = (LMAX_EXACT + 1, 121, 121)
    l, m, k = (np.broadcast_to(a, shape) for a in lmk_grid(60))  # noqa: E741
    inside = np.argwhere((np.abs(m) <= l) & (np.abs(k) <= l))
    pick = inside[rng.choice(len(inside), 120, replace=False)]
    return pick[:, 0], pick[:, 1] - LMAX_EXACT, pick[:, 2] - LMAX_EXACT


@pytest.fixture(scope="module")
def exact():
    l, m, k = _exact_sample()  # noqa: E741
    ref = mp_reference(
        wignerd_exact, l[None, :], m[None, :], k[None, :], THETAS[:, None], dps=60
    )
    return (l, m, k), ref.real


class TestExact:
    def test_table_l60(self, exact):
        # stable up to l = 60: 1e-14 absolute (|d| <= 1) and 1e-12 relative down to
        # the tiny tails near theta = 0, pi (below ~1e-200 the start value
        # c cos^p sin^q can underflow to 0)
        (l, m, k), ref = exact  # noqa: E741
        tab = np.asarray(special.wignersmalld_table(LMAX_EXACT, THETAS))
        out = tab[:, l, m + LMAX_EXACT, k + LMAX_EXACT]
        assert np.abs(out - ref).max() < 5e-14
        ok = np.abs(ref) > 1e-200
        assert (np.abs(out - ref)[ok] / np.abs(ref[ok])).max() < 1e-12

    def test_scalar(self, exact):
        (l, m, k), ref = exact  # noqa: E741
        out = special.wignersmalld(l[None, :], m[None, :], k[None, :], THETAS[:, None])
        assert np.abs(np.asarray(out) - ref).max() < 5e-14

    def test_complex_theta(self):
        for theta in [0.3 + 0.2j, 2 - 0.5j, 1j, -0.7j]:
            tab = np.asarray(special.wignersmalld_table(12, theta))
            for l, m, k in [(12, 3, -7), (5, 5, -5), (9, 0, 2), (1, 1, 0)]:  # noqa: E741
                with mpmath.workdps(40):
                    ref = complex(wignerd_exact(l, m, k, mpmath.mpc(theta)))
                out = tab[l, m + 12, k + 12]
                assert abs(out - ref) <= 1e-13 * abs(ref), (theta, l, m, k)

    def test_orthogonal(self):
        tab = np.asarray(special.wignersmalld_table(LMAX_EXACT, 1.234))
        for l in (1, 10, 40, 60):  # noqa: E741
            d = tab[l, 60 - l : 61 + l, 60 - l : 61 + l]
            np.testing.assert_allclose(d @ d.T, np.eye(2 * l + 1), atol=2e-13)


@pytest.mark.oracle
def test_more_accurate_than_treams(exact):
    # D26: treams' Dachsel recursion in m loses up to 1e-3 absolute at l ~ 60
    treams_special = pytest.importorskip("treams.special")
    (l, m, k), ref = exact  # noqa: E741
    theirs = treams_special.wignersmalld(
        l[None, :], m[None, :], k[None, :], THETAS[:, None]
    )
    assert np.abs(theirs - ref).max() > 1e-8


# ------------------------------------------------------------------- treams data


class TestGolden:
    def test_real(self):
        g = load_golden("wignerd")
        out = special.wignersmalld_table(int(g["lmax"]), g["theta"])
        assert_allclose_c(out, g["d"], **TOL)

    def test_complex(self):
        g = load_golden("wignerd")
        out = special.wignersmalld_table(int(g["lmax"]), g["theta_c"])
        assert_allclose_c(out, g["d_c"], **TOL)

    def test_wignerd(self):
        g = load_golden("wignerd")
        out = special.wignerd_table(int(g["lmax"]), g["phi"], g["theta"], g["psi"])
        assert_allclose_c(out, g["D"], **TOL)


@pytest.mark.oracle
def test_oracle_random():
    treams_special = pytest.importorskip("treams.special")
    rng = np.random.default_rng(7)
    theta = np.concatenate([rng.uniform(-7, 7, 20), [0.0, np.pi, 2 * np.pi, -np.pi]])
    l, m, k = lmk_grid(16)  # noqa: E741
    ref = treams_special.wignersmalld(l, m, k, theta[:, None, None, None])
    assert_allclose_c(special.wignersmalld_table(16, theta), ref, **TOL_TREAMS)


# ------------------------------------------------------------------ properties


class TestProperties:
    def test_shape_and_dtype(self):
        t = special.wignersmalld_table(5, np.zeros((3, 2)))
        chex.assert_shape(t, (3, 2, 6, 11, 11))
        assert t.dtype == jnp.float64
        assert special.wignersmalld_table(2, 0.3 + 0j).dtype == jnp.complex128
        assert special.wignerd_table(2, 0.1, 0.3, 0.2).dtype == jnp.complex128

    def test_outside_zero(self):
        t = np.asarray(special.wignersmalld_table(6, 0.7))
        l, m, k = lmk_grid(6)  # noqa: E741
        out = (np.abs(m) > l) | (np.abs(k) > l)
        assert np.all(t[np.broadcast_to(out, t.shape)] == 0)

    def test_symmetries(self):
        # d^l_{mk}(-theta) = d^l_{km}(theta) = (-1)^(m-k) d^l_{mk}(theta)
        th = 0.83
        t = np.asarray(special.wignersmalld_table(10, th))
        tn = np.asarray(special.wignersmalld_table(10, -th))
        m = np.arange(-10, 11)
        sign = (-1.0) ** (m[:, None] - m[None, :])
        assert_allclose_c(tn, np.swapaxes(t, -1, -2), rtol=1e-13, atol=1e-15)
        assert_allclose_c(tn, sign * t, rtol=1e-13, atol=1e-15)

    def test_wignerd_phases(self):
        phi, theta, psi = 0.4, 1.1, -2.3
        big = np.asarray(special.wignerd_table(4, phi, theta, psi))
        d = np.asarray(special.wignersmalld_table(4, theta))
        m = np.arange(-4, 5)
        ref = np.exp(-1j * m[:, None] * phi) * d * np.exp(-1j * m[None, :] * psi)
        assert_allclose_c(big, ref, rtol=1e-14, atol=0)
        assert complex(special.wignerd(3, -2, 1, phi, theta, psi)) == pytest.approx(
            big[3, 2, 5], rel=1e-14
        )


class TestTransformations:
    @jit_variants
    def test_jit(self, variant, exact):
        (l, m, k), ref = exact  # noqa: E741
        tab = variant(lambda th: special.wignersmalld_table(LMAX_EXACT, th))(THETAS)
        out = np.asarray(tab)[:, l, m + LMAX_EXACT, k + LMAX_EXACT]
        assert np.abs(out - ref).max() < 5e-14

    def test_k_axis_vmap(self):
        theta = jnp.linspace(0.1, 3.0, 6).reshape(3, 2)
        full = special.wignersmalld_table(8, theta)
        each = jax.vmap(lambda t: special.wignersmalld_table(8, t))(theta.ravel())
        assert_allclose_c(full.reshape(each.shape), each, rtol=0, atol=1e-15)

    def test_grad(self):
        # d/dtheta d^l_{mk} against central differences, and finite at theta = 0
        f = lambda th: special.wignersmalld_table(6, th)  # noqa: E731
        th = 0.9
        _, tan = jax.jvp(f, (jnp.asarray(th),), (jnp.asarray(1.0),))
        h = 1e-6
        fd = (f(th + h) - f(th - h)) / (2 * h)
        assert_allclose_c(tan, fd, rtol=1e-6, atol=1e-8)
        g = jax.grad(lambda t: special.wignersmalld(4, 1, -2, t))(0.0)
        assert np.isfinite(float(g))
        assert isclose(
            float(jax.grad(lambda t: special.wignersmalld(1, 0, 0, t))(0.5)),
            -np.sin(0.5),
            rel_tol=1e-13,
        )
