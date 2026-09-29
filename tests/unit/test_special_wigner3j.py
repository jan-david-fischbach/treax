"""Tests for treax.special._wigner3j (Wigner 3j symbols, #25).

References: treams golden data (``wigner3j``), live treams (oracle), exact values from
Racah's formula (DLMF 34.2.4, integer arithmetic) and treams' own unit tests
(tests/unit/test_special.py: TestWigner3j). 3j symbols are static host values, so
there are no gradient or K-axis tests; ``wigner3j`` is checked under ``jax.jit``
with host arguments.
"""

from fractions import Fraction
from math import factorial, isclose

import jax
import jax.numpy as jnp
import mpmath
import numpy as np
import pytest

from treax import special
from treax.testing import assert_allclose_c, load_golden, tol

# 3j symbols are bounded by 1 and come from a short recursion: the tight "special"
# tolerance (rel 1e-12, abs 4e-14) holds against treams and exact values
TOL = tol("special.wigner3j")


def racah(j1, j2, j3, m1, m2, m3):
    """Exact 3j symbol (DLMF 34.2.4) as a float, via integer arithmetic."""
    if (
        m1 + m2 + m3 != 0
        or not abs(j1 - j2) <= j3 <= j1 + j2
        or abs(m1) > j1
        or abs(m2) > j2
        or abs(m3) > j3
    ):
        return 0.0
    f = factorial
    pre = Fraction(
        f(j1 + j2 - j3) * f(j1 - j2 + j3) * f(-j1 + j2 + j3), f(j1 + j2 + j3 + 1)
    )
    pre *= f(j1 + m1) * f(j1 - m1) * f(j2 + m2) * f(j2 - m2) * f(j3 + m3) * f(j3 - m3)
    s = Fraction(0)
    kmin = max(0, j2 - j3 - m1, j1 - j3 + m2)
    kmax = min(j1 + j2 - j3, j1 - m1, j2 + m2)
    for k in range(kmin, kmax + 1):
        s += Fraction(
            (-1) ** k,
            f(k)
            * f(j1 + j2 - j3 - k)
            * f(j1 - m1 - k)
            * f(j2 + m2 - k)
            * f(j3 - j2 + m1 + k)
            * f(j3 - j1 - m2 + k),
        )
    with mpmath.workdps(40):
        root = mpmath.sqrt(mpmath.mpf(pre.numerator) / pre.denominator)
        val = (-1) ** (j1 - j2 - m3) * root * mpmath.mpf(s.numerator) / s.denominator
    return float(val)


def random_args(rng, n, jmax):
    """Physical (j1, j2, j3, m1, m2, m3) with j1, j2 < jmax."""
    b1 = rng.integers(0, jmax, n)
    b2 = rng.integers(0, jmax, n)
    b3 = rng.integers(np.abs(b1 - b2), b1 + b2 + 1)
    a1 = rng.integers(-b1, b1 + 1)
    a2 = rng.integers(np.maximum(-b2, -b3 - a1), np.minimum(b2, b3 - a1) + 1)
    return np.stack([b1, b2, b3, a1, a2, -a1 - a2])


# ---------------------------------------------------------- treams' own unit tests


@pytest.mark.parametrize(
    "args,expected",
    [
        ((0, 0, 0, 0, 0, 0), 1.0),
        ((1, 0, 1, 0, 0, 0), -1 / np.sqrt(3)),
        ((5, 2, 6, 3, -2, -1), np.sqrt(8 / 1001)),
        ((123, 60, 95, -64, 32, 32), -0.007933910368778899),
        ((123, 60, 66, -64, 32, 32), -0.01069952664596778),
        ((43, 61, 21, -1, 12, -11), -0.02786405482897469),
        ((43, 61, 22, -9, -12, 21), -0.00005702392146902575),
        ((4, 4, 1, 1, -1, 0), -1 / (6 * np.sqrt(5))),  # test_divide_by_zero
        ((4, 7, 4, 1, 3, -4), np.sqrt(5 / 858)),  # test_last_init
    ],
)
def test_treams_literals(args, expected):
    # treams uses math.isclose (rel 1e-9)
    assert isclose(float(special.wigner3j(*args)), expected, rel_tol=1e-9)


@pytest.mark.parametrize(
    "args",
    [
        (3, 1, 1, 0, 0, 0),  # test_triangular
        (1, 1, 1, 0, -2, 2),  # test_physical_jm
        (1, 1, 1, 0, 0, 1),  # test_physical_m
        (2, 2, 1, 0, 0, 0),  # test_zero_return (odd j sum, all m = 0)
    ],
)
def test_treams_zeros(args):
    assert float(special.wigner3j(*args)) == 0.0


def test_negative_j_raises():
    # treams: ValueError("j values must be non-negative") (skipped test_error there,
    # but the ufunc does raise)
    with pytest.raises(ValueError, match="non-negative"):
        special.wigner3j(-2, 1, 3, 0, 0, 0)
    with pytest.raises(ValueError, match="non-negative"):
        special.wigner3j_j3(1, -1, 0, 0)


def test_invalid_args():
    with pytest.raises(ValueError, match="integers"):
        special.wigner3j(1.5, 1, 1, 0, 0, 0)
    with pytest.raises(TypeError, match="static"):
        jax.jit(lambda j: special.wigner3j(j, 1, 1, 0, 0, 0))(1)
    for bad in (-1, 1.0, True):
        with pytest.raises(ValueError, match="lmax"):
            special.wigner3j_table(bad)


# ------------------------------------------------------------------------ golden


class TestGolden:
    def test_table(self):
        g = load_golden("wigner3j")
        assert_allclose_c(special.wigner3j_table(int(g["lmax"])), g["table"], **TOL)

    def test_large(self):
        # treams itself is off by up to 5e-11 on this set (D22): compare with it where
        # it agrees with the exact value, and with the exact value everywhere
        g = load_golden("wigner3j")
        args = g["large_args"]
        exact = np.array([racah(*map(int, a)) for a in args.T])
        out = np.asarray(special.wigner3j(*args))
        assert_allclose_c(out, exact, **TOL)
        good = np.abs(g["large"] - exact) <= 1e-14
        assert good.sum() >= 0.95 * good.size
        assert_allclose_c(out[good], g["large"][good], **TOL)


@pytest.mark.oracle
def test_oracle_random():
    treams_special = pytest.importorskip("treams.special")
    args = random_args(np.random.default_rng(1), 300, 120)
    ref = treams_special.wigner3j(*args)
    exact = np.array([racah(*map(int, a)) for a in args.T])
    good = np.abs(ref - exact) <= 1e-14  # see test_more_accurate_than_treams
    assert good.sum() >= 0.95 * good.size
    assert_allclose_c(np.asarray(special.wigner3j(*args))[good], ref[good], **TOL)


def test_more_accurate_than_treams():
    # D22: treams' one-sided Xu recursion runs into the classically forbidden region;
    # verified treams.special.wigner3j(90, 105, 60, 89, -33, -56) = 2.70e-06 and
    # (89, 41, 71, -29, -37, 66) = 1.97e-09
    for args in [(90, 105, 60, 89, -33, -56), (89, 41, 71, -29, -37, 66)]:
        exact = racah(*args)
        assert abs(exact) < 1e-10
        np.testing.assert_allclose(float(special.wigner3j(*args)), exact, rtol=1e-12)


# ------------------------------------------------------------------- exact values


class TestExact:
    def test_small_table(self):
        lmax = 4
        t = special.wigner3j_table(lmax)
        n = 2 * lmax + 1
        ref = np.zeros_like(t)
        for idx in np.ndindex(lmax + 1, lmax + 1, n, n, n):
            j1, j2, j3, i1, i2 = idx
            m1, m2 = i1 - lmax, i2 - lmax
            ref[idx] = racah(j1, j2, j3, m1, m2, -m1 - m2)
        assert_allclose_c(t, ref, **TOL)

    def test_random_large(self):
        args = random_args(np.random.default_rng(2), 150, 60)
        ref = np.array([racah(*map(int, a)) for a in args.T])
        assert_allclose_c(special.wigner3j(*args), ref, **TOL)

    def test_very_large(self):
        # abs error ~1e-16 everywhere; relative 1e-12 down to |x| ~ 1e-60 (deeper in
        # the forbidden tails the rescaled recursion underflows, module docstring)
        args = random_args(np.random.default_rng(4), 60, 300)
        exact = np.array([racah(*map(int, a)) for a in args.T])
        out = np.asarray(special.wigner3j(*args))
        np.testing.assert_allclose(out, exact, rtol=0, atol=1e-15)
        big = np.abs(exact) > 1e-60
        np.testing.assert_allclose(out[big], exact[big], rtol=1e-12)

    def test_j3_range(self):
        j3, vals = special.wigner3j_j3(7, 4, -2, 3)
        np.testing.assert_array_equal(j3, np.arange(3, 12))
        ref = [racah(7, 4, int(j), -2, 3, -1) for j in j3]
        assert_allclose_c(vals, ref, **TOL)
        j3, vals = special.wigner3j_j3(2, 1, 3, 0)
        assert j3.size == 0 and vals.size == 0


# ------------------------------------------------------------------ properties


class TestProperties:
    def test_orthogonality(self):
        # DLMF 34.3.18: sum_{j3, m3} (2 j3 + 1) (j1 j2 j3; m1 m2 m3)
        # (j1 j2 j3; m1' m2' m3) = delta_{m1 m1'} delta_{m2 m2'}
        lmax = 5
        t = special.wigner3j_table(lmax)
        w = 2 * np.arange(2 * lmax + 1) + 1.0
        for j1 in range(lmax + 1):
            for j2 in range(lmax + 1):
                b = t[j1, j2]  # [j3, m1, m2]; m3 = -m1 - m2 is fixed by (m1, m2)
                s = np.einsum("j,jab,jab->ab", w, b, b)
                m = np.arange(-lmax, lmax + 1)
                phys = (np.abs(m)[:, None] <= j1) & (np.abs(m)[None, :] <= j2)
                np.testing.assert_allclose(s, phys.astype(float), atol=1e-13)

    def test_symmetries(self):
        # DLMF 34.3.8-10: odd permutations and m -> -m give (-1)^(j1 + j2 + j3)
        args = random_args(np.random.default_rng(3), 200, 40)
        j1, j2, j3, m1, m2, m3 = args
        v = np.asarray(special.wigner3j(*args))
        sign = (-1.0) ** (j1 + j2 + j3)
        assert_allclose_c(special.wigner3j(j2, j3, j1, m2, m3, m1), v, **TOL)
        assert_allclose_c(special.wigner3j(j2, j1, j3, m2, m1, m3), sign * v, **TOL)
        assert_allclose_c(special.wigner3j(j1, j2, j3, -m1, -m2, -m3), sign * v, **TOL)

    def test_sparse_matches_dense(self):
        lmax = 6
        t = special.wigner3j_table(lmax)
        s = special.wigner3j_sparse(lmax)
        np.testing.assert_array_equal(
            t[s.j1, s.j2, s.j3, s.m1 + lmax, s.m2 + lmax], s.value
        )
        assert np.count_nonzero(t) == s.value.size
        assert np.all(s.value != 0)

    def test_tables_read_only_and_cached(self):
        t = special.wigner3j_table(3)
        assert t is special.wigner3j_table(3)
        with pytest.raises(ValueError):
            t[0, 0, 0, 0, 0] = 1.0
        s = special.wigner3j_sparse(3)
        with pytest.raises(ValueError):
            s.value[0] = 1.0

    def test_selection_rules_zero(self):
        t = special.wigner3j_table(4)
        lmax = 4
        j1, j2, j3, i1, i2 = np.meshgrid(
            *[np.arange(lmax + 1)] * 2,
            np.arange(2 * lmax + 1),
            *[np.arange(2 * lmax + 1)] * 2,
            indexing="ij",
        )
        m1, m2 = i1 - lmax, i2 - lmax
        forbidden = (
            (j3 < np.abs(j1 - j2))
            | (j3 > j1 + j2)
            | (np.abs(m1) > j1)
            | (np.abs(m2) > j2)
            | (np.abs(m1 + m2) > j3)
        )
        assert np.all(t[forbidden] == 0)


# --------------------------------------------------------------- JAX interop


def test_broadcast_and_jit():
    j3 = np.arange(0, 7)
    m = np.array([-1, 0, 1])
    out = special.wigner3j(3, 3, j3[:, None], m, 0, -m)
    assert out.shape == (7, 3)
    assert out.dtype == jnp.float64
    ref = np.array([[racah(3, 3, int(j), m, 0, -m) for m in (-1, 0, 1)] for j in j3])
    assert_allclose_c(out, ref, **TOL)
    # host arguments inside a jitted function are constants
    f = jax.jit(lambda x: x * special.wigner3j(1, 0, 1, 0, 0, 0))
    assert_allclose_c(f(jnp.asarray(2.0)), -2 / np.sqrt(3), **TOL)
