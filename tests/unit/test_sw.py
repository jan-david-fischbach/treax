"""Tests for treax.sw translate / rotate and their matrix forms (#44).

References: treams' tests/unit/test_sw.py TestTranslate / TestRotate (rel 1e-9),
live treams (oracle), and consistency of the matrix forms with the elementwise API
and with composition (rotations, translations).
"""

import jax.numpy as jnp
import numpy as np
import pytest

from treax import special, sw
from treax.testing import check_transformations


def isclose(a, b, rel_tol=1e-9, abs_tol=0.0):
    a = complex(a)
    return abs(a - b) <= max(rel_tol * max(abs(a), abs(b)), abs_tol)


class TestTreamsUnit:
    def test_rotate(self):
        assert isclose(
            sw.rotate(6, 5, 0, 6, 4, 0, 3, 2, 1), 0.049742012840172 - 0.007540365393637j
        )
        assert sw.rotate(8, 7, 1, 6, 5, 0, 4, 3, 2) == 0

    def test_translate_helicity(self):
        assert isclose(
            sw.translate(5, 4, 1, 3, 2, 1, 8, 7, 6),
            0.085624539859945 - 0.149999063169118j,
        )
        assert isclose(
            sw.translate(5, 4, 0, 3, 2, 0, 8, 7, 6, singular=False),
            -0.117145153538869 + 0.042172438021060j,
        )
        assert sw.translate(5, 4, 1, 3, 2, 0, 8, 7, 6) == 0
        assert sw.translate(5, 4, 1, 3, 2, 0, 8, 7, 6, singular=False) == 0
        assert isclose(sw.translate(5, 4, 1, 3, 2, 1, 1e-30j, 7, 6), 0)

    def test_translate_parity(self):
        par = "parity"
        cases = [
            ((5, 4, 1, 3, 2, 1, 8, 7, 6, par), -0.024574996806028 - 0.103410185698746j),
            ((5, 4, 1, 3, 2, 0, 8, 7, 6, par), 0.110199536665973 - 0.046588877470371j),
            (
                (5, 4, 0, 3, 2, 0, 8, 7, 6, par, False),
                -0.0643226105682 - 0.0409001705672j,
            ),
            (
                (5, 4, 1, 3, 2, 0, 8, 7, 6, par, False),
                0.0528225429707 - 0.0830726085883j,
            ),
        ]
        for args, expect in cases:
            assert isclose(sw.translate(*args), expect)
        assert isclose(sw.translate(5, 4, 1, 3, 2, 1, 1e-30j, 7, 6, "parity"), 0)


def _modes(lmax):
    ls, ms = special.vsw_modes(lmax)
    return (np.repeat(ls, 2), np.repeat(ms, 2), np.tile([0, 1], ls.size))


class TestMatrix:
    @pytest.mark.parametrize("poltype", ["helicity", "parity"])
    @pytest.mark.parametrize("singular", [True, False])
    def test_matches_elementwise(self, poltype, singular):
        mo, mi = _modes(3), _modes(2)
        k, r = 1.3, np.array([0.4, -0.7, 0.9])
        mat = sw.translate_matrix(mo, mi, k, r, poltype, singular)
        rs = np.asarray(special.car2sph(r))
        ref = sw.translate(
            mo[0][:, None], mo[1][:, None], mo[2][:, None], mi[0][None], mi[1][None],
            mi[2][None], k * rs[0], rs[1], rs[2], poltype, singular,
        )  # fmt: skip
        np.testing.assert_allclose(mat, ref, rtol=1e-13, atol=1e-15)

    def test_chiral_k_per_polarization(self):
        mo = mi = _modes(2)
        r = np.array([0.4, -0.7, 0.9])
        mat = sw.translate_matrix(mo, mi, jnp.array([1.1, 1.5]), r)
        for p, kk in ((0, 1.1), (1, 1.5)):
            sel = mi[2] == p
            ref = sw.translate_matrix(mo, tuple(v[sel] for v in mi), kk, r)
            np.testing.assert_allclose(mat[:, sel], ref, rtol=1e-14)
        with pytest.raises(ValueError):
            sw.translate_matrix(mo, mi, jnp.array([1.1, 1.5]), r, "parity")

    def test_regular_composition(self):
        # regular translations compose: T(r1 + r2) = T(r2) T(r1) (converges in lmax)
        big = _modes(14)
        small = _modes(2)
        k, r1, r2 = 1.0, np.array([0.1, 0.2, -0.15]), np.array([-0.2, 0.05, 0.1])
        t1 = sw.translate_matrix(big, small, k, r1, singular=False)
        t2 = sw.translate_matrix(small, big, k, r2, singular=False)
        t12 = sw.translate_matrix(small, small, k, r1 + r2, singular=False)
        np.testing.assert_allclose(t2 @ t1, t12, atol=1e-12)

    def test_rotation_unitary(self):
        m = _modes(4)
        rot = np.asarray(sw.rotate_matrix(m, m, 0.3, 1.1, -0.4))
        np.testing.assert_allclose(rot @ rot.conj().T, np.eye(len(m[0])), atol=1e-13)

    def test_k_axis(self):
        mo = mi = _modes(2)
        r = jnp.array([0.4, -0.7, 0.9])
        check_transformations(
            lambda k: sw.translate_matrix(mo, mi, k, r), (jnp.array([0.7, 1.3, 2.0]),),
            k_axis_arg=0,
        )  # fmt: skip

    def test_invalid_modes(self):
        with pytest.raises(ValueError):
            sw.translate_matrix(([0], [0], [0]), _modes(1), 1.0, np.ones(3))
        with pytest.raises(ValueError):
            sw.rotate_matrix(([1], [2], [0]), _modes(1), 0.1)


@pytest.mark.oracle
class TestOracle:
    @pytest.mark.parametrize("poltype", ["helicity", "parity"])
    def test_random(self, poltype):
        tsw = pytest.importorskip("treams.sw")
        rng = np.random.default_rng(44)
        lo, mo, po = _modes(4)
        li, mi, pi = _modes(3)
        b_o, b_i = (slice(None), None), (None, slice(None))
        kr = rng.uniform(0.5, 10, 3) + 1j * rng.uniform(0, 0.5, 3)
        theta, phi = rng.uniform(0, np.pi, 3), rng.uniform(-np.pi, np.pi, 3)
        for kk, t, f in zip(kr, theta, phi, strict=True):
            for singular in (True, False):
                args = (lo[b_o], mo[b_o], po[b_o], li[b_i], mi[b_i], pi[b_i], kk, t, f)
                ours = sw.translate(*args, poltype, singular)
                ref = tsw.translate(*args, poltype, singular)
                np.testing.assert_allclose(ours, ref, rtol=1e-11, atol=1e-13)
            args = (lo[b_o], mo[b_o], po[b_o], li[b_i], mi[b_i], pi[b_i], f, t, 0.7)
            np.testing.assert_allclose(
                sw.rotate(*args), tsw.rotate(*args), rtol=1e-12, atol=1e-14
            )


class TestPeriodicTreamsUnit:
    def test_periodic_to_cw(self):
        expect = -1.1890388773999045e-17 + 0.19418478507072567j
        assert isclose(sw.periodic_to_cw(1, 2, 0, 3, 2, 0, 3, 2), expect, abs_tol=1e-16)
        assert sw.periodic_to_cw(1, 2, 0, 3, -2, 0, 3, 2) == 0
        par = {"poltype": "parity"}
        assert isclose(
            sw.periodic_to_cw(1, 1, 0, 3, 1, 0, 3, 2, **par), -0.15197363286501506
        )
        assert isclose(
            sw.periodic_to_cw(1, 1, 1, 3, 1, 0, 3, 2, **par), -0.02171051898071644
        )
        assert sw.periodic_to_cw(1, 2, 0, 3, -2, 0, 3, 2, **par) == 0

    def test_periodic_to_pw(self):
        expect = -0.021612980340836 + 0.015904360513006j
        assert isclose(sw.periodic_to_pw(1, 2, 3 + 4j, 0, 5, -4, 0, 2), expect)
        assert sw.periodic_to_pw(1, 2, 3 + 4j, 0, 5, -4, 1, 2) == 0
        x = complex(sw.periodic_to_pw(1, 2, 0, 0, 5, -4, 0, 2))
        assert abs(x) > 1e16 and isclose(x.real / x.imag, -1.823529411764707)
        expect = -0.015256789234245 - 0.004449896859988j
        assert isclose(sw.periodic_to_pw(1, 2, -3, 0, 5, -4, 0, 2), expect)
        par = {"poltype": "parity"}
        expect = 0.034026205422735 + 0.009924309914964j
        assert isclose(sw.periodic_to_pw(1, 2, 3, 1, 5, -4, 1, 2, **par), expect)
        expect = -0.049282994656980 - 0.014374206774952j
        assert isclose(sw.periodic_to_pw(1, 2, 3, 1, 5, -4, 0, 2, **par), expect)
        x = complex(sw.periodic_to_pw(1, 2, 0, 1, 5, -4, 1, 2, **par))
        assert abs(x) > 1e16 and isclose(x.real / x.imag, -1.823529411764707)
        expect = -0.562764396508645 + 1.929477930886781j
        assert isclose(sw.periodic_to_pw(1, 2, -3j, 1, 5, -4, 1, 2, **par), expect)


@pytest.mark.oracle
class TestPeriodicOracle:
    @pytest.mark.parametrize("poltype", ["helicity", "parity"])
    def test_random(self, poltype):
        tsw = pytest.importorskip("treams.sw")
        rng = np.random.default_rng(45)
        ls, ms = special.vsw_modes(4)
        for _ in range(4):
            kx, ky = rng.uniform(-2, 2, 2)
            kz = rng.uniform(-2, 2) + 1j * rng.uniform(-0.5, 0.5)
            for p, q in ((0, 0), (1, 1), (0, 1)):
                args = (kx, ky, kz, p, ls, ms, q, 1.7, poltype)
                np.testing.assert_allclose(
                    sw.periodic_to_pw(*args), tsw.periodic_to_pw(*args), rtol=1e-12
                )
                args = (kz.real, ms, p, ls, ms, q, 2.3 + 0.1j, 1.2, poltype)
                np.testing.assert_allclose(
                    sw.periodic_to_cw(*args), tsw.periodic_to_cw(*args), rtol=1e-12
                )


class TestTranslatePeriodic:
    def test_treams_unit(self):
        # treams tests/unit/test_sw.py TestTranslatePeriodic
        res = sw.translate_periodic(
            1, 0, 1, [0, 0, 0], ([1], [0], [1]), in_=([1], [0], [0])
        )
        assert res[0, 0] == 0
        res = sw.translate_periodic(
            [1, 2], [0, 0], np.eye(2), [0, 0, 0], ([2], [-1], [0])
        )
        assert isclose(res[0, 0], 14.70796326794897 - 258.1708025505043j)
        res = sw.translate_periodic(
            1, [0, 0, 0], np.eye(3), [0, 0, 0], ([3], [3], [0]), poltype="parity"
        )
        assert isclose(res[0, 0], -1 + 668.66039240j)
        res = sw.translate_periodic(
            [1, 1], [0, 0], np.eye(2), [0, 0, 0], ([1], [0], [0]), in_=([2], [0], [1]),
            poltype="parity",
        )  # fmt: skip
        assert res[0, 0] == 0

    def test_errors(self):
        with pytest.raises(ValueError):
            sw.translate_periodic(1, 0, 1, [0, 0, 0], ([1], [0]))


@pytest.mark.oracle
class TestTranslatePeriodicOracle:
    @pytest.mark.parametrize(
        ("ks", "kpar", "a", "poltype"),
        [
            ([1.1, 1.4], [0.1, 0.2], [[1.2, 0], [0.3, 1.1]], "helicity"),
            (1.3, 0.2, 1.5, "parity"),
            (1.2, [0.1, 0.2, 0.1], np.eye(3) * 1.3, "helicity"),
        ],
    )
    def test_random(self, ks, kpar, a, poltype):
        tsw = pytest.importorskip("treams.sw")
        ls, ms = special.vsw_modes(2)
        ls, ms = np.tile(ls, 4), np.tile(ms, 4)
        ps = np.repeat([0, 1, 0, 1], ls.size // 4)
        pos = np.repeat([0, 0, 1, 1], ls.size // 4)
        rs = np.array([[0, 0, 0], [0.2, 0.1, 0.3]])
        modes = (pos, ls, ms, ps)
        ours = np.asarray(
            sw.translate_periodic(ks, kpar, a, rs, modes, poltype=poltype)
        )
        ref = tsw.translate_periodic(ks, kpar, a, rs, modes, poltype=poltype)
        assert np.abs(ours - ref).max() <= 1e-12 * np.abs(ref).max()
