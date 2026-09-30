"""Tests for treax.cw (#46): translate, rotate, to_sw, periodic_to_pw,
translate_periodic.

References: treams' tests/unit/test_cw.py (ported, rel 1e-9) and live treams
(oracle, random inputs).
"""

import numpy as np
import pytest
import scipy.special as sc

from treax import cw


def isclose(a, b, rel_tol=1e-9, abs_tol=0.0):
    a = complex(a)
    return abs(a - b) <= max(rel_tol * max(abs(a), abs(b)), abs_tol)


class TestTreamsUnit:
    def test_periodic_to_pw(self):
        expect = 2 * np.power((-5 - 6j) / np.sqrt(61), 3) / 10
        assert isclose(cw.periodic_to_pw(6, -5, 4, 1, 4, 3, 1, 2), expect)
        assert isclose(cw.periodic_to_pw(6, 0, 4, 1, 4, 3, 1, 2), 5e19 + 5e19j)
        assert cw.periodic_to_pw(6, 5j, 4, 1, 4, 3, 0, 2) == 0

    def test_rotate(self):
        assert isclose(cw.rotate(3, 2, 1, 3, 2, 1, 4), np.exp(-8j))
        assert cw.rotate(3, 2, 1, 2, 2, 1, 4) == 0

    def test_to_sw(self):
        assert isclose(cw.to_sw(4, 3, 1, 2, 3, 1, 5), -2.481668635232552j)
        assert cw.to_sw(4, 3, 1, 2, 2, 1, 5) == 0
        assert cw.to_sw(4, 3, 1, 2, 3, 0, 5) == 0
        par = {"poltype": "parity"}
        assert isclose(cw.to_sw(4, 3, 1, 2, 3, 1, 5, **par), 1.063572272242522j)
        assert cw.to_sw(4, 3, 1, 2, 2, 1, 5, **par) == 0
        assert isclose(cw.to_sw(4, 3, 1, 2, 3, 0, 5, **par), -3.545240907475074j)
        assert cw.to_sw(4, 3, 1, 2, 2, 0, 5, **par) == 0

    def test_translate(self):
        expect = sc.hankel1(-4, 4) * np.exp(-2j)
        assert isclose(cw.translate(3, 2, 1, 3, -2, 1, 4, 5, 6), expect)
        assert cw.translate(3, 2, 0, 0, 2, 1, 4 + 1j, 5, 6) == 0
        assert cw.translate(3, 2, 0, 0, 2, 1, 0, 5, 0) == 0
        expect = sc.jv(-4, 4) * np.exp(-2j)
        assert isclose(cw.translate(3, 2, 1, 3, -2, 1, 4, 5, 6, singular=False), expect)
        assert cw.translate(3, 2, 0, 0, 2, 1, 4 + 1j, 5, 6, singular=False) == 0

    def test_translate_periodic(self):
        res = cw.translate_periodic(1, 0, 2, [0, 0, 0], ([0], [0], [0]))
        assert isclose(res[0, 0], 0.76102358j, 1e-8)
        res = cw.translate_periodic([1, 2], 0, 2, [0, 0, 0], ([1], [3], [1]))
        assert isclose(res[0, 0], -0.42264973081037416 + 0.30599871466756257j)
        a2 = [[2, 0], [0, 2]]
        res = cw.translate_periodic([1, 1], [0, 1], a2, [0, 0, 0], ([0], [0], [0]))
        assert isclose(res[0, 0], -1.0 + 0.28364898j, 1e-8)

    def test_errors(self):
        with pytest.raises(ValueError):
            cw.translate_periodic(1, 0, 2, [0, 0, 0], ([0], [0]))
        with pytest.raises(ValueError):
            cw.to_sw(4, 3, 1, 2, 3, 1, 5, poltype="foo")


@pytest.mark.oracle
class TestOracle:
    def test_random(self):
        tcw = pytest.importorskip("treams.cw")
        rng = np.random.default_rng(46)
        ms = np.arange(-3, 4)
        b = (slice(None), None)
        for _ in range(3):
            kz, krr = rng.uniform(-1, 1), rng.uniform(0.5, 8) + 1j * rng.uniform(0, 0.3)
            phi, z = rng.uniform(-np.pi, np.pi), rng.uniform(-1, 1)
            for singular in (True, False):
                args = (kz, ms[b], 1, kz, ms[None], 1, krr, phi, z, singular)
                np.testing.assert_allclose(
                    cw.translate(*args), tcw.translate(*args), rtol=1e-11, atol=1e-13
                )
            ls = np.arange(1, 6)
            for poltype in ("helicity", "parity"):
                for p, q in ((0, 0), (1, 1), (0, 1)):
                    args = (ls[b], ms[None], p, kz, ms[None], q, 1.7 + 0.1j, poltype)
                    ref = tcw.to_sw(*args)
                    ok = np.abs(ms[None]) <= ls[b]
                    np.testing.assert_allclose(
                        np.where(ok, cw.to_sw(*args), 0), np.where(ok, ref, 0),
                        rtol=1e-12, atol=1e-14,
                    )  # fmt: skip
            args = (0.3, rng.uniform(-2, 2) + 0.2j, kz, 1, kz, ms, 1, 1.5)
            np.testing.assert_allclose(
                cw.periodic_to_pw(*args), tcw.periodic_to_pw(*args), rtol=1e-13
            )
        out = (
            np.array([0.0, 0.0, 0.2, 0.2]),
            np.array([-1, 1, 0, 2]),
            np.array([0, 1, 1, 0]),
        )
        rs = np.array([0.1, -0.2, 0.3])
        for ks, kpar, a in (
            (1.3, 0.2, 1.5),
            ([1.2, 1.6], [0.1, 0.3], [[1.5, 0.2], [0, 1.2]]),
        ):
            ours = cw.translate_periodic(ks, kpar, a, rs, out)
            ref = tcw.translate_periodic(ks, kpar, a, rs, out)
            scale = np.abs(ref).max()
            assert np.abs(ours - ref).max() <= 1e-10 * scale
