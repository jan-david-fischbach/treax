"""Tests for the lattice sum assembly and treams-compatible API (#41).

Ports treams' tests/unit/test_lattice_module.py (TestLSum*, rel 1e-6; the TestDSum*
classes belong to #42), plus dispatchers, invalid modes, table/scalar consistency and
live comparisons with treams (oracle).
"""

import numpy as np
import pytest

from treax import lattice

# (treams test, function, args, expected, rel tol); ported verbatim with ast from
# treams tests/unit/test_lattice_module.py. Expected 0 means an exact zero.
TREAMS_CASES = [
    (
        "TestLSumSW1d.test",
        "lsumsw1d",
        (
            7,
            2,
            -0.2,
            1.1,
            0.5,
            0,
        ),
        7933.055199668467 + 118032.50658666379j,
        1e-06,
    ),
    (
        "TestLSumSW1d.test_origin",
        "lsumsw1d",
        (
            0,
            1 + 0.1j,
            -0.2,
            1.1,
            0,
            0,
        ),
        0.46956307915218665 - 0.06082398908132698j,
        1e-06,
    ),
    (
        "TestLSumSW1d.test_zero",
        "lsumsw1d",
        (
            1,
            2,
            0,
            1,
            0.5,
            0,
        ),
        0,
        0,
    ),
    (
        "TestLSumSW1d.test_beta_zero_even",
        "lsumsw1d",
        (
            4,
            2,
            0,
            1.1,
            0.5,
            0,
        ),
        0.453184295682506 - 136.37405323742743j,
        1e-06,
    ),
    (
        "TestLSumSW1d.test_beta_zero_odd",
        "lsumsw1d",
        (
            3,
            2,
            0,
            1.1,
            0.5,
            0,
        ),
        9.949637075241129e-08 + 6.188903717006807j,
        1e-06,
    ),
    (
        "TestLSumCW1d.test",
        "lsumcw1d",
        (
            -7,
            2,
            -0.2,
            1.1,
            0.5,
            0,
        ),
        -1905.5519170004113 - 22107.5787204855j,
        1e-06,
    ),
    (
        "TestLSumCW1d.test_origin",
        "lsumcw1d",
        (
            0,
            1 + 0.1j,
            -0.2,
            1.1,
            0,
            0,
        ),
        0.9012865303927504 + 0.9760354794296119j,
        1e-06,
    ),
    (
        "TestLSumCW1d.test_zero",
        "lsumcw1d",
        (
            1,
            2,
            0,
            1,
            0.5,
            0,
        ),
        0,
        0,
    ),
    (
        "TestLSumCW1d.test_beta_zero_even",
        "lsumcw1d",
        (
            4,
            2,
            0,
            1.1,
            0.5,
            0,
        ),
        0.9090909089382382 - 51.211404621440536j,
        1e-06,
    ),
    (
        "TestLSumCW1d.test_beta_zero_odd",
        "lsumcw1d",
        (
            3,
            2,
            0,
            1.1,
            0.5,
            0,
        ),
        -2.377282713998203e-10 + 2.306034974211807j,
        1e-06,
    ),
    (
        "TestLSumSW2d.test",
        "lsumsw2d",
        (
            7,
            3,
            2,
            [0.1, 0.2],
            1.1 * np.eye(2),
            [0.2, 0],
            0,
        ),
        51.04558205 - 68859783.71895242j,
        1e-06,
    ),
    (
        "TestLSumSW2d.test_origin",
        "lsumsw2d",
        (
            0,
            0,
            1 + 0.1j,
            [0.1, 0.2],
            1.1 * np.eye(2),
            [0, 0],
            0,
        ),
        1.2763907 + 0.65148623j,
        1e-06,
    ),
    (
        "TestLSumSW2d.test_zero",
        "lsumsw2d",
        (
            7,
            4,
            2,
            [0.1, 0.2],
            1.1 * np.eye(2),
            [0, 0],
            0,
        ),
        0,
        0,
    ),
    (
        "TestLSumSW2d.test_zero_2",
        "lsumsw2d",
        (
            7,
            3,
            2,
            [0, 0],
            1.1 * np.eye(2),
            [0, 0],
            0,
        ),
        0,
        0,
    ),
    (
        "TestLSumSW2d.test_beta_zero",
        "lsumsw2d",
        (
            6,
            0,
            2,
            [0, 0],
            1.1 * np.eye(2),
            [0.2, 0],
            0,
        ),
        -1.33422509 + 2031448.8128476j,
        1e-06,
    ),
    (
        "TestLSumSW2d.test_beta_zero_odd",
        "lsumsw2d",
        (
            7,
            3,
            2,
            [0, 0],
            1.1 * np.eye(2),
            [0.2, 0],
            0,
        ),
        0.00296384 - 68859750.95204805j,
        1e-06,
    ),
    (
        "TestLSumCW2d.test",
        "lsumcw2d",
        (
            -7,
            2,
            [0.1, 0.2],
            1.1 * np.eye(2),
            [0.2, 0],
            0,
        ),
        72.4265408 - 18023963.86399937j,
        1e-06,
    ),
    (
        "TestLSumCW2d.test_origin",
        "lsumcw2d",
        (
            7,
            1 + 0.1j,
            [0.1, 0.2],
            1.1 * np.eye(2),
            [0, 0],
            0,
        ),
        1856.54740513 + 8265.31298836j,
        1e-06,
    ),
    (
        "TestLSumCW2d.test_zero",
        "lsumcw2d",
        (
            7,
            2,
            [0, 0],
            1.1 * np.eye(2),
            [0, 0],
            0,
        ),
        0,
        0,
    ),
    (
        "TestLSumCW2d.test_beta_zero",
        "lsumcw2d",
        (
            0,
            2,
            [0, 0],
            1.1 * np.eye(2),
            [0.2, 0],
            0,
        ),
        3.4057753716089e-07 + 0.4974331386852614j,
        1e-06,
    ),
    (
        "TestLSumCW2d.test_beta_zero_odd",
        "lsumcw2d",
        (
            7,
            2,
            [0, 0],
            1.1 * np.eye(2),
            [0.2, 0],
            0,
        ),
        0.00013173070560507455 + 18023975.612865075j,
        1e-06,
    ),
    (
        "TestLSumSW3d.test",
        "lsumsw3d",
        (
            7,
            3,
            2,
            [0.1, 0.2, -0.3],
            1.1 * np.eye(3),
            [0.2, -0.3, 0.4],
            0,
        ),
        -5410.987286636962 + 26890.112935162313j,
        1e-06,
    ),
    (
        "TestLSumSW3d.test_origin",
        "lsumsw3d",
        (
            0,
            0,
            1 + 0.1j,
            [0.1, 0.2, -0.3],
            1.1 * np.eye(3),
            [0, 0, 0],
            0,
        ),
        0.7797387103128192 + 3.546723626318176j,
        1e-06,
    ),
    (
        "TestLSumSW3d.test_zero",
        "lsumsw3d",
        (
            1,
            0,
            2,
            [0, 0, 0],
            1.1 * np.eye(3),
            [0, 0, 0],
            0,
        ),
        0,
        0,
    ),
    (
        "TestLSumSW3d.test_beta_zero",
        "lsumsw3d",
        (
            6,
            3,
            2,
            [0, 0, 0],
            1.1 * np.eye(3),
            [0.2, -0.3, 0.4],
            0,
        ),
        475.3946724930312 - 2658.101604143323j,
        1e-06,
    ),
    (
        "TestLSumSW2dShift.test",
        "lsumsw2d_shift",
        (
            7,
            4,
            2,
            [0.1, 0.2],
            1.1 * np.eye(2),
            [0.2, 0.2, 0.1],
            0,
        ),
        -46.2822843 + 2452401.72386332j,
        1e-06,
    ),
    (
        "TestLSumSW2dShift.test2",
        "lsumsw2d_shift",
        (
            6,
            2,
            1 + 0.1j,
            [0.1, 0.2],
            1.1 * np.eye(2),
            [0.2, 0.2, 0.1],
            0,
        ),
        -6065646.19932015 + 5077087.337158j,
        1e-06,
    ),
    (
        "TestLSumSW2dShift.test_singular",
        "lsumsw2d_shift",
        (
            6,
            0,
            2 * np.pi,
            [0, 0],
            np.eye(2),
            [0.2, 0.2, 0.1],
            0,
        ),
        554145.857367349 - 554173.9024304616j,
        1e-06,
    ),
    (
        "TestLSumSW2dShift.test_z_zero",
        "lsumsw2d_shift",
        (
            0,
            0,
            2,
            [0.1, 0.2],
            1.1 * np.eye(2),
            [0.2, 0, 0],
            0,
        ),
        0.37395298646674274 - 0.2501854057015295j,
        1e-06,
    ),
    (
        "TestLSumSW2dShift.test_beta_zero",
        "lsumsw2d_shift",
        (
            6,
            0,
            2,
            [0, 0],
            1.1 * np.eye(2),
            [0.2, 0.2, 0.1],
            0,
        ),
        -1.30733661 - 74158.23878748j,
        1e-06,
    ),
    (
        "TestLSumSW1dShift.test",
        "lsumsw1d_shift",
        (
            7,
            4,
            2,
            0.1,
            1,
            [0.2, 0.2, 0.1],
            0,
        ),
        5.410572060609522 + 2452771.8911033254j,
        1e-06,
    ),
    (
        "TestLSumSW1dShift.test2",
        "lsumsw1d_shift",
        (
            6,
            2,
            1 + 0.1j,
            0.1,
            1.1,
            [0.2, 0.2, 0.1],
            0,
        ),
        -6061553.746083904 + 5072912.632902036j,
        1e-06,
    ),
    (
        "TestLSumSW1dShift.test_singular",
        "lsumsw1d_shift",
        (
            6,
            0,
            2 * np.pi,
            0,
            1,
            [0.2, 0.2, 0.1],
            0,
        ),
        -0.3552862673579646 - 24.943884092634878j,
        1e-06,
    ),
    (
        "TestLSumSW1dShift.test_xy_zero",
        "lsumsw1d_shift",
        (
            0,
            0,
            2,
            0.1,
            1.1,
            [0, 0, 0.2],
            0,
        ),
        0.4025419802107214 - 0.5283600560367392j,
        1e-06,
    ),
    (
        "TestLSumSW1dShift.test_xy_zero_2",
        "lsumsw1d_shift",
        (
            3,
            1,
            2,
            0.1,
            1.1,
            [0, 0, 0.2],
            0,
        ),
        0,
        0,
    ),
    (
        "TestLSumSW1dShift.test_beta_zero",
        "lsumsw1d_shift",
        (
            6,
            0,
            2,
            0,
            1.1,
            [0.2, 0.2, 0.1],
            0,
        ),
        0.41829203130234643 - 74299.44379903575j,
        1e-06,
    ),
    (
        "TestLSumCW1dShift.test",
        "lsumcw1d_shift",
        (
            -7,
            2,
            0.1,
            1,
            [0.2, 0.1],
            0.5,
        ),
        857009.7602939741 + 8224316.447124034j,
        1e-06,
    ),
    (
        "TestLSumCW1dShift.test2",
        "lsumcw1d_shift",
        (
            6,
            1 + 0.1j,
            0.1,
            1.1,
            [0.2, 0.1],
            0,
        ),
        15553417.521558769 + 10955244.470110876j,
        1e-06,
    ),
    (
        "TestLSumCW1dShift.test_singular",
        "lsumcw1d_shift",
        (
            6,
            2 * np.pi,
            0,
            1,
            [0.2, 0.1],
            0,
        ),
        -1743317.7346371387 + 1743768.8654999665j,
        1e-05,
    ),
    (
        "TestLSumCW1dShift.test_xy_zero",
        "lsumcw1d_shift",
        (
            0,
            2,
            0.1,
            1.1,
            [0.2, 0],
            0,
        ),
        0.9243271013171527 + 0.017729454351493944j,
        1e-06,
    ),
    (
        "TestLSumCW1dShift.test_beta_zero",
        "lsumcw1d_shift",
        (
            6,
            2,
            0,
            1.1,
            [0.2, 0.1],
            0,
        ),
        108600.73717056998 + 288821.87794970983j,
        1e-06,
    ),
]


def isclose(a, b, rel_tol):
    """treams' test helper (symmetric relative tolerance)."""
    return abs(a - b) <= rel_tol * max(abs(a), abs(b))


class TestTreamsUnit:
    @pytest.mark.parametrize(
        ("name", "fn", "args", "expected", "rtol"),
        TREAMS_CASES,
        ids=[c[0] for c in TREAMS_CASES],
    )
    def test_case(self, name, fn, args, expected, rtol):
        res = complex(getattr(lattice, fn)(*args))
        if rtol == 0:
            assert res == 0
        else:
            assert isclose(res, expected, rtol)


class TestApi:
    def test_invalid_modes_nan(self):
        a = 1.1 * np.eye(3)
        res = lattice.lsumsw3d(
            [2, 1, -1], [3, 1, 0], 2.0, [0.1, 0.2, 0.3], a, [0.2] * 3
        )
        assert np.isnan(res[0]) and np.isfinite(res[1]) and np.isnan(res[2])
        assert np.isnan(lattice.lsumsw1d(-1, 2.0, 0.1, 1.1, 0.5))

    def test_broadcast_matches_table(self):
        # l, m broadcast against k (K, 1): gathers from the table
        k = np.array([[1.1], [2.5]])
        ls = np.array([0, 2, 3])
        ms = np.array([0, -1, 3])
        kpar, a, r = np.array([0.1, 0.2]), 1.1 * np.eye(2), np.array([0.2, 0.1, 0.3])
        res = lattice.lsumsw2d_shift(ls, ms, k, kpar, a, r)
        tab = lattice.lsumsw2d_shift_table(3, k[:, 0], kpar, a, r)
        np.testing.assert_allclose(res, tab[:, ls, ms + 3], rtol=1e-14)
        assert res.shape == (2, 3)

    def test_dispatchers(self):
        a3, a2 = 1.1 * np.eye(3), 1.1 * np.eye(2)
        args3 = (7, 3, 2.0, [0.1, 0.2, -0.3], a3, [0.2, -0.3, 0.4])
        assert lattice.lsumsw(3, *args3) == lattice.lsumsw3d(*args3)
        args2 = (4, 2, 2.0, [0.1, 0.2], a2, [0.2, 0.2, 0.1])
        assert lattice.recsumsw(2, *args2) == lattice.recsumsw2d_shift(*args2)
        args1 = (-3, 2.0, 0.1, 1.1, [0.2, 0.1])
        assert lattice.realsumcw(1, *args1) == lattice.realsumcw1d_shift(*args1)
        tab = lattice.lsumcw_table(2, 2, 2.0, [0.1, 0.2], a2, [0.2, 0.1])
        assert tab.shape == (5,)
        with pytest.raises(ValueError):
            lattice.lsumsw(4, *args3)
        with pytest.raises(ValueError):
            lattice.lsumcw(3, *args1)

    def test_lsum_is_real_plus_rec(self):
        args = (3, 1.1, [0.1, 0.2], 1.1 * np.eye(2), [0.2, 0.1])
        np.testing.assert_allclose(
            lattice.lsumcw2d_table(*args),
            lattice.realsumcw2d_table(*args) + lattice.recsumcw2d_table(*args),
            rtol=1e-15,
        )


@pytest.mark.oracle
class TestOracle:
    @pytest.mark.parametrize(
        ("name", "args"),
        [
            ("lsumsw3d", (np.eye(3) * 1.1, [0.1, 0.2, -0.3], [0.2, -0.3, 0.4])),
            ("lsumsw2d_shift", (np.eye(2) * 1.1, [0.1, 0.2], [0.2, 0.2, 0.1])),
            ("lsumcw2d", (np.eye(2) * 1.1, [0.1, 0.2], [0.2, 0.0])),
            ("lsumsw1d_shift", (1.1, 0.1, [0.2, 0.2, 0.1])),
            ("lsumcw1d_shift", (1.1, 0.1, [0.2, 0.1])),
        ],
    )
    def test_live(self, name, args):
        la = pytest.importorskip("treams.lattice")
        a, kpar, r = args
        k = np.array([0.7, 2.0, 1 + 0.1j])
        if name.startswith("lsumcw"):
            ls = np.arange(-4, 5)
            modes = (ls,)
        else:
            ls, ms = np.meshgrid(np.arange(5), np.arange(-4, 5), indexing="ij")
            ls, ms = ls[np.abs(ms) <= ls], ms[np.abs(ms) <= ls]
            modes = (ls, ms)
        ours = getattr(lattice, name)(*modes, k[:, None], kpar, a, r)
        ref = getattr(la, name)(*modes, k[:, None], kpar, a, r, 0)
        scale = np.abs(ref).max(axis=1, keepdims=True)
        assert np.all(np.abs(ours - ref) <= 1e-11 * scale)
