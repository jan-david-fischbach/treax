"""Tests for the direct lattice sums treax.lattice.dsum* (#42).

Ports treams' tests/unit/test_lattice_module.py TestDSum* (rel 1e-6), plus the
convergence of the direct sums to the Ewald sums for complex k (their purpose as a
test oracle) and live comparisons with treams (oracle).
"""

import numpy as np
import pytest

from treax import lattice

A2 = 1.1 * np.eye(2)
A3 = 1.1 * np.eye(3)

# (treams test, function, args, expected, rel tol); 0 with tol 0 is an exact zero
TREAMS_CASES = [
    ("SW1d.test", "dsumsw1d", (7, 2, -0.2, 1.1, 0.5, 1),
     7926.666849705289 - 35407.6409574394j, 1e-6),
    ("SW1d.test_zero", "dsumsw1d", (7, 2j, -0.2, 1.1, 0, 0), 0, 0),
    ("SW1d.test_i0", "dsumsw1d", (7, 2j, -0.2, 1.1, 0.5, 0), 142089.72088031314j, 1e-6),
    ("SW1d.test_edge", "dsumsw1d", (7, 2, -0.2, 1, 0.5, 0),
     30486.115441831644 + 3058.814396120404j, 1e-6),
    ("CW1d.test", "dsumcw1d", (-7, 2, -0.2, 1.1, 0.5, 1),
     -1900.7331947651744 + 8473.777703044347j, 1e-6),
    ("CW1d.test_zero", "dsumcw1d", (-7, 2j, -0.2, 1.1, 0, 0), 0, 0),
    ("CW1d.test_i0", "dsumcw1d", (-7, 2j, -0.2, 1.1, 0.5, 0), 28143.06322075269, 1e-6),
    ("CW1d.test_edge", "dsumcw1d", (-7, 2, -0.2, 1, 0.5, 0),
     -6077.087627234397 - 609.742594614585j, 1e-6),
    ("SW2d.test", "dsumsw2d", (7, 3, 2, [0.1, 0.2], A2, [0.2, 0], 1),
     50.744595676527425 + 469.33788946355355j, 1e-6),
    ("SW2d.test_zero", "dsumsw2d", (7, 3, 2j, [0.1, 0.2], A2, [0, 0], 0), 0, 0),
    ("CW2d.test", "dsumcw2d", (-7, 2, [0.1, 0.2], A2, [0.2, 0], 1),
     71.68432125868046 + 811.2490404245293j, 1e-6),
    ("CW2d.test_zero", "dsumcw2d", (-7, 2j, [0.1, 0.2], A2, [0, 0], 0), 0, 0),
    ("SW3d.test", "dsumsw3d", (7, 3, 2, [0.1, 0.2, -0.3], A3, [0.2, -0.3, 0.4], 1),
     -376.09928123585945 + 1161.1103743114297j, 1e-6),
    ("SW3d.test_zero", "dsumsw3d",
     (7, 3, 2j, [0.1, 0.2, -0.3], A3, [0, 0, 0], 0), 0, 0),
    ("SW2dShift.test", "dsumsw2d_shift", (7, 4, 2, [0.1, 0.2], A2, [0.2, 0.2, 0.1], 1),
     -46.14178891555638 - 327.2420554824938j, 1e-6),
    ("SW2dShift.test_zero", "dsumsw2d_shift",
     (7, 3, 2j, [0.1, 0.2], A2, [0, 0, 0], 0), 0, 0),
    ("SW1dShift.test", "dsumsw1d_shift", (7, 4, 2, 0.1, 1, [0.2, 0.2, 0.1], 1),
     5.405752406639203 + 42.20701547695025j, 1e-6),
    ("SW1dShift.test_zero", "dsumsw1d_shift", (7, 4, 2j, 0.1, 1, [0, 0, 0], 0), 0, 0),
    ("SW1dShift.test_dispatch", "dsumsw1d_shift",
     (7, 0, 2j, -0.2, 1.1, [0.5, 0, 0], 0), 142089.72088031314j, 1e-6),
    ("SW1dShift.test_i0", "dsumsw1d_shift", (7, 3, 2, -0.2, 1, [0.1, 0.2, 0.5], 0),
     -4348.28631675554 + 23915.57474036112j, 1e-6),
    ("CW1dShift.test", "dsumcw1d_shift", (-7, 2, 0.1, 1, [0.2, 0.1], 1),
     -841.490999741377 + 757.8694926475844j, 1e-6),
    ("CW1dShift.test_zero", "dsumcw1d_shift", (-7, 2j, 0.1, 1, [0, 0], 0), 0, 0),
    ("CW1dShift.test_i0", "dsumcw1d_shift", (-7, 2, -0.2, 1, [0, 0.5], 0),
     30588.957052124, 1e-6),
]  # fmt: skip


def isclose(a, b, rel_tol):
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


class TestConvergence:
    def test_cw1d_to_lsum(self):
        # for Im k > 0 the direct sum converges (exponentially) to the Ewald sum
        k, kpar, a, r = 2 + 0.5j, 0.3, 1.1, 0.2
        direct = sum(lattice.dsumcw1d_table(3, k, kpar, a, r, i) for i in range(60))
        ewald = lattice.lsumcw1d_table(3, k, kpar, a, r)
        np.testing.assert_allclose(direct, ewald, rtol=1e-10)

    def test_sw2d_shift_to_lsum(self):
        k, kpar, r = 2 + 1.0j, np.array([0.1, 0.2]), np.array([0.2, 0.1, 0.3])
        direct = sum(
            lattice.dsumsw2d_shift_table(2, k, kpar, A2, r, i) for i in range(20)
        )
        ewald = lattice.lsumsw2d_shift_table(2, k, kpar, A2, r)
        scale = np.abs(ewald).max()
        assert np.abs(direct - ewald).max() <= 1e-9 * scale

    def test_dispatch(self):
        args = (3, 1, 2.0, [0.1, 0.2, -0.3], A3, [0.2, -0.3, 0.4], 1)
        assert lattice.dsumsw(3, *args) == lattice.dsumsw3d(*args)
        args = (-2, 2.0, 0.1, 1.1, [0.2, 0.1], 2)
        assert lattice.dsumcw(1, *args) == lattice.dsumcw1d_shift(*args)
        with pytest.raises(ValueError):
            lattice.dsumcw(3, *args)
        with pytest.raises(ValueError):
            lattice.dsumsw1d(1, 2.0, 0.1, 1.1, 0.2, -1)


class TestShells:
    """Many shells at once (``i`` an index array, #62)."""

    CASES = [
        ("dsumsw1d", (3, 2.0, 0.2, 1.1, 0.3)),
        ("dsumcw1d", (-2, 2.0, 0.2, 1.1, 0.5)),
        ("dsumsw1d_shift", (3, 1, 2.0, 0.1, 1.1, [0.2, 0.2, 0.1])),
        ("dsumcw1d_shift", (-2, 2.0, 0.1, 1.1, [0.2, 0.1])),
        ("dsumsw2d", (3, 1, 2.0, [0.1, 0.2], A2, [0.0, 0.0])),
        ("dsumsw2d_shift", (3, 1, 2.0, [0.1, 0.2], A2, [0.2, 0.2, 0.1])),
        ("dsumcw2d", (2, 2.0, [0.1, 0.2], A2, [0.2, 0.0])),
        ("dsumsw3d", (2, 1, 2.0, [0.1, 0.2, -0.3], A3, [0.2, -0.3, 0.4])),
    ]

    @pytest.mark.parametrize(("name", "args"), CASES)
    def test_matches_single_shells(self, name, args):
        f = getattr(lattice, name)
        many = np.asarray(f(*args, np.arange(4)))
        one = np.array([complex(f(*args, i)) for i in range(4)])
        np.testing.assert_allclose(many, one, rtol=1e-13, atol=1e-15)

    def test_ewald_vs_direct_1d(self):
        # damped (Im k > 0): the direct sum converges quickly
        for name, mode in (("sw1d", (2,)), ("cw1d", (-1,))):
            args = (1.1 + 0.3j, 0.2, 1.1, 0.3)
            direct = np.sum(
                getattr(lattice, "dsum" + name)(*mode, *args, np.arange(400))
            )
            ewald = getattr(lattice, "lsum" + name)(*mode, *args, 0)
            np.testing.assert_allclose(direct, ewald, rtol=1e-8)


@pytest.mark.oracle
class TestOracle:
    @pytest.mark.parametrize("i", [0, 2])
    def test_live(self, i):
        la = pytest.importorskip("treams.lattice")
        k = np.array([0.7, 2.0 + 0.3j])[:, None]
        ls, ms = np.meshgrid(np.arange(4), np.arange(-3, 4), indexing="ij")
        ls, ms = ls[np.abs(ms) <= ls], ms[np.abs(ms) <= ls]
        cases = [
            ("dsumsw3d", (ls, ms), ([0.1, 0.2, -0.3], A3, [0.2, -0.3, 0.4])),
            ("dsumsw2d_shift", (ls, ms), ([0.1, 0.2], A2, [0.2, 0.2, 0.1])),
            ("dsumsw1d_shift", (ls, ms), (0.1, 1.1, [0.2, 0.2, 0.1])),
            ("dsumcw2d", (np.arange(-3, 4),), ([0.1, 0.2], A2, [0.2, 0.1])),
            ("dsumcw1d", (np.arange(-3, 4),), (0.1, 1.0, 0.5)),
        ]
        for name, modes, rest in cases:
            ours = getattr(lattice, name)(*modes, k, *rest, i)
            ref = getattr(la, name)(*modes, k, *rest, i)
            np.testing.assert_allclose(ours, ref, rtol=1e-12, err_msg=name)
