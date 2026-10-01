"""Known failures of treams' own Ewald vs direct-sum comparisons (#62).

These singular cases (real ``k`` at a Wood anomaly, ``a = 2 pi``) also fail with
treams' Ewald sums: the direct sums do not converge to the Ewald value within the
tolerances of treams' test file. treax's Ewald sums agree with treams' there
(differences only in values that vanish up to rounding, < 1e-12 absolute), and the
direct sums agree shell by shell (tests/unit/test_lattice_direct.py).


by shell (tests/unit/test_lattice_direct.py).
"""

import pytest

TREAMS_FAILS = {
    "TestLSumCW1d::test_singular[-0.2--1]",
    "TestLSumCW1d::test_singular[-0.2--2]",
    "TestLSumCW1d::test_singular[-0.2-0]",
    "TestLSumCW1d::test_singular[0--2]",
    "TestLSumCW1d::test_singular[0-0]",
    "TestLSumCW1d::test_singular[0-8]",
    "TestLSumCW1d::test_singular[0.5--1]",
    "TestLSumCW1d::test_singular[0.5--2]",
    "TestLSumCW1d::test_singular[0.5-0]",
    "TestLSumCW1d::test_singular[0.5-7]",
    "TestLSumCW1d::test_singular[0.5-8]",
    "TestLSumCW1dShift::test_singular[r0--2]",
    "TestLSumCW1dShift::test_singular[r0-0]",
    "TestLSumCW1dShift::test_singular[r1--1]",
    "TestLSumCW1dShift::test_singular[r1--2]",
    "TestLSumCW1dShift::test_singular[r1-0]",
    "TestLSumCW1dShift::test_singular[r1-7]",
    "TestLSumCW1dShift::test_singular[r1-8]",
    "TestLSumSW1d::test_singular[0-0]",
    "TestLSumSW1d::test_singular[0-2]",
    "TestLSumSW1d::test_singular[0-8]",
    "TestLSumSW1d::test_singular[0.5-0]",
    "TestLSumSW1dShift::test_singular[r1-lm4]",
    "TestLSumSW2d::test_singular_r0[lm0]",
    "TestLSumSW2d::test_singular_r0[lm1]",
    "TestLSumSW2d::test_singular_r0[lm2]",
    "TestLSumSW2d::test_singular_r0[lm3]",
    "TestLSumSW2d::test_singular_r0[lm4]",
    "TestLSumSW2d::test_singular_r0[lm5]",
    "TestLSumSW2d::test_singular_r1[lm0]",
    "TestLSumSW2d::test_singular_r1[lm1]",
    "TestLSumSW2d::test_singular_r1[lm2]",
    "TestLSumSW2d::test_singular_r1[lm3]",
    "TestLSumSW2d::test_singular_r1[lm4]",
    "TestLSumSW2d::test_singular_r1[lm5]",
    "TestLSumSW2dShift::test_singular_r0[lm0]",
    "TestLSumSW2dShift::test_singular_r0[lm2]",
    "TestLSumSW2dShift::test_singular_r0[lm3]",
    "TestLSumSW2dShift::test_singular_r0[lm6]",
    "TestLSumSW2dShift::test_singular_r0[lm7]",
    "TestLSumSW2dShift::test_singular_r0[lm8]",
    "TestLSumSW2dShift::test_singular_r1[lm0]",
    "TestLSumSW2dShift::test_singular_r1[lm10]",
    "TestLSumSW2dShift::test_singular_r1[lm11]",
    "TestLSumSW2dShift::test_singular_r1[lm1]",
    "TestLSumSW2dShift::test_singular_r1[lm3]",
    "TestLSumSW2dShift::test_singular_r1[lm4]",
    "TestLSumSW2dShift::test_singular_r1[lm6]",
    "TestLSumSW2dShift::test_singular_r1[lm8]",
    "TestLSumSW2dShift::test_singular_r1[lm9]",
}


def pytest_collection_modifyitems(config, items):
    mark = pytest.mark.xfail(
        reason="fails with treams' Ewald sums too (direct sum not converged)",
        strict=False,
    )
    for item in items:
        if item.nodeid.split("::", 1)[-1] in TREAMS_FAILS:
            item.add_marker(mark)
