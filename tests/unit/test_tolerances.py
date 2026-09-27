"""Tests for the per-module tolerance policy in treax.testing (ADR-004)."""

import pytest

from treax.testing import (
    ATOL_ZERO,
    RTOL_DEFAULT,
    RTOL_LATTICE,
    RTOL_TIGHT,
    TOLERANCES,
    tol,
)


def test_lookup_falls_back_to_parent():
    assert tol("special") == {"rtol": RTOL_TIGHT, "atol": ATOL_ZERO}
    assert tol("special.bessel.sph")["rtol"] == RTOL_DEFAULT
    assert tol("treax.lattice.esum")["rtol"] == RTOL_LATTICE
    assert tol("special.coord")["rtol"] == RTOL_TIGHT


def test_unknown_module():
    with pytest.raises(KeyError):
        tol("nonexistent")


def test_never_looser_than_treams():
    # treams' loosest unit-test tolerance is rel 1e-6 (lattice); ADR-004
    for name, t in TOLERANCES.items():
        assert t.rtol <= RTOL_LATTICE, name
        assert t.atol <= ATOL_ZERO, name
