"""Tests for treax.pw (#47): translate, to_sw, to_cw, permute_xyz.

References: treams' tests/unit/test_pw.py (ported, rel 1e-9) and live treams
(oracle, random real/complex wave vectors, both polarization types).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import treax
from treax import pw
from treax.testing import check_transformations


def isclose(a, b, rel_tol=1e-09):
    return abs(complex(a) - b) <= rel_tol * max(abs(complex(a)), abs(b))


class TestTreamsUnit:
    def test_to_cw(self):
        assert isclose(pw.to_cw(1, 4, 0, 3, 2, 1, 0), np.power((2 + 3j), 4) / 169)
        assert isclose(pw.to_cw(1, 4, 0, 3, 2j, 1, 0), 25)
        assert pw.to_cw(1, 0, 0, 3, 2, 1, 0) == 1
        assert pw.to_cw(5, 4, 1, 3, 2, 1, 0) == 0

    def test_to_sw(self):
        assert isclose(
            pw.to_sw(5, 4, 0, 3, 2, 1, 0), -3.6625822219731057 + 3.632060703456664j
        )
        assert pw.to_sw(5, 4, 1, 3, 2, 1j, 0) == 0
        assert isclose(
            pw.to_sw(5, 4, 0, 3, 2, 1, 0, poltype="parity"),
            -1.3753807114589616 + 1.3639192055301372j,
        )
        assert isclose(
            pw.to_sw(5, 4, 1, 3, 2, 1j, 0, poltype="parity"),
            3.087192594399995 + 3.1131353893109184j,
        )

    def test_translate(self):
        assert pw.translate(1, 2, 3, 4, 5, 6) == np.exp(32j)

    def test_permute_xyz_helicity(self):
        assert isclose(
            pw.permute_xyz(1, 2, 3, 0, 0), (-6 + 1j * np.sqrt(14)) / np.sqrt(50)
        )
        assert isclose(
            pw.permute_xyz(1, 2, 1j, 0, 0, inverse=True), -1j * np.sqrt(5 / 3)
        )
        assert pw.permute_xyz(1, 2, 3, 0, 1) == 0
        assert pw.permute_xyz(0, 0, -1, 0, 0) == 1j

    def test_permute_xyz_parity(self):
        par = {"poltype": "parity"}
        assert isclose(pw.permute_xyz(1, 2, 3, 0, 0, **par), -6 / np.sqrt(50))
        assert isclose(
            pw.permute_xyz(1, 2, 1j, 0, 0, inverse=True, **par), -1j / np.sqrt(15)
        )
        assert isclose(
            pw.permute_xyz(1, 2, 3, 0, 1, **par), -1j * np.sqrt(14) / np.sqrt(50)
        )
        assert isclose(
            pw.permute_xyz(1, 2, 1j, 0, 1, inverse=True, **par), 4j / np.sqrt(15)
        )
        assert pw.permute_xyz(0, 0, -1, 0, 0, **par) == 0
        assert pw.permute_xyz(0, 0, -1, 0, 1, **par) == -1j

    def test_invalid_poltype(self):
        with pytest.raises(ValueError):
            pw.permute_xyz(1, 2, 3, 0, 0, poltype="foo")


def _kvec(rng, n):
    k = rng.normal(size=(n, 3)) + 1j * rng.normal(size=(n, 3)) * (
        rng.uniform(size=(n, 1)) < 0.5
    )
    k[:3] = [[0, 0, -1], [0, 1, 0], [1, 0, 0]]  # the axis limits
    return k[:, 0], k[:, 1], k[:, 2]


class TestTransformations:
    def test_to_sw_batched(self):
        kx, ky, kz = (
            jnp.asarray(v.real + 0.1) for v in _kvec(np.random.default_rng(1), 4)
        )
        check_transformations(
            lambda kx, ky, kz: pw.to_sw(
                3, np.arange(-3, 4), 1, kx[..., None], ky[..., None], kz[..., None], 1
            ),  # fmt: skip
            (kx, ky, kz),
            k_axis_arg=None,
            vmap_argnums=(0, 1, 2),
        )

    def test_permute_grad(self):
        kx, ky, kz = (
            jnp.asarray(v.real + 0.3) for v in _kvec(np.random.default_rng(2), 5)
        )
        check_transformations(
            lambda kx, ky, kz: pw.permute_xyz(kx, ky, kz, 1, 1),
            (kx[3:], ky[3:], kz[3:]),
            vmap_argnums=(0, 1, 2),
        )


@pytest.mark.oracle
class TestOracle:
    @pytest.mark.parametrize("poltype", ["helicity", "parity"])
    def test_random(self, poltype):
        tpw = pytest.importorskip("treams.pw")
        kx, ky, kz = _kvec(np.random.default_rng(47), 40)
        ls, ms = np.meshgrid(np.arange(1, 5), np.arange(-4, 5), indexing="ij")
        ok = np.abs(ms) <= ls
        ls, ms = ls[ok], ms[ok]
        b = (slice(None), None)
        for p, q in [(0, 0), (1, 1), (0, 1), (1, 0)]:
            ours = pw.to_sw(ls, ms, p, kx[b], ky[b], kz[b], q, poltype=poltype)
            ref = tpw.to_sw(ls, ms, p, kx[b], ky[b], kz[b], q, poltype=poltype)
            np.testing.assert_allclose(ours, ref, rtol=1e-12, atol=1e-13)
            for inv in (False, True):
                ours = pw.permute_xyz(kx, ky, kz, p, q, poltype=poltype, inverse=inv)
                ref = tpw.permute_xyz(kx, ky, kz, p, q, poltype=poltype, inverse=inv)
                np.testing.assert_allclose(ours, ref, rtol=1e-13, atol=1e-15)
        kxr = kx.real
        ours = pw.to_cw(kz.real[b], np.arange(-3, 4), 0, kxr[b], ky[b], kz.real[b], 0)
        ref = tpw.to_cw(kz.real[b], np.arange(-3, 4), 0, kxr[b], ky[b], kz.real[b], 0)
        np.testing.assert_allclose(ours, ref, rtol=1e-13, atol=1e-15)


def test_to_sw_pole_under_jit():
    # #147: kz / k of a normalized wave vector rounds to -1 - 1 ulp inside a jitted
    # program (kz * rsqrt(k^2)); the real Legendre tables are NaN outside [-1, 1]
    basis = treax.SphericalWaveBasis.default(4)

    def coef(k0):
        inc = treax.plane_wave(jnp.stack([0.0, 0.0, -k0]), 0, k0=k0, material=1)
        return inc.expand(basis).data

    for k0 in (2 * np.pi / 1000, 0.006, 1.3):
        np.testing.assert_allclose(jax.jit(coef)(k0), coef(k0), rtol=1e-12, atol=1e-15)


def test_to_sw_axis_m0_under_jit():
    # #152: for axis-aligned waves, XLA may round cos(theta) to 1 ulp inside [-1, 1]
    # and sqrt(1 - cos^2) then yields ~1e-8 instead of 0.
    f = jax.jit(lambda k0: pw.to_sw(3, 0, 0, 0.0, 0.0, k0, 0))
    for k0 in (2 * np.pi / 1000, 0.006, 1.3):
        np.testing.assert_allclose(f(k0), 0.0, rtol=0.0, atol=1e-15)
