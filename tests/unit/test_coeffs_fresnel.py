"""Tests for treax.coeffs.fresnel (#50).

References: treams' tests/unit/test_coeffs.py TestFresnel (EPSSQ), treams golden
data (``fresnel``) and live treams (oracle).
"""

import jax.numpy as jnp
import numpy as np
import pytest

from treax import coeffs
from treax.testing import assert_allclose_c, check_transformations, load_golden

EPSSQ = 4e-14  # treams' test tolerance


class TestTreamsUnit:
    def test_real(self):
        expect = [
            [
                [[1.042449234640745, 0], [0, 1.005929062176551]],
                [[-0.042449234640745, 0], [0, -0.005929062176551]],
            ],
            [
                [[0.042449234640745, 0], [0, 0.005929062176551]],
                [[0.957550765359255, 0], [0, 0.994070937823449]],
            ],
        ]
        res = coeffs.fresnel(
            [[3, 5], [2, 4]],
            [[np.sqrt(8), np.sqrt(24)], [np.sqrt(3), np.sqrt(15)]],
            [1, 1],
        )
        assert np.all(np.abs(res - np.array(expect)) < EPSSQ)

    def test_evanescent(self):
        expect = [
            [
                [[1.6, 0], [-0.3525 - 0.892941067484299j, 1.0125 - 1.488235112473832j]],
                [[0, 0.6], [0.6, 0.235 + 0.595294044989533j]],
            ],
            [
                [
                    [0.1321875 + 0.334852900306612j, -0.3796875 + 0.558088167177687j],
                    [-0.8203125 - 0.558088167177687j, -0.3671875 - 0.930146945296145j],
                ],
                [
                    [0.4, -0.088125 - 0.223235266871075j],
                    [0, 0.546875 + 0.372058778118458j],
                ],
            ],
        ]
        s7 = 1j * np.sqrt(7)
        res = coeffs.fresnel([[3, 5], [3, 3]], [[s7, 3], [s7, s7]], [1 / 4, 1])
        assert np.all(np.abs(res - np.array(expect)) < EPSSQ)


def _inputs(rng, n):
    ks = rng.uniform(1, 4, (n, 2, 2)) + 1j * rng.uniform(0, 0.3, (n, 2, 2))
    kpar = rng.uniform(0, 1.5, n)
    kzs = np.sqrt(ks**2 - kpar[:, None, None] ** 2 + 0j)
    zs = rng.uniform(0.5, 2, (n, 2)) + 1j * rng.uniform(-0.1, 0.1, (n, 2))
    return ks, kzs, zs


class TestGolden:
    def test_values(self):
        g = load_golden("fresnel")
        res = coeffs.fresnel(g["ks"], g["kzs"], g["zs"])
        assert_allclose_c(res, g["fresnel"], rtol=1e-13, atol=1e-15)

    def test_transformations(self):
        ks, kzs, zs = _inputs(np.random.default_rng(1), 3)
        check_transformations(
            coeffs.fresnel,
            (jnp.asarray(ks), jnp.asarray(kzs), jnp.asarray(zs)),
            vmap_argnums=(0, 1, 2),  # all inputs carry the K axis
            grad_argnums=(0, 2),
        )


@pytest.mark.oracle
class TestOracle:
    def test_random(self):
        cf = pytest.importorskip("treams.coeffs")
        ks, kzs, zs = _inputs(np.random.default_rng(50), 64)
        assert_allclose_c(
            coeffs.fresnel(ks, kzs, zs), cf.fresnel(ks, kzs, zs), rtol=1e-13, atol=1e-15
        )
