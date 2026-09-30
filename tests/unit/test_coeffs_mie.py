"""Tests for treax.coeffs.mie / mie_table (#48).

References: treams' tests/unit/test_coeffs.py TestMie (EPSSQ), treams golden data
(``mie``), live treams (oracle), and finite differences for the gradients with respect
to the radii and the permittivity.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from treax import coeffs
from treax.testing import assert_allclose_c, load_golden

EPSSQ = 4e-14


class TestTreamsUnit:
    def test_real(self):
        expect = np.array(
            [
                [
                    -0.207488775205865 - 0.398855023857451j,
                    0.047334571416857 + 0.044794841521540j,
                ],
                [
                    0.059646659631622 + 0.056446326342700j,
                    -0.117865783454384 - 0.314040741356843j,
                ],
            ]
        )
        res = coeffs.mie(
            1, [1, 2, 4], [1, 1.3, 3, 2], [1, 2, 1, 1.5], [0.1, 0, 0.2, 0.1]
        )
        assert np.all(np.abs(res - expect) < EPSSQ)

    def test_complex(self):
        expect = np.array(
            [
                [
                    -0.233064414843298 + 0.218720052849983j,
                    0.047852376140501 + 0.048918498716278j,
                ],
                [
                    0.084573700327288 + 0.086457952239276j,
                    -0.619693739232935 + 0.081746714390217j,
                ],
            ]
        )
        res = coeffs.mie(
            3,
            [1, 2, 3],
            [1, 2, 3 + 1j, 4],
            [4, 3 + 0.1j, 1, 2],
            [0.3, -0.1 + 0.1j, 1 + 0.1j, 0.4],
        )
        assert np.all(np.abs(res - expect) < EPSSQ)


class TestGolden:
    def test_values(self):
        g = load_golden("mie")
        res = coeffs.mie_table(8, g["x"], g["epsilon"], g["mu"], g["kappa"])
        assert_allclose_c(res[..., 1:, :, :], g["mie"], rtol=1e-11, atol=1e-15)

    def test_scalar_api_broadcast(self):
        # l broadcast against a leading K axis of the materials
        x = np.array([0.5, 1.2])
        eps = np.array([[2.0, 1.5, 1.0], [3.0 + 0.1j, 2.0, 1.0]])
        tab = coeffs.mie_table(3, x, eps, 1.0 + 0 * eps, 0 * eps)
        res = coeffs.mie(np.array([[1], [3]]), x, eps, 1.0 + 0 * eps, 0 * eps)
        assert res.shape == (2, 2, 2, 2)
        np.testing.assert_allclose(res[1, 0], tab[0, 3], rtol=1e-14)
        np.testing.assert_allclose(res[0, 1], tab[1, 1], rtol=1e-14)

    def test_errors(self):
        with pytest.raises(ValueError):
            coeffs.mie(1, [1.0], [1.0], [1.0, 1.0], [0.0, 0.0])
        with pytest.raises(ValueError):
            coeffs.mie(-1, [1.0], [2.0, 1.0], [1.0, 1.0], [0.0, 0.0])


class TestGrad:
    def test_finite_differences(self):
        # d/dx (radii) and d/depsilon of the coated-sphere coefficients
        eps = jnp.array([4.0 + 0.2j, 2.25, 1.0])
        mu = jnp.ones(3)
        kap = jnp.array([0.05, 0.0, 0.0])

        def f(x, e_core):
            e = eps.at[0].set(e_core)
            t = coeffs.mie_table(3, x, e, mu, kap)
            return jnp.sum(jnp.abs(t) ** 2)

        x0 = jnp.array([0.8, 1.5])
        gx, ge = jax.grad(f, argnums=(0, 1))(x0, 4.0)
        h = 1e-6
        for i in range(2):
            d = (f(x0.at[i].add(h), 4.0) - f(x0.at[i].add(-h), 4.0)) / (2 * h)
            np.testing.assert_allclose(gx[i], d, rtol=1e-7)
        d = (f(x0, 4.0 + h) - f(x0, 4.0 - h)) / (2 * h)
        np.testing.assert_allclose(ge, d, rtol=1e-7)


@pytest.mark.oracle
class TestOracle:
    def test_random(self):
        cf = pytest.importorskip("treams.coeffs")
        rng = np.random.default_rng(48)
        n = 3
        x = np.sort(rng.uniform(0.2, 4, (16, n)), axis=-1)
        eps = rng.uniform(1, 5, (16, n + 1)) + 1j * rng.uniform(0, 0.5, (16, n + 1))
        mu = rng.uniform(0.8, 1.5, (16, n + 1)) + 0j
        kap = rng.uniform(-0.2, 0.2, (16, n + 1)) + 0j
        eps[:, -1], mu[:, -1], kap[:, -1] = 1, 1, 0  # embedding
        ls = np.arange(1, 9)
        ours = coeffs.mie(ls[:, None], x, eps, mu, kap)
        ref = cf.mie(ls[:, None], x, eps, mu, kap)
        assert_allclose_c(ours, ref, rtol=1e-11, atol=1e-15)
