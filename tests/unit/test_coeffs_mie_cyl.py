"""Tests for treax.coeffs.mie_cyl / mie_cyl_table (#49).

References: treams' tests/unit/test_coeffs.py TestMieCyl (COMSOL values, rel 1e-2),
treams golden data (``mie_cyl``), live treams (oracle) and finite differences.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from treax import coeffs
from treax.testing import assert_allclose_c, load_golden


def _rel(res, expect):
    expect = np.asarray(expect)
    return np.max(np.abs(np.asarray(res) - expect)) / np.max(np.abs(expect))


class TestTreamsUnit:
    def test_real(self):
        expect = [
            [-0.87100 - 0.069690j, -0.14510 - 0.2492j],
            [-0.18286 - 0.30517j, -0.62281 + 0.37137j],
        ]
        res = coeffs.mie_cyl(
            2 * np.pi / 600, -2, 2 * np.pi / 500, [50, 100], [1, 4, 2], [4, 3, 2],
            [-0.5, 0.1, 0.2],
        )  # fmt: skip
        assert _rel(res, expect) < 1.1e-2

    def test_evanescent(self):
        expect = [
            [-3.2138e-4 - 29.992j, -0.0031377 + 43.380j],
            [6.7389e-4 + 35.637j, -0.0090938 - 74.594j],
        ]
        res = coeffs.mie_cyl(
            2 * np.pi / 150, 1, 2 * np.pi / 500, [30, 100], [3, 2, 2], [6, 1, 2],
            [1, 0, -0.2],
        )  # fmt: skip
        assert _rel(res, expect) < 1e-2

    def test_complex(self):
        expect = [
            [-0.88746 - 0.15313j, 0.12955 + 0.086434j],
            [0.103112 + 0.081574j, -0.098055 + 0.017689j],
        ]
        res = coeffs.mie_cyl(
            2 * np.pi / 250, -1, 2 * np.pi / 500, [50, 100], [4, 2 + 1j, 2 + 0.02j],
            [1 + 0.5j, 1, 2 + 0.1j], [-0.5, 0.1 + 0.1j, -0.2 + 0.001j],
        )  # fmt: skip
        assert _rel(res, expect) < 1e-2


class TestGolden:
    def test_values(self):
        g = load_golden("mie_cyl")
        res = coeffs.mie_cyl_table(
            4, g["kz"], g["k0"], g["radii"], g["epsilon"], g["mu"], g["kappa"]
        )
        assert_allclose_c(res, g["mie_cyl"], rtol=1e-11, atol=1e-14)

    def test_errors(self):
        with pytest.raises(ValueError):
            coeffs.mie_cyl(0.1, 1, 1.0, [1.0], [2.0], [1.0, 1.0], [0.0, 0.0])
        with pytest.raises(ValueError):
            coeffs.mie_cyl(0.1, 0.5, 1.0, [1.0], [2.0, 1.0], [1.0, 1.0], [0.0, 0.0])


class TestGrad:
    def test_finite_differences(self):
        eps = jnp.array([4.0 + 0.2j, 2.25, 1.0])

        def f(radii, e_core):
            e = eps.at[0].set(e_core)
            t = coeffs.mie_cyl_table(2, 0.3, 1.0, radii, e, jnp.ones(3), jnp.zeros(3))
            return jnp.sum(jnp.abs(t) ** 2)

        r0 = jnp.array([0.7, 1.4])
        gr, ge = jax.grad(f, argnums=(0, 1))(r0, 4.0)
        h = 1e-6
        for i in range(2):
            d = (f(r0.at[i].add(h), 4.0) - f(r0.at[i].add(-h), 4.0)) / (2 * h)
            np.testing.assert_allclose(gr[i], d, rtol=1e-7)
        d = (f(r0, 4.0 + h) - f(r0, 4.0 - h)) / (2 * h)
        np.testing.assert_allclose(ge, d, rtol=1e-7)


@pytest.mark.oracle
class TestOracle:
    def test_random(self):
        cf = pytest.importorskip("treams.coeffs")
        rng = np.random.default_rng(49)
        n, k = 2, 12
        radii = np.sort(rng.uniform(0.3, 3, (k, n)), axis=-1)
        eps = rng.uniform(1, 5, (k, n + 1)) + 1j * rng.uniform(0, 0.5, (k, n + 1))
        mu = rng.uniform(0.8, 1.5, (k, n + 1)) + 0j
        kap = rng.uniform(-0.2, 0.2, (k, n + 1)) + 0j
        kz = rng.uniform(-1.5, 1.5, k)
        ms = np.arange(-4, 5)
        ours = coeffs.mie_cyl(kz, ms[:, None], 1.0, radii, eps, mu, kap)
        ref = cf.mie_cyl(kz, ms[:, None], 1.0, radii, eps, mu, kap)
        assert_allclose_c(ours, ref, rtol=1e-11, atol=1e-14)
