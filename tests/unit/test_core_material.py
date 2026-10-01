"""Tests for treax.core.Material and treax.misc (#52).

References: treams' tests/unit/test_misc.py (refractive_index, wave_vec_z; ported) and
live treams (oracle).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from treax import Material, misc
from treax.testing import check_transformations


class TestMiscTreams:
    def test_refractive_index_single(self):
        assert np.all(misc.refractive_index() == np.array([1, 1]))

    def test_refractive_index_multiple(self):
        expect = [
            [[0.5, 1.5], [-np.sqrt(2) + 1j, np.sqrt(2) + 1j]],
            [[np.sqrt(3) - 0.5, np.sqrt(3) + 0.5], [1j, 3j]],
        ]
        res = misc.refractive_index(mu=[[1, 2], [3, -4 + 0j]], kappa=[0.5, 1j])
        np.testing.assert_allclose(res, expect, rtol=1e-15)

    def test_wave_vec_z(self):
        assert misc.wave_vec_z(3, 4, 5) == 0

    def test_wave_vec_z_neg_single(self):
        assert misc.wave_vec_z(0, 0, 2 - 2j) == -2 + 2j

    def test_wave_vec_z_multiple(self):
        np.testing.assert_allclose(misc.wave_vec_z([3, 3], [0, 5], 5), [4, 3j])

    def test_wave_vec_z_transformations(self):
        check_transformations(
            misc.wave_vec_z,
            (jnp.array([0.3, 0.5]), 0.2, jnp.array([1.0 + 0.1j, 2.0])),
            vmap_argnums=(0, 2),
            grad_argnums=(0, 2),
        )


class TestMaterial:
    def test_init(self):
        assert Material() == (1, 1, 0)
        assert Material([4]) == (4, 1, 0)
        assert Material((4, 2)) == Material(4, 2)
        assert Material(Material(4, 2, 0.1)) == (4, 2, 0.1)
        with pytest.raises(ValueError):
            Material([1, 2, 3, 4])
        with pytest.raises(ValueError):
            Material(np.ones((2, 2)))

    def test_from_n(self):
        mat = Material.from_n(2, kappa=0.5)
        assert mat == (4, 1, 0.5)
        np.testing.assert_allclose(Material.from_nmp((1.5, 2.5)).nmp, [1.5, 2.5])

    def test_properties(self):
        mat = Material(4, 1, 0.5)
        assert mat.n == 2
        np.testing.assert_allclose(mat.nmp, [1.5, 2.5])
        assert mat.impedance == 0.5
        assert mat.ischiral and mat.isreal
        assert not Material(4 + 1j).isreal
        assert not Material(4).ischiral
        assert Material(-4 + 0j).n == 2j
        assert repr(Material(4, 1, 0.5)) == "Material(4.0, 1.0, 0.5)"

    def test_ks(self):
        mat = Material(4, 1, 0.5)
        np.testing.assert_allclose(mat.ks(2), [3, 5])
        assert mat.ks(jnp.ones(3)).shape == (3, 2)
        np.testing.assert_allclose(mat.krhos(2, 3, 1), 4)
        np.testing.assert_allclose(mat.kzs(2, 3, 4, [0, 1]), [4j, 0])

    def test_dispersive(self):
        eps = jnp.array([4.0, 9.0, 2.25 + 0.1j])
        k0 = jnp.array([1.0, 2.0, 3.0])
        mat = Material(eps)
        ks = mat.ks(k0)
        assert ks.shape == (3, 2)
        np.testing.assert_allclose(ks[:, 0], k0 * jnp.sqrt(eps))
        kz = jnp.array([0.1, 0.2])
        krho = mat.krhos(k0, kz, np.array([0, 1]))
        assert krho.shape == (3, 2)
        for i in range(3):
            np.testing.assert_allclose(
                krho[i], Material(eps[i]).krhos(k0[i], kz, [0, 1])
            )

    def test_jit_grad(self):
        def f(eps, k0):
            return jnp.sum(Material(eps, 1, 0.1).kzs(k0, 0.3, 0.2, [0, 1]).real)

        eps, k0 = jnp.array([4.0, 2.25]), jnp.array([1.0, 1.5])
        np.testing.assert_allclose(jax.jit(f)(eps, k0), f(eps, k0), rtol=1e-15)
        grads = jax.grad(f, argnums=(0, 1))(eps, k0)
        assert all(np.all(np.isfinite(g)) for g in grads)
        leaves = jax.tree_util.tree_leaves(Material(eps))
        assert len(leaves) == 3

    def test_traced_eq_raises(self):
        with pytest.raises(ValueError, match="concrete"):
            jax.jit(lambda e: Material(e) == Material(e))(1.0)


@pytest.mark.oracle
class TestOracle:
    def test_material(self):
        treams = pytest.importorskip("treams")
        rng = np.random.default_rng(52)
        for _ in range(3):
            eps, mu = rng.uniform(1, 5) + 1j * rng.uniform(0, 1), rng.uniform(0.5, 2)
            kappa, k0 = rng.uniform(-0.3, 0.3), rng.uniform(0.5, 3)
            ours, ref = Material(eps, mu, kappa), treams.Material(eps, mu, kappa)
            for attr in ("n", "nmp", "impedance"):
                np.testing.assert_allclose(
                    getattr(ours, attr), getattr(ref, attr), rtol=1e-14
                )
            np.testing.assert_allclose(ours.ks(k0), ref.ks(k0), rtol=1e-14)
            kz, pol = rng.uniform(-3, 3, 5), np.array([0, 1, 1, 0, 1])
            np.testing.assert_allclose(
                ours.krhos(k0, kz, pol), ref.krhos(k0, kz, pol), rtol=1e-13
            )
            kx, ky = rng.uniform(-3, 3, (2, 5))
            np.testing.assert_allclose(
                ours.kzs(k0, kx, ky, pol), ref.kzs(k0, kx, ky, pol), rtol=1e-13
            )
