"""End-to-end gradient checks of cross sections and S-matrices (#64).

``jax.test_util.check_grads`` (forward and reverse mode against finite differences)
for spheres, clusters, cylinders and periodic arrays: w.r.t. radius, ``k0``,
permittivity and positions. Kept small (lmax <= 2) so the module runs in the default
suite.
"""

import jax
import jax.numpy as jnp
import numpy as np
from jax.test_util import check_grads

import treax

TOL = dict(atol=1e-6, rtol=1e-5)


def _check(f, *args, modes=("fwd", "rev"), jit=True):
    # jit: one compilation (persistent cache) instead of op-by-op evaluations
    f = jax.jit(f) if jit else f
    check_grads(f, args, order=1, modes=modes, eps=1e-6, **TOL)


class TestSphere:
    def test_avg_cross_sections(self):
        def f(radius, k0, eps):
            tm = treax.TMatrix.sphere(2, k0, radius, [eps, 1.2])
            return tm.xs_ext_avg[0] + 2 * tm.xs_sca_avg[0]

        _check(f, 0.4, 1.3, 4.0 + 0.2j)

    def test_chiral_cd(self):
        def f(radius, kappa):
            tm = treax.TMatrix.sphere(2, 1.1, radius, [(4.0 + 0.3j, 1.0, kappa), 1.0])
            return tm.cd[0]

        _check(f, 0.5, 0.1)

    def test_k_axis(self):
        k0 = jnp.array([0.8, 1.2, 1.6])

        def f(radius, eps):
            tm = treax.TMatrix.sphere(2, k0, radius, [eps, 1.0])
            return jnp.sum(tm.xs_ext_avg * jnp.array([1.0, 2.0, 3.0]))

        _check(f, 0.4, jnp.array([4.0, 5.0 + 0.1j, 6.0]))


class TestCluster:
    def test_plane_wave_xs(self):
        k0 = jnp.array([1.0, 1.4])

        def f(pos, radius):
            t = treax.TMatrix.sphere(2, k0, radius, [4.0 + 0.1j, 1.0])
            tm = treax.TMatrix.cluster([t, t], pos).interaction.solve()
            illu = treax.plane_wave([0.2, 0, 1], [1, 0.3j], k0=k0, material=1)
            sca, ext = tm.xs(illu.expand(tm.basis))
            return jnp.sum(sca) + jnp.sum(ext)

        pos = jnp.array([[0.0, 0, 0], [0.9, 0.2, -0.1]])
        _check(f, pos, 0.3, modes=("rev",))

    def test_cylinder_cluster(self):
        def f(pos, radius):
            t = treax.TMatrixC.cylinder([0.1], 2, 1.2, radius, [4.0 + 0.1j, 1.0])
            tm = treax.TMatrixC.cluster([t, t], pos).interaction.solve()
            return jnp.sum(jnp.abs(tm.data) ** 2)

        pos = jnp.array([[0.0, 0, 0], [1.1, 0.3, 0]])
        _check(f, pos, 0.4, modes=("rev",))


class TestPeriodic:
    def test_slab(self):
        b = treax.PlaneWaveBasisByComp.default([[0.2, 0.1]])

        def f(d, eps, k0):
            sm = treax.SMatrices.slab(d, b, k0, [1.0, eps, 1.2])
            illu = treax.plane_wave([0.2, 0.1], [1, 0.5j], k0=k0, basis=b, material=1)
            t, r = sm.tr(illu)
            return t[0] + 0.5 * r[0]

        _check(f, 0.5, 2.25 + 0.1j, 1.3)

    def test_sphere_array(self):
        lattice = treax.Lattice.square(1.0)
        kpar = [0.1, 0.0]
        b = treax.PlaneWaveBasisByComp.diffr_orders(kpar, lattice, 3)

        def f(radius):
            tm = treax.TMatrix.sphere(1, 2.0, radius, [4.0 + 0.1j, 1.0])
            tm = tm.latticeinteraction.solve(lattice, kpar)
            sm = treax.SMatrices.from_array(tm, b)
            illu = treax.plane_wave(kpar, [1, 0], k0=2.0, basis=b, material=1)
            return sm.tr(illu)[0][0]

        # not jitted: the lattice expansion needs a concrete kpar (#131)
        _check(f, 0.2, modes=("rev",), jit=False)


def test_grad_matches_jit():
    def f(radius):
        return treax.TMatrix.sphere(2, 1.3, radius, [4.0, 1.0]).xs_ext_avg[0]

    g = jax.grad(f)(0.4)
    np.testing.assert_allclose(jax.jit(jax.grad(f))(0.4), g, rtol=1e-13)
