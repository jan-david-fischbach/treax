"""Complex frequencies: the branch cuts of treaaams (``treax.config``).

treaaams (https://github.com/jan-david-fischbach/treaaams) patches treams for complex
frequencies; treax ports its changeset behind ``treax.config`` (defaults: treams). The
tests check the configuration, the ported kernels against treaaams (live oracle
in a separate process, marker ``treaaams``) and the analytic continuation of the
T-matrices into the lower half of the frequency plane, including the deliberate
deviations D43-D45.
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import treax
from treax import TMatrix, TMatrixC, config, lattice, misc, special

POS = np.array([[0.0, 0.0, 0.0], [300.0, 50.0, 0.0], [-200.0, 400.0, 0.0]])
EPS = [16 + 0.2j, 3.0]
K0S = [0.0127 + 1e-3j, 0.0127 - 1e-4j, 0.0127 - 3e-3j]


@pytest.fixture(autouse=True, scope="class")
def _clear_jax_caches_per_class():
    """Drop the compiled executables after each class, not only after the module.

    This module compiles many large programs (lattice sums, clusters, for both
    branch cut configurations). Kept alive in one process until the module ends,
    they crashed XLA's compiler (``backend_compile_and_load``) on CI, as described
    for the whole suite in ``tests/conftest.py``.
    """
    yield
    jax.clear_caches()


@pytest.fixture
def complex_frequency():
    config.complex_frequency()
    yield
    config.complex_frequency(False)


def _rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return np.max(np.abs(a - b)) / np.max(np.abs(b))


# ------------------------------------------------------------------ configuration


class TestConfig:
    def test_defaults_are_treams(self):
        assert config.BRANCH_CUT_SQRT_KZ is None
        assert config.BRANCH_CUT_INCGAMMA == math.pi
        assert config.BRANCH_CUT_CPOW == config.BRANCH_CUT_SQRT_MIE_N == -math.pi
        assert config.BRANCH_CUT_SQRT_MIE_Z == -math.pi
        assert config.SINGULARITY_REDINCGAMMA == 1e-7
        assert config.SINGULARITY_THRESH_REDINCGAMMA == 1e-12

    def test_complex_frequency_preset(self, complex_frequency):
        assert config.BRANCH_CUT_SQRT_KZ == config.BRANCH_CUT_CPOW == -math.pi / 2
        assert config.BRANCH_CUT_INCGAMMA == math.pi / 2
        assert config.BRANCH_CUT_SQRT_MIE_N == config.BRANCH_CUT_SQRT_MIE_Z == -math.pi

    @pytest.mark.treaaams
    def test_preset_matches_treaaams(self, complex_frequency, treaaams):
        # the cdef values are not visible from Python; the Python ones are
        ref = treaaams.attr("config.BRANCH_CUT_SQRT_KZ")
        assert config.BRANCH_CUT_SQRT_KZ == pytest.approx(ref)

    def test_setters(self):
        names = [n for n in dir(config) if n.startswith("set_")]
        assert len(names) == 7
        for name in names:
            attr = name[4:]
            old = getattr(config, attr)
            getattr(config, name)(0.25)
            assert getattr(config, attr) == 0.25
            setattr(config, attr, old)

    def test_public(self):
        assert treax.config is config


# --------------------------------------------------------------- angled roots/powers


def _np_angled_cpow(base, exponent, angle):
    """treaaams special/_misc.pyx angled_cpow, transcribed (C carg/cpow)."""
    base = np.asarray(base, complex)
    phase = np.angle(base)
    if angle >= 0:
        sheet = np.where(phase > angle, -1, 0)
    else:
        sheet = np.where(phase <= angle, 1, 0)
    return np.exp(exponent * np.log(base)) * np.exp(2j * np.pi * sheet * exponent)


def _np_misc_angled_sqrt(x, bc_angle=-0.5 * np.pi, nan_tolerance=0):
    """treaaams misc.py angled_sqrt, verbatim."""
    x = np.asarray(x, complex)
    res = np.sqrt(x)
    phase = np.angle(x)
    beyond = phase > bc_angle if bc_angle >= 0 else phase <= bc_angle
    res = np.where(beyond, -res, res)
    if nan_tolerance > 0:
        dist = np.abs(np.angle(x * np.exp(-1j * bc_angle)))
        res = np.where(dist < nan_tolerance, np.nan, res)
    return res[()]


@pytest.fixture
def zs():
    rng = np.random.default_rng(1)
    z = rng.normal(size=200) + 1j * rng.normal(size=200)
    return np.concatenate([z, [-2 + 0j, -2 - 0j, 2j, -2j, 3 + 0j]])


class TestAngled:
    @pytest.mark.parametrize("angle", [-math.pi, -math.pi / 2, 0.3, math.pi / 2])
    @pytest.mark.parametrize("n", [0.5, -1.5, 2.0, -3.0])
    def test_cpow(self, zs, angle, n):
        np.testing.assert_allclose(
            special.angled_cpow(zs, n, angle), _np_angled_cpow(zs, n, angle),
            rtol=1e-13,
        )  # fmt: skip

    @pytest.mark.parametrize("angle", [-math.pi, -math.pi / 2, math.pi / 2])
    def test_sqrt(self, zs, angle):
        np.testing.assert_allclose(
            special.angled_sqrt(zs, angle), _np_angled_cpow(zs, 0.5, angle), rtol=1e-14
        )

    def test_sqrt_principal(self, zs):
        z = zs[np.imag(zs) != 0]
        np.testing.assert_allclose(special.angled_sqrt(z, -math.pi), np.sqrt(z))

    def test_sqrt_real(self):
        out = special.angled_sqrt(np.array([4.0, -4.0]), 0.3)
        assert out[0] == 2 and np.isnan(out[1])

    @pytest.mark.parametrize("bc", [math.pi, -math.pi / 2, -0.2, 0.2, math.pi / 2])
    def test_misc_sqrt(self, zs, bc):
        np.testing.assert_allclose(
            misc.angled_sqrt(zs, bc), _np_misc_angled_sqrt(zs, bc), rtol=1e-14
        )

    def test_misc_sqrt_nan_tolerance(self):
        x = np.array([-1j * (1 + 1e-9j), 1.0])  # next to the cut along -pi/2
        out = misc.angled_sqrt(x, -math.pi / 2, nan_tolerance=1e-3)
        assert np.isnan(out[0]) and out[1] == 1

    @pytest.mark.parametrize(
        "angle", [-math.pi, -0.75 * math.pi, -0.1, 0.0, 0.1, 0.75 * math.pi, math.pi]
    )
    def test_positive_real_axis(self, angle):
        """Every cut keeps the branch with the positive real axis (treaaams#17)."""
        assert special.angled_sqrt(4.0 + 0j, angle) == 2
        assert misc.angled_sqrt(4.0 + 0j, angle) == 2
        np.testing.assert_allclose(special.angled_cpow(4.0 + 0j, 1.5, angle), 8)

    def test_cut_location(self):
        """Cut along arg = angle: continuous elsewhere, a jump across the ray."""
        eps = 1e-9
        for angle in (-math.pi / 2, 0.7):
            ray = np.exp(1j * angle)
            jump = special.angled_sqrt(ray * np.exp(1j * eps), angle) - (
                special.angled_sqrt(ray * np.exp(-1j * eps), angle)
            )
            assert abs(jump) > 1
            other = -ray
            cont = special.angled_sqrt(other * np.exp(1j * eps), angle) - (
                special.angled_sqrt(other * np.exp(-1j * eps), angle)
            )
            assert abs(cont) < 1e-8

    def test_jit_and_grad(self):
        f = jax.jit(lambda z: special.angled_cpow(z, -1.5, -math.pi / 2))
        z = 0.3 - 0.8j
        np.testing.assert_allclose(f(z), _np_angled_cpow(z, -1.5, -math.pi / 2))
        g = jax.grad(lambda x: jnp.real(special.angled_sqrt(x + 0.1j, 0.5)))(-0.7)
        h = 1e-6
        fd = (
            special.angled_sqrt(-0.7 + h + 0.1j, 0.5)
            - special.angled_sqrt(-0.7 - h + 0.1j, 0.5)
        ).real / (2 * h)
        np.testing.assert_allclose(g, fd, rtol=1e-6)


# --------------------------------------------------------------------- wave_vec_z


class TestWaveVecZ:
    @pytest.mark.parametrize("k", [1.0, 2.5])
    def test_real_k_unchanged(self, complex_frequency, k):
        kx = np.linspace(-4, 4, 41)
        ours = misc.wave_vec_z(kx, 0.3, k)
        config.complex_frequency(False)
        np.testing.assert_allclose(ours, misc.wave_vec_z(kx, 0.3, k), atol=1e-15)

    def test_continuous_across_real_axis(self, complex_frequency):
        """D44: no flip to Im >= 0, the root continues below the real axis."""
        k = 1.3 + np.array([1e-9j, -1e-9j, -0.05j])
        kz = misc.wave_vec_z(0.4, 0.0, k)
        assert abs(kz[0] - kz[1]) < 1e-8
        np.testing.assert_allclose(kz[2], np.sqrt((1.3 - 0.05j) ** 2 - 0.16))
        assert kz[2].imag < 0

    def test_default_flips(self):
        assert misc.wave_vec_z(0.4, 0.0, 1.3 - 0.05j).imag > 0

    def test_krhos(self, complex_frequency):
        m = treax.Material(3.0)
        k0 = 0.0127 - 3e-3j
        np.testing.assert_allclose(
            m.krhos(k0, np.array([0.0]), [0])[..., 0], k0 * np.sqrt(3.0), rtol=1e-14
        )

    @pytest.mark.treaaams
    def test_vs_treaaams_upper_half(self, complex_frequency, treaaams):
        k = np.array([1.3 + 0.05j, 0.4 + 1e-3j, 2.0])
        kx = np.array([0.2, 0.9, 2.5])
        np.testing.assert_allclose(
            misc.wave_vec_z(kx, 0.1, k),
            treaaams.call("misc.wave_vec_z", kx, 0.1, k),
            rtol=1e-14,
        )


# ----------------------------------------------------------------------- incgamma


class TestIncgamma:
    Z = np.array([-2 + 0.5j, -0.3 + 3j, -5 + 1e-3j, 1 + 1j, -1 - 1j, 0.5 - 2j])

    def test_default_is_unshifted(self):
        for n in (-2.5, -0.5, 0.5, -3, 0, 1):
            np.testing.assert_array_equal(
                special.incgamma(n, self.Z), special.unshifted_incgamma(n, self.Z)
            )

    @pytest.mark.parametrize("n", [-3.5, -1.5, -0.5, 0.5, 1.5])
    def test_half_integer_shift(self, complex_frequency, n):
        ours = special.incgamma(n, self.Z)
        unshifted = special.unshifted_incgamma(n, self.Z)
        upper_left = np.angle(self.Z) > math.pi / 2
        ref = np.where(upper_left, 2 * math.gamma(n) - unshifted, unshifted)
        np.testing.assert_allclose(ours, ref, rtol=1e-14)

    @pytest.mark.parametrize("n", [-3, -2, -1, 0, 1, 2])
    def test_integer_orders(self, complex_frequency, n):
        """D43: integer n = -N <= 0 gain 2 pi i (-1)^N / N! above the cut (log cut,
        E_1 for n = 0); positive orders are entire. No NaN."""
        ours = special.incgamma(n, self.Z)
        unshifted = special.unshifted_incgamma(n, self.Z)
        assert np.all(np.isfinite(ours))
        jump = 2j * math.pi * (-1) ** (-n) / math.factorial(-n) if n <= 0 else 0.0
        upper_left = np.angle(self.Z) > math.pi / 2
        np.testing.assert_allclose(
            ours, np.where(upper_left, unshifted + jump, unshifted), rtol=1e-14
        )

    @pytest.mark.parametrize("n", [-2.5, -0.5, 0.5, -2, -1, 0])
    def test_cut_moved(self, complex_frequency, n):
        """Continuous across the negative real axis, the cut is on +i R."""
        e = 1e-10
        for x in (-0.5, -3.0):
            a, b = special.incgamma(n, [x + 1j * e, x - 1j * e])
            assert abs(a - b) < 1e-7 * abs(b)
        a, b = special.incgamma(n, [-e + 2j, e + 2j])
        assert abs(a - b) > 0.1

    def test_table(self, complex_frequency):
        tab = special.incgamma_table(-3, 1, self.Z, half=True)
        for i, n in enumerate(np.arange(-3, 2) + 0.5):
            np.testing.assert_allclose(tab[..., i], special.incgamma(n, self.Z))

    def test_real_not_shifted(self, complex_frequency):
        x = np.array([0.5, 2.0])
        np.testing.assert_array_equal(
            special.incgamma(-0.5, x), special.unshifted_incgamma(-0.5, x)
        )

    @pytest.mark.treaaams
    @pytest.mark.parametrize("n", [-2.5, -1.5, -0.5, 0.5, 1.5])
    def test_vs_treaaams(self, complex_frequency, treaaams, n):
        ref = treaaams.call("special.incgamma", n, self.Z)
        np.testing.assert_allclose(special.incgamma(n, self.Z), ref, rtol=1e-11)
        np.testing.assert_allclose(
            special.unshifted_incgamma(n, self.Z),
            treaaams.call("special.unshifted_incgamma", n, self.Z),
            rtol=1e-11,
        )

    @pytest.mark.treaaams
    @pytest.mark.parametrize("n", [-3, -1, 0, 1, 2])
    def test_integer_orders_vs_treaaams(self, complex_frequency, treaaams, n):
        """D43 (resolved in treaaams#13): equal on both sides of both cuts."""
        np.testing.assert_allclose(
            special.incgamma(n, self.Z),
            treaaams.call("special.incgamma", n, self.Z),
            rtol=1e-12,
        )


# ---------------------------------------------------------------- Mie, T-matrices


class TestMie:
    @pytest.mark.parametrize("k0", [1 + 0.1j, 1 - 0.1j, 2.0 - 0.5j])
    def test_sphere_complex_k0(self, k0):
        """treaaams' tests/test_complex_mie.py: complex k0 is accepted."""
        tm = TMatrix.sphere(2, k0, 1.0, [2, 1], poltype="parity")
        assert jnp.iscomplexobj(tm.k0) and np.all(np.isfinite(tm.data))

    @pytest.mark.treaaams
    @pytest.mark.parametrize("k0", [1 + 0.1j, 1 - 0.1j, 2.0 - 0.5j, 1.5])
    def test_sphere_vs_treaaams(self, complex_frequency, treaaams, k0):
        mats = [4 + 0.1j, 2.0, 1.0]
        tm = TMatrix.sphere(3, k0, [0.6, 1.0], mats)
        ref = treaaams.sphere(3, k0, [0.6, 1.0], mats)
        assert _rel(tm.data[0], ref) < 1e-12

    @pytest.mark.treaaams
    @pytest.mark.parametrize("k0", K0S + [0.0127])
    @pytest.mark.parametrize("kz", [0.0, 0.002])
    def test_cylinder_vs_treaaams(self, complex_frequency, treaaams, k0, kz):
        tm = TMatrixC.cylinder([kz], 2, k0, [30.0, 55.0], [9.0, *EPS])
        ref = treaaams.cylinder([kz], 2, k0, [30.0, 55.0], [9.0, *EPS])
        assert _rel(tm.data[0], ref) < 1e-11

    def test_kz_complex(self):
        tm = TMatrixC.cylinder([0.001 + 1e-4j], 1, 0.0127, 55.0, EPS)
        assert jnp.iscomplexobj(tm.basis.kz) and np.all(np.isfinite(tm.data))

    def test_mie_cut_static(self):
        """The cuts are static arguments: changing them takes effect at once."""
        x = np.array([0.8])
        eps, mu, kappa = np.array([-4 - 0j, 1]), np.array([1.0, 1]), np.zeros(2)
        a = treax.coeffs.mie_table(2, x, eps, mu, kappa)
        config.set_BRANCH_CUT_SQRT_MIE_N(0.0)
        try:
            b = treax.coeffs.mie_table(2, x, eps, mu, kappa)
        finally:
            config.set_BRANCH_CUT_SQRT_MIE_N(-math.pi)
        assert not np.allclose(a, b)


def _cylinder_cluster(k0, mmax=1):
    cyl = TMatrixC.cylinder([0], mmax, k0, 55.0, EPS)
    return TMatrixC.cluster([cyl] * 3, POS).interaction.solve().data[0]


def _sphere_cluster(k0, lmax=2):
    sph = TMatrix.sphere(lmax, k0, 55.0, EPS)
    return TMatrix.cluster([sph] * 3, POS).interaction.solve().data[0]


class TestClusters:
    @pytest.mark.parametrize("make", [_cylinder_cluster, _sphere_cluster])
    @pytest.mark.parametrize("k0", K0S)
    def test_analytic(self, complex_frequency, make, k0):
        """Cauchy-Riemann: d/dk0 along the real and the imaginary direction agree."""
        h = 1e-7
        d_re = (make(k0 + h) - make(k0 - h)) / (2 * h)
        d_im = (make(k0 + 1j * h) - make(k0 - 1j * h)) / (2j * h)
        assert _rel(d_im, d_re) < 1e-5

    @pytest.mark.parametrize("make", [_cylinder_cluster, _sphere_cluster])
    def test_continuous_across_real_axis(self, complex_frequency, make):
        k0 = 0.0127
        assert _rel(make(k0 + 1e-10j), make(k0 - 1e-10j)) < 1e-6

    def test_default_cylinder_cluster_jumps(self):
        """With treams' cut the cylinder coupling is not continued (krho = -k)."""
        assert (
            _rel(_cylinder_cluster(0.0127 + 1e-10j), _cylinder_cluster(0.0127 - 1e-10j))
            > 0.1
        )

    def test_real_axis_unchanged(self, complex_frequency):
        ours = _cylinder_cluster(0.0127), _sphere_cluster(0.0127)
        config.complex_frequency(False)
        ref = _cylinder_cluster(0.0127), _sphere_cluster(0.0127)
        for a, b in zip(ours, ref, strict=True):
            assert _rel(a, b) < 1e-13

    def test_batched_and_jit(self, complex_frequency):
        k0s = jnp.array(K0S)

        @jax.jit
        def f(k0s, pos):
            cyl = TMatrixC.cylinder([0], 1, k0s, 55.0, EPS)
            return TMatrixC.cluster([cyl] * 3, pos).interaction.solve().data

        out = f(k0s, jnp.asarray(POS))
        for i, k0 in enumerate(K0S):
            assert _rel(out[i], _cylinder_cluster(k0)) < 1e-12

    def test_position_gradient(self, complex_frequency):
        def loss(dx):
            cyl = TMatrixC.cylinder([0], 1, 0.0127 - 3e-3j, 55.0, EPS)
            pos = jnp.asarray(POS).at[1, 0].add(dx)
            return jnp.abs(
                TMatrixC.cluster([cyl] * 3, pos).interaction.solve().data[0, 1, 1]
            )

        h = 1e-3
        np.testing.assert_allclose(
            jax.grad(loss)(0.0), (loss(h) - loss(-h)) / (2 * h), rtol=1e-6
        )

    @pytest.mark.treaaams
    @pytest.mark.parametrize("k0", K0S)
    def test_sphere_cluster_vs_treaaams(self, complex_frequency, treaaams, k0):
        ref = treaaams.sphere_cluster(2, k0, 55.0, EPS, POS)
        assert _rel(_sphere_cluster(k0), ref) < 1e-11

    @pytest.mark.treaaams
    def test_cylinder_cluster_vs_treaaams(self, complex_frequency, treaaams):
        """D44 (resolved in treaaams#14): equal in both half planes."""
        for k0 in K0S:
            ref = treaaams.cylinder_cluster(1, k0, 55.0, EPS, POS)
            assert _rel(_cylinder_cluster(k0), ref) < 1e-11


# --------------------------------------------------------------- lattice sums


class TestLattice:
    CASES = [
        ("lsumsw3d", (np.eye(3) * 1.1, [0.1, 0.2, -0.3], [0.2, -0.3, 0.4])),
        ("lsumsw2d", (np.eye(2) * 1.1, [0.1, 0.2], [0.2, 0.2])),
        ("lsumcw2d", (np.eye(2) * 1.1, [0.1, 0.2], [0.2, 0.0])),
        ("lsumcw1d", (1.1, 0.1, 0.2)),
    ]
    # shifted sums (offset out of the lattice plane/line): Kambe integrals
    SHIFTED = [
        ("lsumsw2d_shift", (np.eye(2) * 1.1, [0.1, 0.2], [0.2, 0.2, 0.1])),
        ("lsumsw1d_shift", (1.1, 0.1, [0.2, 0.2, 0.1])),
        ("lsumcw1d_shift", (1.1, 0.1, [0.2, 0.1])),
    ]
    K = np.array([2.0 + 0.1j, 2.0 - 0.05j, 0.7 - 0.2j])

    @staticmethod
    def _modes(name):
        if name.startswith("lsumcw"):
            return (np.arange(-4, 5),)
        ls, ms = np.meshgrid(np.arange(5), np.arange(-4, 5), indexing="ij")
        return ls[np.abs(ms) <= ls], ms[np.abs(ms) <= ls]

    def _compare(self, treaaams, name, args, k):
        a, kpar, r = args
        modes = self._modes(name)
        ours = np.asarray(getattr(lattice, name)(*modes, k[:, None], kpar, a, r))
        ref = treaaams.call(f"lattice.{name}", *modes, k[:, None], kpar, a, r, 0)
        ok = np.isfinite(ref)  # treaaams' integer-order NaN (D43)
        assert np.all(np.isfinite(ours))
        scale = np.abs(np.where(ok, ref, 0)).max(axis=1, keepdims=True)
        assert np.all(np.abs(np.where(ok, ours - ref, 0)) <= 1e-10 * scale)

    @pytest.mark.treaaams
    @pytest.mark.parametrize(("name", "args"), CASES)
    def test_vs_treaaams(self, complex_frequency, treaaams, name, args):
        self._compare(treaaams, name, args, self.K)

    @pytest.mark.treaaams
    @pytest.mark.parametrize(("name", "args"), SHIFTED)
    def test_shifted_upper_half_vs_treaaams(
        self, complex_frequency, treaaams, name, args
    ):
        self._compare(treaaams, name, args, np.array([2.0 + 0.1j, 0.7 + 0.2j, 2.0]))

    @pytest.mark.parametrize(("name", "args"), CASES)
    def test_continuous_across_real_axis(self, complex_frequency, name, args):
        a, kpar, r = args
        k = np.array([2.0 + 1e-9j, 2.0 - 1e-9j])[:, None]
        out = np.asarray(getattr(lattice, name)(*self._modes(name), k, kpar, a, r))
        assert _rel(out[1], out[0]) < 1e-6

    @pytest.mark.xfail(
        strict=True,
        reason="shifted sums below the real axis: the Kambe integrals are not "
        "continued (neither in treaaams, which also gives NaN here)",
    )
    @pytest.mark.parametrize(("name", "args"), SHIFTED)
    def test_shifted_continuous_across_real_axis(self, complex_frequency, name, args):
        a, kpar, r = args
        k = np.array([2.0 + 1e-9j, 2.0 - 1e-9j])[:, None]
        out = np.asarray(getattr(lattice, name)(*self._modes(name), k, kpar, a, r))
        assert _rel(out[1], out[0]) < 1e-6

    @pytest.mark.parametrize(("name", "args"), CASES + SHIFTED)
    def test_real_k_unchanged(self, complex_frequency, name, args):
        a, kpar, r = args
        modes, k = self._modes(name), np.array([0.7, 2.0])[:, None]
        ours = getattr(lattice, name)(*modes, k, kpar, a, r)
        config.complex_frequency(False)
        ref = getattr(lattice, name)(*modes, k, kpar, a, r)
        np.testing.assert_allclose(
            ours, ref, rtol=1e-12, atol=1e-12 * np.abs(ref).max()
        )

    def test_sphere_array_continuous(self, complex_frequency):
        """T-matrix of a sphere array continues across the real axis."""

        def f(k0):
            sph = TMatrix.sphere(2, k0, 0.3, [4.0, 1.0])
            return sph.latticeinteraction.solve(
                treax.Lattice.square(1.0), [0.1, 0.0]
            ).data[0]

        assert _rel(f(4.0 + 1e-9j), f(4.0 - 1e-9j)) < 1e-6

    def test_sphere_array_default_jumps(self):
        """With treams' cuts the lattice sums are not continued (reference)."""

        def f(k0):
            sph = TMatrix.sphere(2, k0, 0.3, [4.0, 1.0])
            return sph.latticeinteraction.solve(
                treax.Lattice.square(1.0), [0.1, 0.0]
            ).data[0]

        assert _rel(f(4.0 + 1e-9j), f(4.0 - 1e-9j)) > 1e-4


# ------------------------------------------------------------- periodic_to_pw


class TestPeriodicToPw:
    @pytest.mark.parametrize("kz", [0.8, -0.8, 0.3j, -0.3j, 0.0])
    def test_sw_direction_real_axis(self, kz):
        """direction * kz equals treams' flip for the up/down waves of real k."""
        direction = -1 if (np.imag(kz) < 0 or np.real(kz) < 0) else 1
        args = (0.2, 0.1, kz, 0, 2, 1, 0, 1.3)
        np.testing.assert_allclose(
            treax.sw.periodic_to_pw(*args, direction=direction),
            treax.sw.periodic_to_pw(*args),
        )

    @pytest.mark.parametrize("ky", [0.8, -0.8, 0.3j, -0.3j])
    def test_cw_direction_real_axis(self, ky):
        direction = -1 if (np.imag(ky) < 0 or np.real(ky) < 0) else 1
        args = (0.2, ky, 0.0, 0, 0.0, 2, 0, 1.3)
        np.testing.assert_allclose(
            treax.cw.periodic_to_pw(*args, direction=direction),
            treax.cw.periodic_to_pw(*args),
        )

    def test_sw_no_flip(self):
        kz = 0.8 - 0.1j
        up = treax.sw.periodic_to_pw(0.2, 0.1, kz, 0, 2, 1, 0, 1.3, direction=1)
        flipped = treax.sw.periodic_to_pw(0.2, 0.1, kz, 0, 2, 1, 0, 1.3)
        assert not np.isclose(up, flipped)

    @pytest.mark.treaaams
    @pytest.mark.parametrize("kz", [0.8 - 0.1j, -0.8 + 0.1j, 0.3j])
    @pytest.mark.parametrize("direction", [1, -1])
    @pytest.mark.parametrize("poltype", ["helicity", "parity"])
    def test_sw_vs_treaaams(self, treaaams, kz, direction, poltype):
        args = (0.2, 0.1, kz)
        rest = (0, 2, 1, 0, 1.3)
        ours = treax.sw.periodic_to_pw(
            *args, *rest, poltype=poltype, direction=direction
        )
        ref = treaaams.call(
            "sw.periodic_to_pw", *args, *rest, poltype=poltype, direction=direction
        )
        np.testing.assert_allclose(ours, ref, rtol=1e-13)

    @pytest.mark.treaaams
    @pytest.mark.parametrize("ky", [0.8 - 0.1j, -0.8 + 0.1j, 0.3j, 0.8])
    @pytest.mark.parametrize("direction", [1, -1, None])
    def test_cw_vs_treaaams(self, treaaams, ky, direction):
        """Same keyword ``direction`` as treaaams (``None``: treams' flip of ky)."""
        args = (0.2, ky, 0.0, 0, 0.0, 2, 0, 1.3)
        np.testing.assert_allclose(
            treax.cw.periodic_to_pw(*args, direction=direction),
            treaaams.call("cw.periodic_to_pw", *args, direction=direction),
            rtol=1e-13,
        )


# ---------------------------------------------------------------------- S-matrices


class TestSMatrix:
    B = ((0.3, 0.1), (1.2, 0.0), (2.5, 0.4))  # propagating and evanescent orders

    def _interface(self, k0):
        basis = treax.PlaneWaveBasisByComp.default(self.B)
        sm = treax.SMatrices.interface(basis, k0, [2.25, 1.0])
        return np.stack([np.asarray(sm[i, j].data[0]) for i in (0, 1) for j in (0, 1)])

    def test_continuous_across_real_axis(self, complex_frequency):
        assert _rel(self._interface(2.0 - 1e-10j), self._interface(2.0 + 1e-10j)) < 1e-6

    @pytest.mark.parametrize("k0", [2.0 + 0.05j, 2.0 - 0.05j])
    def test_analytic(self, complex_frequency, k0):
        """Beyond treaaams (its SMatrix rejects complex k0): Cauchy-Riemann."""
        h = 1e-7
        d_re = (self._interface(k0 + h) - self._interface(k0 - h)) / (2 * h)
        d_im = (self._interface(k0 + 1j * h) - self._interface(k0 - 1j * h)) / (2j * h)
        assert _rel(d_im, d_re) < 1e-5


def test_config_switch_after_compilation():
    """The jitted lattice kernels see a changed configuration (static argument)."""

    def jump():
        def f(k0):
            sph = TMatrix.sphere(2, k0, 0.3, [4.0, 1.0])
            return sph.latticeinteraction.solve(
                treax.Lattice.square(1.0), [0.1, 0.0]
            ).data[0]

        return _rel(f(4.0 + 1e-9j), f(4.0 - 1e-9j))

    before = jump()
    config.complex_frequency()
    try:
        during = jump()
    finally:
        config.complex_frequency(False)
    assert before > 0.1 and during < 1e-6 and jump() == pytest.approx(before)
