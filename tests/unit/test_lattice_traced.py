"""Traced kpar, lattice vectors and kz in the lattice expansions; nshells (#131)."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import treax
from treax import cw, lattice
from treax.testing import RTOL_LATTICE

K0 = 2 * np.pi / 700
NS = (4, 6)  # estimate_nshells of the 2d sweep below, fixed for speed


@pytest.fixture(scope="module")
def sph():
    return treax.TMatrix.sphere(1, K0, 100, [treax.Material(4), 1])


# static diffraction orders of a representative lattice: the traced lattice of the
# sweep keeps them (PlaneWaveBasisByComp.diffr_orders(..., orders=...))
ORDERS = lattice.diffr_orders_circle(2 * np.pi / 500 * np.eye(2), 0.02)


def _tr(sph, pitch, kx, nshells=None):
    """Transmission of a square array: lattice sums, S-matrix, plane wave."""
    lat = treax.Lattice.square(pitch)
    kpar = jnp.stack([kx, jnp.zeros_like(kx)])
    arr = sph.latticeinteraction.solve(lat, kpar, nshells=nshells)
    pwb = treax.PlaneWaveBasisByComp.diffr_orders(kpar, lat, orders=ORDERS)
    plw = treax.plane_wave(kpar, [1, 0, 0], k0=K0, basis=pwb, material=1)
    return treax.SMatrices.from_array(arr, pwb).tr(plw)[0][0]


def _fd(f, x, h):
    return (f(x + h) - f(x - h)) / (2 * h)


class TestNshells:
    def test_pair_splits_real_and_rec(self):
        args = (1, 1.1, [0.1, 0.2], np.eye(2), [0.1, 0.2, 0.3])
        out = lattice.lsumsw2d_shift_table(*args, nshells=(3, 4))
        real = lattice.realsumsw2d_shift_table(*args, nshells=3)
        rec = lattice.recsumsw2d_shift_table(*args, nshells=4)
        np.testing.assert_array_equal(out, real + rec)
        np.testing.assert_array_equal(
            lattice.lsumsw2d_shift_table(*args, nshells=4),
            lattice.lsumsw2d_shift_table(*args, nshells=(4, 4)),
        )
        with pytest.raises(ValueError, match="n_real, n_rec"):
            lattice.lsumsw2d_shift_table(*args, nshells=(1, 2, 3))

    def test_estimate_records_prepass(self):
        args = (3, 1.1, [0.1, 0.2], np.eye(2), [0.1, 0.2, 0.3])
        n_real, n_rec = lattice.estimate_nshells(lattice.lsumsw2d_shift_table, *args)
        ref = lattice.lsumsw2d_shift_table(*args)
        np.testing.assert_array_equal(
            lattice.lsumsw2d_shift_table(*args, nshells=(n_real, n_rec)), ref
        )
        assert n_real in lattice._real.BUCKETS and n_rec in lattice._real.BUCKETS

    def test_estimate_takes_maximum(self):
        def two(k):
            lattice.lsumsw1d_shift_table(2, 0.5, 0.0, 1.0, [0.0, 0.0, 0.1])
            lattice.lsumsw1d_shift_table(2, k, 0.0, 1.0, [0.0, 0.0, 0.1])

        small = lattice.estimate_nshells(two, 0.5)
        large = lattice.estimate_nshells(two, 20.0)
        assert large[1] > small[1]

    def test_estimate_needs_lattice_sum(self):
        with pytest.raises(ValueError, match="no lattice sum"):
            lattice.estimate_nshells(lambda: None)

    def test_estimate_of_simulation(self, sph):
        ns = lattice.estimate_nshells(
            lambda: [_tr(sph, p, kx) for p in (450.0, 550.0) for kx in (0.0, 0.004)]
        )
        assert ns == NS


def _eager_nshells(fn, *args, **kwargs):
    """The reference: ``fn`` evaluated eagerly with the lattice sums skipped."""
    rec = {}
    token = lattice._real._RECORD.set(rec)
    try:
        fn(*args, **kwargs)
    finally:
        lattice._real._RECORD.reset(token)
    return rec.get("real", 0), rec.get("rec", 0)


def _traced_nshells(fn, *args, outputs=True, **kwargs):
    """``estimate_nshells`` without the fallbacks: fails if this way fails."""
    rec = {}
    token = lattice._real._RECORD.set(rec)
    try:
        lattice._lsum._record_traced(fn, args, kwargs, outputs)
    finally:
        lattice._real._RECORD.reset(token)
    return rec.get("real", 0), rec.get("rec", 0)


#: (kpar, lattice, shifts) of every lattice sum variant
_VARIANTS = {
    "sw3d": ([0.1, 0.2, 0.05], np.diag([1.0, 1.2, 0.9]), [[0.1, 0.2, 0.3], [0, 0, 0]]),
    "sw2d": ([0.1, 0.2], [[1.0, 0.0], [0.3, 1.1]], [[0.1, 0.2], [0.4, 0.0]]),
    "sw2d_shift": (
        [0.1, 0.2],
        [[1.0, 0.0], [0.3, 1.1]],
        [[0.1, 0.2, 0.3], [0.4, 0, 0]],
    ),
    "sw1d": (0.2, 1.3, [0.1, 0.4]),
    "sw1d_shift": (0.2, 1.3, [[0.1, 0.2, 0.3], [0.0, 0.0, 0.4]]),
    "cw2d": ([0.1, 0.2], [[1.0, 0.0], [0.3, 1.1]], [[0.1, 0.2], [0.4, 0.0]]),
    "cw1d": (0.2, 1.3, [0.1, 0.4]),
    "cw1d_shift": (0.2, 1.3, [[0.1, 0.2], [0.4, 0.0]]),
}


class TestEstimateTraced:
    """``estimate_nshells`` runs the pre-passes in one program without the model."""

    @pytest.mark.parametrize("variant", sorted(_VARIANTS))
    @pytest.mark.parametrize(
        ("k", "scale"), [(1.7, 1.0), (np.array([0.3, 4.0]), 1.0), (2.0 + 0.1j, 2.5)]
    )
    def test_matches_eager(self, variant, k, scale):
        kpar, a, r = (np.asarray(x, float) for x in _VARIANTS[variant])
        args = (3, k, kpar / scale, a * scale, r * scale)
        if np.ndim(k):
            args = (3, k[:, None], kpar / scale, a * scale, r * scale)
        f = getattr(lattice, f"lsum{variant}_table")
        ref = _eager_nshells(f, *args)
        assert _traced_nshells(f, *args) == ref
        assert lattice.estimate_nshells(f, *args) == ref

    def test_does_not_evaluate_eagerly(self):
        seen = []

        def fn(k):
            seen.append(isinstance(k, jax.core.Tracer))
            return lattice.lsumsw1d_shift_table(2, k, 0.0, 1.0, [0.0, 0.0, 0.1])

        assert lattice.estimate_nshells(fn, np.array(2.0)) == _eager_nshells(fn, 2.0)
        assert seen[0]

    def test_concrete_control_flow_falls_back(self):
        def fn(k):
            k = k if float(k) > 1 else 2 * k  # needs a concrete k
            return lattice.lsumsw1d_shift_table(2, k, 0.0, 1.0, [0.0, 0.0, 0.1])

        for k in (0.6, 3.0):
            ref = _eager_nshells(fn, np.array(k))
            assert lattice.estimate_nshells(fn, np.array(k)) == ref

    def test_errors_propagate(self):
        def fn(k):
            raise RuntimeError("boom")

        with pytest.raises(RuntimeError, match="boom"):
            lattice.estimate_nshells(fn, np.array(1.0))

    def test_pytree_and_keyword_arguments(self, sph):
        def fn(lat, *, kpar):
            return sph.latticeinteraction.solve(lat, kpar)

        lat, kpar = treax.Lattice.square(450.0), np.array([0.002, 0.0])
        ref = _eager_nshells(fn, lat, kpar=kpar)
        assert _traced_nshells(fn, lat, kpar=kpar) == ref
        assert lattice.estimate_nshells(fn, lat, kpar=kpar) == ref

    def test_vmap_and_map_k_take_maximum(self):
        def one(k):
            return lattice.lsumsw1d_shift_table(2, k, 0.0, 1.0, [0.0, 0.0, 0.1])

        ks = np.array([0.5, 3.0, 20.0])
        ref = _eager_nshells(lambda: [one(k) for k in ks])
        mapped = functools.partial(treax.map_k, jax.vmap(one), batch_size=1, scan=True)
        for fn in (jax.vmap(one), mapped):
            # the inputs cannot leave the vmap/loop trace: host callback instead
            with pytest.raises(jax.errors.UnexpectedTracerError):
                _traced_nshells(fn, ks)
            if lattice._real._has_cpu():  # host callbacks need a CPU device
                assert _traced_nshells(fn, ks, outputs=False) == ref
                assert lattice.estimate_nshells(fn, ks) == ref
            else:  # eager run with traced inputs inside vmap: treams' cap
                assert lattice.estimate_nshells(fn, ks) == (199, 199)

    def test_without_cpu_device(self, monkeypatch):
        """``JAX_PLATFORMS=cuda``: no host callbacks, the outputs still work."""
        monkeypatch.setattr(lattice._real, "_has_cpu", lambda: False)

        def one(k):
            return lattice.lsumsw1d_shift_table(2, k, 0.0, 1.0, [0.0, 0.0, 0.1])

        seen = []

        def fn(ks):
            seen.append(isinstance(ks, jax.core.Tracer))
            return jax.vmap(one)(ks)

        ks = np.array([0.5, 3.0, 20.0])
        assert lattice.estimate_nshells(one, ks[2]) == _eager_nshells(one, ks[2])
        # vmap: the eager run, whose sums see traced inputs and take treams' cap
        assert lattice.estimate_nshells(fn, ks) == (199, 199)
        assert seen == [True, False]

    def test_explicit_nshells_recorded(self, sph):
        def fn(kx):
            return _tr(sph, 500.0, kx, nshells=(3, 4))

        assert _traced_nshells(fn, np.array(0.001)) == (3, 4)
        assert lattice.estimate_nshells(fn, np.array(0.001)) == (3, 4)

    def test_estimate_of_simulation_traced(self, sph):
        def sweep(p, kx):
            return [_tr(sph, pi, ki) for pi in p for ki in kx]

        args = (np.array([450.0, 550.0]), np.array([0.0, 0.004]))
        assert _traced_nshells(sweep, *args) == NS
        assert lattice.estimate_nshells(sweep, *args) == NS


class TestTracedLattice:
    @pytest.mark.slow  # treams' fixed cap: large shell scans to compile, ~20 s
    def test_jit_cap_matches_concrete(self, sph):
        f = jax.jit(functools.partial(_tr, sph, nshells=None))
        np.testing.assert_allclose(
            f(500.0, 0.002), _tr(sph, 500.0, 0.002), rtol=RTOL_LATTICE
        )

    def test_sweep_compiles_once(self, sph):
        f = jax.jit(functools.partial(_tr, sph, nshells=NS))
        for p, kx in ((480.0, 0.0), (500.0, 0.001), (520.0, 0.003)):
            ref = _tr(sph, p, kx)
            np.testing.assert_allclose(f(p, kx), ref, rtol=RTOL_LATTICE)
        assert f._cache_size() == 1

    @pytest.mark.slow  # whole S-matrix chain under grad, ~20 s
    def test_grad_pitch_and_kpar(self, sph):
        g = jax.jit(jax.grad(functools.partial(_tr, sph, nshells=NS), (0, 1)))
        gp, gk = g(500.0, 0.002)
        fdp = _fd(lambda p: _tr(sph, p, 0.002), 500.0, 1e-3)
        fdk = _fd(lambda kx: _tr(sph, 500.0, kx), 0.002, 1e-6)
        np.testing.assert_allclose(gp, fdp, rtol=1e-6)
        np.testing.assert_allclose(gk, fdk, rtol=1e-6)

    def test_vmap_kpar(self, sph):
        kxs = jnp.linspace(0, 0.004, 3)
        out = jax.jit(jax.vmap(lambda kx: _tr(sph, 500.0, kx, NS)))(kxs)
        ref = [_tr(sph, 500.0, kx) for kx in kxs]
        np.testing.assert_allclose(out, ref, rtol=RTOL_LATTICE)

    @pytest.mark.parametrize("dim", [1, 3])
    def test_grad_1d_3d(self, sph, dim):
        def f(pitch, kpar):
            lat = treax.Lattice(pitch) if dim == 1 else treax.Lattice.cubic(pitch)
            kp = kpar if dim == 1 else jnp.stack([kpar, 0.0, 0.0])
            t = sph.latticeinteraction.solve(lat, kp, nshells=(4, 6))
            return jnp.sum(jnp.abs(t.data) ** 2)

        gp, gk = jax.jit(jax.grad(f, (0, 1)))(400.0, 0.001)
        np.testing.assert_allclose(gp, _fd(lambda p: f(p, 0.001), 400.0, 1e-3), 1e-6)
        np.testing.assert_allclose(gk, _fd(lambda k: f(400.0, k), 0.001, 1e-6), 1e-6)


class TestTracedKz:
    @staticmethod
    def _chain(sph, pitch, kz, nshells=None):
        lat = treax.Lattice(pitch)
        chain = sph.latticeinteraction.solve(lat, kz, nshells=nshells)
        cwb = treax.CylindricalWaveBasis.diffr_orders(kz, 1, lat, nkz=1)
        return treax.TMatrixC.from_array(chain, cwb, nshells=nshells)

    def test_traced_kz_matches_concrete(self, sph):
        ns = (4, 4)
        ref = self._chain(sph, 300.0, 0.001, ns).data
        out = jax.jit(lambda p, kz: self._chain(sph, p, kz, ns).data)(300.0, 0.001)
        np.testing.assert_allclose(out, ref, rtol=1e-12, atol=1e-14)

    def test_grad_kz(self, sph):
        def f(p, kz):
            return jnp.sum(jnp.abs(self._chain(sph, p, kz, (4, 4)).data) ** 2)

        gp, gk = jax.jit(jax.grad(f, (0, 1)))(300.0, 0.001)
        np.testing.assert_allclose(gp, _fd(lambda p: f(p, 0.001), 300.0, 1e-3), 1e-6)
        np.testing.assert_allclose(gk, _fd(lambda k: f(300.0, k), 0.001, 1e-6), 1e-6)

    def test_masked_path_equals_grouped(self):
        # 1d lattice of cylinders along x; the same modes as host or traced kz
        kz = np.array([0.1, 0.1, -0.2, -0.2, 0.1, -0.2])
        m = np.array([-1, 1, 0, 1, 0, -1])
        pol = np.array([0, 1, 0, 1, 1, 0])
        pos = np.array([0, 0, 0, 1, 1, 1])
        rs = np.array([[0.0, 0.0, 0.0], [0.1, 0.2, 0.3]])
        ks = np.array([[1.3, 1.6], [1.1, 1.4]])
        kpar = np.array([0.05, 0.1])

        def run(kz):
            modes = (pos, kz, m, pol)
            return cw.translate_periodic(ks, kpar, 2.0, rs, modes, nshells=(8, 8))

        ref = run(kz)
        np.testing.assert_allclose(jax.jit(run)(kz), ref, rtol=1e-13, atol=1e-15)
        # K-dependent kz (concrete): the masked path, one row per wave number
        both = run(np.stack([kz, kz]))
        np.testing.assert_allclose(both, ref, rtol=1e-13, atol=1e-15)
