"""Tests for the reciprocal-space Ewald sums treax.lattice.recsum*_table (#40).

References: treams golden data (``lattice_rec``) and live treams (oracle), compared
relative to the largest entry per wave number (ADR-005). Inputs and helpers are
shared with test_lattice_real.py.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_lattice_real import A2, A3, LATTICES, LMAX, PARAMS, assert_rel_max

from treax import lattice
from treax.lattice import _reciprocal
from treax.testing import load_golden

NAMES = ["sw3d", "sw2d", "cw2d", "sw1d", "cw1d"]


def fn(name):
    return getattr(lattice, f"recsum{name}_table")


@pytest.fixture(scope="module")
def g():
    return load_golden("lattice_rec")


class TestGolden:
    @pytest.mark.parametrize("name", NAMES)
    def test_values(self, g, name):
        # all (kpar, r) cases of a variant in one batched call (one compilation)
        n = len(PARAMS[name])
        kpar = np.stack([np.asarray(PARAMS[name][i][0], float) for i in range(n)])
        r = np.stack([np.asarray(PARAMS[name][i][1], float) for i in range(n)])
        res = np.asarray(fn(name)(LMAX, g["k"][:, None], kpar, LATTICES[name], r))
        for i in range(n):
            ref = g[f"{name}_{i}"]
            assert_rel_max(res[:, i], ref)
            # treams' early returns (symmetry zeros) are exact zeros in treax too
            np.testing.assert_array_equal(res[:, i][ref == 0], 0)

    @pytest.mark.parametrize("name", ["sw1d", "cw1d"])
    def test_wood_anomaly(self, g, name):
        # |kpar + G| = k: treams' regularised _redincgamma (finite, as treams)
        res = fn(name)(LMAX, g["wood_k"], 0.1, 1.3, 0.2)
        assert np.all(np.isfinite(res))
        assert_rel_max(res, g[f"wood_{name}"])


SHIFTS = {
    "sw2d_shift": (A2, [((0.1, 0.2), (0.2, 0.1, 0.3))]),
    "sw1d_shift": (1.3, [(0.1, (0.2, 0.1, 0.3)), (0.1, (0.02, -0.03, 0.3))]),
    "cw1d_shift": (1.3, [(0.1, (0.2, 0.1)), (0.1, (0.2, -0.4))]),
}
# treams' odd-order Kambe series (D4) at small off-axis shifts: 1.4e-12 (#104)
RTOL_SHIFT = {("sw1d_shift", 1): 1e-11}


class TestShift:
    @pytest.mark.parametrize("name", list(SHIFTS))
    def test_values(self, g, name):
        a, params = SHIFTS[name]
        kpar = np.stack([np.asarray(p[0], float) for p in params])
        r = np.stack([np.asarray(p[1], float) for p in params])
        res = np.asarray(fn(name)(LMAX, g["k"][:, None], kpar, a, r))
        for i in range(len(params)):
            rtol = RTOL_SHIFT.get((name, i), 1e-12)
            assert_rel_max(res[:, i], g[f"{name}_{i}"], rtol)

    def test_eta_independence(self):
        # real + reciprocal part does not depend on eta: checks the shifted sums
        # (with their imaginary-eta Kambe integrals, #104) without treams
        k = np.array([0.3, 1.1, 2.5])
        r = np.array([0.02, -0.03, 0.3])
        eta = np.asarray(lattice.ewald_eta(0, k, 1.3, 1))

        def total(f):
            e = eta * f
            real = lattice.realsumsw1d_shift_table(2, k, 0.1, 1.3, r, e, nshells=64)
            rec = fn("sw1d_shift")(2, k, 0.1, 1.3, r, e, nshells=64)
            return real + rec

        assert_rel_max(total(0.8), total(1.0), 1e-13)

    def test_dispatch_unshifted(self):
        # a zero perpendicular shift gives the unshifted sum
        res = fn("cw1d_shift")(2, np.array([1.1]), 0.1, 1.3, np.array([0.2, 0.0]))
        assert_rel_max(res, fn("cw1d")(2, np.array([1.1]), 0.1, 1.3, 0.2))


class TestTruncation:
    def test_beyond_treams_cap(self):
        # D12: at k a = 30 the 3d sum needs 16 shells, treams stops at 9
        k = np.array([30.0])
        kpar, r = np.array([0.1, 0.2, 0.3]), np.array([0.2, 0.1, 0.35])
        eta = lattice.ewald_eta(0, k, np.eye(3), 3)
        n = _reciprocal._rec_nshells(3, 2, k, kpar, np.eye(3), eta)
        assert n > lattice._real.MAX_SHELLS[3]
        res = fn("sw3d")(2, k, kpar, np.eye(3), r)
        assert_rel_max(res, fn("sw3d")(2, k, kpar, np.eye(3), r, nshells=24))

    def test_traced_k(self):
        # inside jit: treams' cap (19 shells in 2d), same values
        kpar, r = np.array([0.1, 0.2]), np.array([0.2, 0.1])
        k = np.array([1.1, 2.5])
        eager = fn("cw2d")(1, k, kpar, A2, r)
        traced = jax.jit(lambda k: fn("cw2d")(1, k, kpar, A2, r))(k)
        assert_rel_max(traced, eager)

    def test_grad_k(self):
        kpar, r = np.array([0.1, 0.2, 0.3]), np.array([0.2, 0.1, 0.35])
        grad = jax.grad(
            lambda k: jnp.abs(fn("sw3d")(1, k, kpar, A3, r, nshells=3)).sum()
        )(1.1)
        assert np.isfinite(grad)

    def test_redincgamma_small(self):
        # treams' constants for |z| < 1e-6 (_esum.pyx:59-100)
        z = jnp.array([1e-8 + 0j, 0.5 - 0.2j])
        out = _reciprocal._redincgamma([1.0], z)
        assert out[0, 0] == 1
        assert np.isclose(out[1, 0], np.exp(-z[1]) / (-z[1]))


@pytest.mark.oracle
class TestOracle:
    @pytest.mark.parametrize("name", NAMES + list(SHIFTS))
    def test_random(self, name):
        la = pytest.importorskip("treams.lattice")
        rng = np.random.default_rng(40)
        a = LATTICES[name]
        k = np.concatenate([rng.uniform(0.2, 8, 3), [rng.uniform(1, 3) + 0.3j]])
        dim = 1 if np.ndim(a) == 0 else np.shape(a)[0]
        nr = {"sw2d_shift": 3, "sw1d_shift": 3, "cw1d_shift": 2}.get(name, dim)
        kpar = rng.uniform(-0.5, 0.5, dim) if dim > 1 else rng.uniform(-0.5, 0.5)
        r = rng.uniform(-0.4, 0.4, nr) if nr > 1 else rng.uniform(-0.4, 0.4)
        ls = np.arange(LMAX + 1)[:, None]
        ms = np.arange(-LMAX, LMAX + 1)[None, :]
        if name.startswith("cw"):
            modes = (np.arange(-LMAX, LMAX + 1),)
        elif name == "sw1d":
            modes = (ls[:, 0],)
        else:
            modes = (ls, ms)
        ref_fn = getattr(la, f"recsum{name}")
        with np.errstate(all="ignore"):
            ref = np.array([ref_fn(*modes, kk, kpar, a, r, 0) for kk in k])
        if len(modes) == 2:
            ref = np.where(np.abs(ms) <= ls, ref, 0)
        # 1d spherical shift: treams' D4 series error (#104)
        rtol = 1e-10 if name == "sw1d_shift" else 1e-12
        assert_rel_max(fn(name)(LMAX, k, kpar, a, r), ref, rtol)


class TestSpecialShifts:
    """Shifted sums skip the general branch when all shifts are special (#150).

    A batch with only in-plane (on-axis, on-line) shifts runs the special branch, a
    mixed batch runs both; the entries agree with separate evaluations.
    """

    @pytest.mark.parametrize(
        "name, a, kpar, special, general",
        [
            ("lsumsw2d_shift_table", np.array([[1.2, 0.0], [0.3, 1.1]]), [0.1, -0.2],
             [0.3, -0.2, 0.0], [0.3, -0.2, 0.25]),
            ("lsumsw1d_shift_table", 1.3, 0.2, [0.0, 0.0, 0.4], [0.2, -0.1, 0.4]),
            ("lsumcw1d_shift_table", 1.3, 0.2, [0.4, 0.0], [0.4, 0.3]),
        ],
    )  # fmt: skip
    def test_mixed_equals_separate(self, name, a, kpar, special, general):
        fn = getattr(lattice, name)
        k = np.array([2.1, 3.4 + 0.01j])[:, None]
        kp = np.broadcast_to(np.asarray(kpar, float), (2, 1, *np.shape(kpar)))
        rs = np.array([special, general])

        def f(r):
            return fn(3, k, kp, a, r, nshells=(4, 4))

        mixed = jax.jit(f)(rs)
        for i, r in enumerate(rs):
            alone = jax.jit(f)(r[None])
            np.testing.assert_allclose(mixed[:, i], alone[:, 0], rtol=1e-13, atol=1e-15)
        vm = jax.vmap(f, in_axes=1, out_axes=1)(rs[None, :, None])[:, :, 0]
        np.testing.assert_allclose(vm, mixed, rtol=1e-13, atol=1e-15)
