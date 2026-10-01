"""Tests for the ADR-003 PyTree skeleton (treax.core._types, spike #15).

Covers: static/dynamic split (no retrace for new k0 or positions, retrace for new
modes), gradients through positions and k0, metadata checks on ``@``/``solve``,
mode indexing, and jit/no-jit variants.
"""

import chex
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from treax.core._types import (
    HashableArray,
    PhysicsArray,
    SphericalWaveBasis,
    TMatrix,
    solve,
)
from treax.testing import (
    RTOL_TIGHT,
    assert_allclose_c,
    check_transformations,
    jit_variants,
)

K = 3


def toy_mie(basis, k0, radius=0.3, eps=4.0):
    """Made-up Mie-like coefficients (K, N), smooth in k0."""
    l = jnp.asarray(basis.l)  # noqa: E741
    x = k0[:, None] * radius
    xl = x ** (2 * l + 1)
    return (
        -1j * xl * (eps - 1) / (eps + 2 + 0.5 * jnp.asarray(basis.pol)) / (1 + 1j * xl)
    )


def toy_coupling(basis, k0):
    """Dummy translation between different origins (zero within one origin)."""
    pos = basis.positions[basis.pidx]
    same = basis.pidx[:, None] == basis.pidx[None, :]
    d2 = jnp.sum((pos[:, None, :] - pos[None, :, :]) ** 2, axis=-1)
    d = jnp.sqrt(jnp.where(same, 1.0, d2))
    kd = k0[:, None, None] * d
    w = 1.0 / (basis.l[:, None] + basis.l[None, :])
    c = jnp.where(same, 0.0, jnp.exp(1j * kd) / kd * w)
    return PhysicsArray(c, k0, basis, "helicity", ("regular", "singular"))


def cluster(basis, k0):
    tm = TMatrix.from_diagonal(toy_mie(basis, k0), k0, basis)
    return tm.interacted(toy_coupling(basis, k0))


@pytest.fixture
def setup():
    rng = np.random.default_rng(0)
    pos = rng.normal(size=(2, 3)) * 2
    basis = SphericalWaveBasis.default(2, 2, pos)
    k0 = jnp.linspace(1.0, 2.0, K)
    return basis, k0, rng


class TestHashableArray:
    def test_hash_eq(self):
        a = HashableArray(np.arange(6).reshape(3, 2))
        b = HashableArray(np.arange(6).reshape(3, 2))
        c = HashableArray(np.arange(6).reshape(2, 3))
        assert a == b and hash(a) == hash(b)
        assert a != c
        assert not a.array.flags.writeable

    def test_copy_decouples(self):
        x = np.arange(4)
        a = HashableArray(x)
        x[0] = 9
        assert a.array[0] == 0


class TestSphericalWaveBasis:
    def test_default_matches_treams_order(self):
        b = SphericalWaveBasis.default(2)
        np.testing.assert_array_equal(
            b.m, [-1, -1, 0, 0, 1, 1, -2, -2, -1, -1, 0, 0, 1, 1, 2, 2]
        )
        np.testing.assert_array_equal(b.pol, [1, 0] * 8)
        assert len(b) == 16

    @pytest.mark.oracle
    def test_default_oracle(self, treams):
        ref = treams.SphericalWaveBasis.default(3, 2, [[0, 0, 0], [1, 0, 0]])
        b = SphericalWaveBasis.default(3, 2, [[0, 0, 0], [1, 0, 0]])
        for name in ("pidx", "l", "m", "pol"):
            np.testing.assert_array_equal(getattr(b, name), getattr(ref, name))
        assert_allclose_c(b.positions, ref.positions)

    def test_dedup_and_validation(self):
        b = SphericalWaveBasis([(1, 0, 0), (1, 0, 0), (1, 0, 1)])
        assert len(b) == 2
        with pytest.raises(ValueError):
            SphericalWaveBasis([(1, 2, 0)])
        with pytest.raises(ValueError):
            SphericalWaveBasis([(1, 1, 0, 0)])  # pidx 1 without a second position

    def test_static_dynamic_split(self, setup):
        basis, _, _ = setup
        leaves = jax.tree_util.tree_leaves(basis)
        assert len(leaves) == 1 and leaves[0] is basis.positions

    def test_index(self):
        b = SphericalWaveBasis.default(2)
        np.testing.assert_array_equal(b.index(b[[3, 1]]), [3, 1])
        with pytest.raises(ValueError):
            b.index(SphericalWaveBasis.default(3))


class TestNoRetrace:
    def test_k0_and_positions(self, setup):
        basis, k0, rng = setup
        n_traces = 0

        @jax.jit
        def f(basis, k0):
            nonlocal n_traces
            n_traces += 1
            return cluster(basis, k0).data

        f(basis, k0)
        f(basis, k0 + 0.5)
        f(
            eqx.tree_at(
                lambda b: b.positions, basis, jnp.asarray(rng.normal(size=(2, 3)))
            ),
            k0,
        )
        f(SphericalWaveBasis.default(2, 2, rng.normal(size=(2, 3))), k0)  # rebuilt
        assert n_traces == 1
        f(SphericalWaveBasis.default(3, 2, rng.normal(size=(2, 3))), k0)  # new modes
        assert n_traces == 2
        f(basis, k0)  # cached
        assert n_traces == 2

    def test_modetype_change_retraces(self, setup):
        basis, k0, _ = setup
        n_traces = 0

        @jax.jit
        def f(a):
            nonlocal n_traces
            n_traces += 1
            return a.data.sum()

        d = jnp.ones((K, len(basis), len(basis)))
        f(PhysicsArray(d, k0, basis, "helicity", ("singular", "regular")))
        f(PhysicsArray(2 * d, k0 + 1, basis, "helicity", ("singular", "regular")))
        assert n_traces == 1
        f(PhysicsArray(d, k0, basis, "parity", ("singular", "regular")))
        assert n_traces == 2


class TestGrad:
    def test_transformations_positions_k0(self, setup):
        # jit vs no-jit, K axis == loop over k0[i:i+1], finite grads and check_grads
        # w.r.t. positions and k0. The modes are static (closed over by the helper).
        # vmap is checked separately below: positions and k0 have different leading
        # axes, and vmapping k0 would drop the K axis that PhysicsArray requires.
        basis, k0, _ = setup

        def fn(modes, pos, k0):
            return cluster(SphericalWaveBasis(modes, pos), k0).data

        out = check_transformations(
            fn,
            (basis.modes, basis.positions, k0),
            static_argnums=0,
            k_axis_arg=2,
            k_keepdims=True,
            vmap=False,
            grad_argnums=(1, 2),
            check_grads_order=1,
        )
        chex.assert_shape(out, (K, len(basis), len(basis)))

        def loss(pos, k0):
            return jnp.sum(jnp.abs(fn(basis.modes, pos, k0)) ** 2)

        gp, gk = jax.grad(loss, argnums=(0, 1))(basis.positions, k0)
        assert jnp.any(gp != 0) and jnp.any(gk != 0)

    def test_grad_of_pytree(self, setup):
        # Gradient w.r.t. the whole basis PyTree: cotangent lands on positions only.
        basis, k0, _ = setup
        g = jax.grad(lambda b: jnp.sum(jnp.abs(cluster(b, k0).data) ** 2))(basis)
        assert isinstance(g, SphericalWaveBasis) and g.modes == basis.modes
        chex.assert_shape(g.positions, (2, 3))


class TestPhysicsArray:
    @jit_variants
    def test_matmul_inv(self, variant, setup):
        basis, k0, _ = setup
        tm = TMatrix.from_diagonal(toy_mie(basis, k0) + 0.5, k0, basis)
        eye = variant(lambda t: (t @ t.inv).data)(tm)
        chex.assert_shape(eye, (K, len(basis), len(basis)))
        assert_allclose_c(
            eye, np.broadcast_to(np.eye(len(basis)), eye.shape), atol=1e-13
        )
        assert tm.inv.modetypes == ("regular", "singular")

    @jit_variants
    def test_matmul_vector(self, variant, setup):
        basis, k0, _ = setup
        tm = TMatrix.from_diagonal(toy_mie(basis, k0), k0, basis)
        inc = PhysicsArray(jnp.ones((K, len(basis))), k0, basis, "helicity", "regular")
        sca = variant(lambda t, v: t @ v)(tm, inc)
        assert sca.modetypes == ("singular",)
        assert_allclose_c(sca.data, toy_mie(basis, k0), rtol=RTOL_TIGHT)

    def test_matmul_metadata_check(self, setup):
        basis, k0, _ = setup
        tm = TMatrix.from_diagonal(toy_mie(basis, k0), k0, basis)
        with pytest.raises(ValueError, match="modetype"):
            tm @ tm  # regular axis contracted with singular axis
        with pytest.raises(ValueError, match="poltype"):
            tm @ PhysicsArray(tm.data, k0, basis, "parity", ("regular", "singular"))
        other = SphericalWaveBasis.default(1, 1)
        with pytest.raises(ValueError, match="basis"):
            tm @ PhysicsArray(
                jnp.ones((K, len(other))), k0, other, "helicity", "regular"
            )
        # None acts as a wildcard (like a missing annotation in treams).
        out = tm @ PhysicsArray(jnp.ones((K, len(basis))))
        assert out.modetypes == ("singular",)
        # Plain arrays have no K axis (#54).
        out = tm @ jnp.ones(len(basis))
        assert out.shape == (len(basis),) and out.data.shape[0] == K

    def test_metadata_check_under_jit(self, setup):
        basis, k0, _ = setup
        tm = TMatrix.from_diagonal(toy_mie(basis, k0), k0, basis)
        with pytest.raises(ValueError, match="modetype"):
            jax.jit(lambda t: (t @ t).data)(tm)

    @jit_variants
    def test_solve(self, variant, setup):
        basis, k0, _ = setup
        c = toy_coupling(basis, k0)
        tm = TMatrix.from_diagonal(toy_mie(basis, k0), k0, basis)
        res = variant(lambda t, c: t.interacted(c))(tm, c)
        assert res.modetypes == ("singular", "regular")
        a = np.eye(len(basis)) - np.asarray(tm.data) @ np.asarray(c.data)
        # rtol 1e-11: LU in XLA vs LAPACK via NumPy, condition number ~10.
        assert_allclose_c(res.data, np.linalg.solve(a, np.asarray(tm.data)), rtol=1e-11)

    def test_solve_metadata_check(self, setup):
        basis, k0, _ = setup
        tm = TMatrix.from_diagonal(toy_mie(basis, k0) + 1, k0, basis)
        with pytest.raises(ValueError, match="modetype"):
            solve(tm, tm.inv)  # axis 0: singular vs regular

    @jit_variants
    def test_index_by_modes(self, variant, setup):
        basis, k0, _ = setup
        tm = TMatrix.from_diagonal(toy_mie(basis, k0), k0, basis)
        sub = basis[[5, 0, 7]]
        out = variant(lambda t: t[sub, sub])(tm)
        chex.assert_shape(out.data, (K, 3, 3))
        assert out.bases[0].modes == sub.modes
        assert_allclose_c(out.data, np.asarray(tm.data)[:, [5, 0, 7]][:, :, [5, 0, 7]])
        assert_allclose_c(out.bases[0].positions, basis.positions)

    def test_vmap_over_positions(self, setup):
        basis, k0, rng = setup
        pos = jnp.asarray(rng.normal(size=(4, 2, 3)))

        def f(p):
            return cluster(SphericalWaveBasis(basis.modes, p), k0).data

        out = jax.vmap(f)(pos)
        chex.assert_shape(out, (4, K, len(basis), len(basis)))
        assert_allclose_c(out[2], f(pos[2]), rtol=1e-11)

    def test_scalar_k0_promoted(self, setup):
        basis, _, _ = setup
        a = PhysicsArray(jnp.ones((1, len(basis))), 1.5, basis)
        chex.assert_shape(a.k0, (1,))
