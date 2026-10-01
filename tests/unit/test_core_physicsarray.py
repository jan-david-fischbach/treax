"""Tests for treax.core.PhysicsArray (#54).

References: treams' tests/unit/test_core.py (TestPhysicsArray init/type/lattice/matmul;
the operator tests belong to #55) and test_util.py (TestImplements.test_solve*),
ported with a leading K axis, plus live treams (oracle) for the annotation rules.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import treax
from treax.core._physicsarray import PhysicsArray, solve


def _b2():
    return treax.SphericalWaveBasis([[1, 0, 0], [1, 0, 1]])


class TestTreams:
    def test_init(self):
        b = _b2()
        p = PhysicsArray(np.eye(2)[None], basis=b)
        assert (p.data[0] == np.eye(2)).all() and p.basis == b

    def test_type_error(self):
        with pytest.raises(TypeError):
            PhysicsArray(np.eye(2)[None], basis="fail")

    def test_lattice(self):
        b = treax.PlaneWaveBasisByComp.diffr_orders([0, 0], np.eye(2), 4)
        p = PhysicsArray(jnp.ones((1, len(b))), lattice=treax.Lattice(1, "x"), basis=b)
        assert p.lattice == treax.Lattice(1, "x")

    def test_matmul(self):
        b = _b2()
        p = PhysicsArray([[[1, 1], [2, 2]]], basis=b)
        x = p @ np.array([1, 2])
        assert (x.data == np.array([[3, 6]])).all() and x.basis == b

    def test_rmatmul(self):
        b = _b2()
        p = PhysicsArray([[[1, 1], [2, 2]]], basis=b)
        x = np.array([1, 2]) @ p
        assert (x.data == np.array([[5, 5]])).all() and x.basis == b

    def test_solve(self):
        # util.py TestImplements.test_solve with physics annotations
        m = PhysicsArray([[[1.0, 2], [3, -1]]], poltype=("helicity", "parity"))
        b = PhysicsArray([[7.0, -7]], poltype="helicity")
        a = solve(m, b)
        np.testing.assert_allclose(a.data, [[-1, 4]], atol=1e-14)
        assert a.poltypes == ("parity",)

    def test_solve_multiple(self):
        m = PhysicsArray([[[1.0, 2], [3, -1]]], modetype=("regular", "singular"))
        b = PhysicsArray([[[7.0, 3], [-7, 2]]], modetype=("regular", None))
        a = solve(m, b)
        np.testing.assert_allclose(a.data, [[[-1, 1], [4, 1]]], atol=1e-14)
        assert a.modetypes == ("singular", None)


class TestAnnotations:
    def test_alignment_at_last_axis(self):
        p = PhysicsArray(jnp.ones((1, 2, 3)), poltype=("helicity",))
        assert p.poltypes == (None, "helicity")
        with pytest.raises(ValueError):
            PhysicsArray(jnp.ones((1, 2)), poltype=("helicity", "parity"))

    def test_collapse(self):
        p = PhysicsArray(jnp.ones((1, 2, 2)), modetype=("regular", "singular"))
        assert p.modetype == ("regular", "singular")
        assert PhysicsArray(jnp.ones((1, 2, 2)), modetype="up").modetype == "up"

    def test_collapse_under_jit(self):
        def f(e1, e2):
            p = PhysicsArray(
                jnp.ones((1, 2, 2)), material=(treax.Material(e1), treax.Material(e2))
            )
            assert isinstance(p.material, tuple)  # traced and distinct: not collapsed
            same = PhysicsArray(jnp.ones((1, 2, 2)), material=treax.Material(e1))
            assert isinstance(same.material, treax.Material)  # identical object
            return p.data

        jax.jit(f)(2.0, 3.0)

    def test_casts(self):
        p = PhysicsArray(
            jnp.ones((1, 2)), material=(4, 1, 0), lattice=1.5, kpar=[0.1, 0.2]
        )
        assert p.material == treax.Material(4)
        assert p.lattice == treax.Lattice(1.5)
        assert p.kpar == treax.WaveVector((0.1, 0.2))

    def test_parity_chiral(self):
        with pytest.raises(ValueError, match="chiral"):
            PhysicsArray(jnp.ones((1, 2)), poltype="parity", material=(1, 1, 0.1))
        PhysicsArray(jnp.ones((1, 2)), poltype="helicity", material=(1, 1, 0.1))

    def test_basis_length(self):
        with pytest.raises(ValueError, match="basis of length"):
            PhysicsArray(jnp.ones((1, 3)), basis=_b2())

    def test_material_conflict(self):
        a = PhysicsArray(jnp.ones((1, 2, 2)), material=treax.Material(2))
        b = PhysicsArray(jnp.ones((1, 2, 2)), material=treax.Material(3))
        with pytest.raises(ValueError, match="material"):
            a @ b
        with pytest.raises(ValueError, match="material"):
            a + b
        c = a @ PhysicsArray(jnp.ones((1, 2, 2)))  # passes through (transparent)
        assert c.material == treax.Material(2)

    def test_kpar_lattice_combine(self):
        # compatible tangential wave vectors / lattices of different dimension merge
        a = PhysicsArray(
            jnp.ones((1, 2, 2)),
            kpar=treax.WaveVector(0.1, "z"),
            lattice=treax.Lattice(2),
        )
        b = PhysicsArray(
            jnp.ones((1, 2, 2)), kpar=treax.WaveVector((0.1, 0.3), "zx"),
            lattice=treax.Lattice(1, "x"),
        )  # fmt: skip
        c = a + b
        assert c.kpar == treax.WaveVector((0.1, 0.3), "zx")
        assert c.lattice == treax.Lattice([2, 1], "zx")
        d = PhysicsArray(jnp.ones((1, 2, 2)), kpar=treax.WaveVector(0.2, "z"))
        with pytest.raises(ValueError, match="kpar"):
            a + d

    def test_positions_not_compared(self):
        b1 = treax.SphericalWaveBasis.default(1, positions=[0, 0, 0])
        b2 = treax.SphericalWaveBasis.default(1, positions=[0, 0, 1])
        a = PhysicsArray(jnp.ones((1, 6, 6)), basis=b1)
        out = a @ PhysicsArray(jnp.ones((1, 6, 6)), basis=b2)
        assert out.bases[1] is b2

    def test_transparent(self):
        # treams: an annotation of the contracted axis that the other operand lacks
        # entirely is passed to the result (_core.py:1310)
        mat = treax.Material(2.25)
        a = PhysicsArray(jnp.ones((1, 2, 2)), material=(None, mat))
        out = a @ PhysicsArray(jnp.ones((1, 2, 2)))
        assert out.materials == (None, mat)
        out = PhysicsArray(jnp.ones((1, 2, 2))) @ PhysicsArray(
            jnp.ones((1, 2, 2)), material=(mat, None)
        )
        assert out.materials == (mat, None)

    def test_k0(self):
        p = PhysicsArray(jnp.ones((3, 2)), k0=jnp.arange(1.0, 4.0))
        q = PhysicsArray(jnp.ones((3, 2)))
        assert (q + p).k0 is not None and (q @ p.data[0]).k0 is None
        with pytest.raises(ValueError, match="k0"):
            PhysicsArray(jnp.ones((3, 2)), k0=jnp.ones(2))


class TestOps:
    def test_elementwise(self):
        b = _b2()
        p = PhysicsArray(jnp.full((2, 2), 3.0), basis=b, poltype="helicity")
        for out, ref in (
            (p + 1, 4), (1 + p, 4), (p - 1, 2), (1 - p, -2), (p * 2, 6), (2 * p, 6),
            (p / 3, 1), (-p, -3), (p + p, 6),
        ):  # fmt: skip
            np.testing.assert_array_equal(out.data, ref)
            assert out.basis == b and out.poltype == "helicity"

    def test_inv_transpose(self):
        rng = np.random.default_rng(54)
        data = rng.normal(size=(3, 4, 4)) + 4 * np.eye(4)
        p = PhysicsArray(data, modetype=("singular", "regular"))
        np.testing.assert_allclose(
            (p @ p.inv).data, np.broadcast_to(np.eye(4), (3, 4, 4)), atol=1e-13
        )
        assert p.inv.modetypes == ("regular", "singular")
        assert p.T.modetypes == ("regular", "singular")
        np.testing.assert_array_equal(p.T.data, np.swapaxes(data, 1, 2))

    def test_getitem(self):
        b = treax.SphericalWaveBasis.default(2)
        p = PhysicsArray(jnp.arange(16.0 * 16).reshape(1, 16, 16), basis=b)
        sub = b[b.l == 1]
        q = p[sub, sub]
        assert q.shape == (6, 6) and q.basis == sub
        np.testing.assert_array_equal(q.data[0], np.asarray(p.data[0])[:6, :6])
        r = p[:, np.array([1, 0])]
        assert r.bases[1] == b[np.array([1, 0])] and r.bases[0] == b
        s = p[3]
        assert s.shape == (16,) and s.basis == b
        np.testing.assert_array_equal(s.data[0], np.asarray(p.data[0, 3]))

    def test_jit_grad(self):
        b = treax.SphericalWaveBasis.default(1, positions=jnp.zeros(3))
        mat = treax.Material(jnp.array([2.0, 3.0]))

        def f(data, eps):
            p = PhysicsArray(
                data, jnp.ones(2), b, "helicity", material=treax.Material(eps)
            )
            q = (p @ p.inv) * 2 + p
            return jnp.sum(q.data.real) + jnp.sum(q.material.epsilon)

        data = jnp.broadcast_to(jnp.eye(6) * 2, (2, 6, 6))
        np.testing.assert_allclose(jax.jit(f)(data, mat.epsilon), f(data, mat.epsilon))
        g = jax.grad(f, argnums=(0, 1))(data, mat.epsilon)
        assert all(np.all(np.isfinite(x)) for x in g)

    def test_metadata_error_under_jit(self):
        b1 = treax.SphericalWaveBasis.default(1)
        b2 = b1[::-1]

        @jax.jit
        def f(x):
            return (PhysicsArray(x, basis=b1) @ PhysicsArray(x, basis=b2)).data

        with pytest.raises(ValueError, match="basis"):
            f(jnp.ones((1, 6, 6)))


@pytest.mark.oracle
class TestOracle:
    def test_matmul_annotations(self):
        treams = pytest.importorskip("treams")
        b = treams.SphericalWaveBasis.default(1)
        ours_b = treax.SphericalWaveBasis.default(1)
        rng = np.random.default_rng(541)
        x, y = rng.normal(size=(2, 6, 6))
        mat = (2.25, 1, 0)
        ref = treams.PhysicsArray(x, basis=b, modetype=("singular", "regular")) @ (
            treams.PhysicsArray(y, material=treams.Material(*mat), poltype="parity")
        )
        ours = PhysicsArray(x[None], basis=ours_b, modetype=("singular", "regular")) @ (
            PhysicsArray(y[None], material=mat, poltype="parity")
        )
        np.testing.assert_allclose(ours.data[0], np.asarray(ref), rtol=1e-14)
        assert ours.modetype == ref.modetype
        assert ours.poltype == ref.poltype
        assert ours.basis == ours_b and ref.basis == b  # passed through to both axes
        assert ours.material == treax.Material(*mat)
        assert ref.material == treams.Material(*mat)
