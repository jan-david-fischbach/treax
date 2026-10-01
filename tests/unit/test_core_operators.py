"""Tests for the operators of treax.core (#55).

References: treams' tests/unit/test_operators.py (TestRotate, TestTranslate,
TestChangePoltype, TestPermute; ported with the batch axis of ``r`` as the K axis and
the annotations checked per axis) and live treams (oracle on random inputs).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import treax
from treax import cw, pw, sw


def close(x, y, tol=1e-14):
    return np.all(np.abs(np.asarray(x) - np.asarray(y)) < tol)


class TestRotate:
    def test_sw_invalid(self):
        a = treax.SphericalWaveBasis([[1, 0, 0]])
        b = treax.CylindricalWaveBasis([[1, -1, 0], [1, 1, 0]])
        with pytest.raises(TypeError):  # treams: AttributeError
            treax.rotate(1, basis=(b, a))

    def test_sw(self):
        a = treax.SphericalWaveBasis([[1, 0, 0]])
        b = treax.SphericalWaveBasis([[1, -1, 0], [1, 1, 0]])
        x = treax.rotate(1, 2, 3, basis=(a, b), where=[True, False])
        assert close(x.data, [[[sw.rotate(1, 0, 0, 1, -1, 0, 1, 2, 3), 0]]])
        assert x.bases == (a, b) and x.k0 is None

    def test_cw(self):
        a = treax.CylindricalWaveBasis([[0.1, 0, 0]])
        b = treax.CylindricalWaveBasis([[0.1, 0, 0], [0.1, 1, 0]])
        x = treax.rotate(2, basis=(a, b), where=[True, False])
        assert close(x.data, [[[cw.rotate(0.1, 0, 0, 0.1, 0, 0, 2), 0]]])
        assert x.bases == (a, b)

    def test_cw_invalid(self):
        a = treax.SphericalWaveBasis([[1, 0, 0]])
        b = treax.CylindricalWaveBasis([[1, -1, 0], [1, 1, 0]])
        with pytest.raises(TypeError):
            treax.rotate(1, basis=(a, b))

    def test_pw(self):
        b = treax.PlaneWaveBasisByUnitVector([[1, 0, 0, 0], [0, 1, 0, 0]])
        a = treax.PlaneWaveBasisByUnitVector(
            [[np.cos(2), np.sin(2), 0, 0], [-np.sin(2), np.cos(2), 0, 0]]
        )
        x = treax.rotate(2, basis=b, where=[True, False])
        assert close(x.data, [[[1, 0], [0, 0]]])
        assert x.bases[1] == b
        assert close(np.array(x.bases[0][()][:3]), np.array(a[()][:3]))

    def test_pwp(self):
        b = treax.PlaneWaveBasisByComp([[1, 0, 0], [0, 1, 0]])
        a = treax.PlaneWaveBasisByComp(
            [[np.cos(2), np.sin(2), 0], [-np.sin(2), np.cos(2), 0]]
        )
        x = treax.rotate(2, basis=b, where=[True, False])
        assert close(x.data, [[[1, 0], [0, 0]]])
        assert close(np.array(x.bases[0][()][:2]), np.array(a[()][:2]))

    def test_matmul(self):
        b = treax.SphericalWaveBasis.default(1)
        p = treax.PhysicsArray(np.eye(6)[None], basis=b)
        assert close(
            (treax.Rotate(1, 2, 3) @ p).data, treax.rotate(1, 2, 3, basis=b).data
        )

    def test_rmatmul(self):
        b = treax.SphericalWaveBasis.default(1)
        p = treax.PhysicsArray(np.eye(6)[None], basis=b)
        ref = treax.rotate(-3, -2, -1, basis=b).data
        assert close((p @ treax.Rotate(1, 2, 3).inv).data, ref)

    def test_attribute(self):
        b = treax.SphericalWaveBasis.default(2)
        rng = np.random.default_rng(55)
        t = treax.PhysicsArray(rng.normal(size=(1, 16, 16)), basis=b)
        r = treax.rotate(0.3, 0.4, 0.5, basis=b)
        rinv = treax.rotate(-0.5, -0.4, -0.3, basis=b)
        assert close(t.rotate(0.3, 0.4, 0.5).data, (r @ t @ rinv).data, 1e-13)
        assert close((r @ rinv).data, np.eye(16)[None], 1e-13)
        vec = treax.PhysicsArray(rng.normal(size=(1, 16)), basis=b)
        assert close(vec.rotate(0.3, 0.4, 0.5).data, (r @ vec).data, 1e-13)


class TestTranslate:
    def test_sw(self):
        a = treax.SphericalWaveBasis([[1, 0, 0]])
        b = treax.SphericalWaveBasis([[1, -1, 0], [1, 1, 0]])
        x = treax.translate(
            [[0, 0, 0], [0, 1, 1]], k0=3, basis=(a, b), material=(1, 2, 0),
            where=[True, False],
        )  # fmt: skip
        reg = {"singular": False}
        y = [
            [[sw.translate(1, 0, 0, 1, -1, 0, 0, 0, 0, **reg), 0]],
            [[sw.translate(1, 0, 0, 1, -1, 0, 6, np.pi / 4, np.pi / 2, **reg), 0]],
        ]  # fmt: skip
        assert close(x.data, y)
        assert x.bases == (a, b) and x.poltype == "helicity"
        assert x.material == treax.Material(1, 2, 0) and np.all(x.k0 == 3)

    def test_sw_invalid(self):
        a = treax.SphericalWaveBasis([[1, 0, 0]])
        b = treax.CylindricalWaveBasis([[1, -1, 0], [1, 1, 0]])
        with pytest.raises(TypeError):  # treams: AttributeError
            treax.translate([1, 0, 0], k0=1, basis=(b, a))

    def test_invalid_r(self):
        b = treax.SphericalWaveBasis([[1, -1, 0], [1, 1, 0]])
        with pytest.raises(ValueError):
            treax.translate([1, 0], basis=b, k0=1)

    def test_cw(self):
        a = treax.CylindricalWaveBasis([[0.1, 0, 0]])
        b = treax.CylindricalWaveBasis([[0.1, -1, 0], [0.1, 1, 0]])
        x = treax.translate(
            [[0, 0, 0], [0, 1, 1]], k0=3, basis=(a, b), material=(1, 2, 0),
            where=[True, False],
        )  # fmt: skip
        krr = np.sqrt(18 - 0.01)
        y = [
            [[cw.translate(0.1, 0, 0, 0.1, -1, 0, 0, 0, 0, singular=False), 0]],
            [[cw.translate(0.1, 0, 0, 0.1, -1, 0, krr, np.pi / 2, 1, False), 0]],
        ]  # fmt: skip
        assert close(x.data, y)
        assert x.bases == (a, b) and x.material == treax.Material(1, 2, 0)

    def test_pw(self):
        a = treax.PlaneWaveBasisByUnitVector([[1, 0, 0, 0]])
        b = treax.PlaneWaveBasisByUnitVector([[1, 0, 0, 0], [0.6, 0.8, 0, 0]])
        x = treax.translate(
            [[0, 0, 0], [1, 1, 1]], k0=1, basis=(a, b), where=[True, False]
        )
        y = [
            [[pw.translate(1, 0, 0, 0, 0, 0), 0]],
            [[pw.translate(1, 0, 0, 1, 1, 1), 0]],
        ]
        assert close(x.data, y) and x.bases == (a, b)

    def test_pwp(self):
        a = treax.PlaneWaveBasisByComp([[4, 0, 0]])
        b = treax.PlaneWaveBasisByComp([[4, 0, 0], [4, 1, 0]])
        x = treax.translate(
            [[0, 0, 0], [0, 1, 1]], k0=5, basis=(a, b), where=[True, False]
        )
        y = [
            [[pw.translate(4, 0, 3, 0, 0, 0), 0]],
            [[pw.translate(4, 0, 3, 0, 1, 1), 0]],
        ]
        assert close(x.data, y) and x.modetype == "up"
        assert x.material == treax.Material()

    def test_attribute(self):
        b = treax.SphericalWaveBasis.default(2)
        rng = np.random.default_rng(56)
        t = treax.PhysicsArray(rng.normal(size=(1, 16, 16)), k0=1.3, basis=b)
        r = [0.1, 0.2, -0.3]
        ref = treax.translate(r, basis=b, k0=1.3) @ t
        ref = ref @ treax.translate(-np.array(r), basis=b, k0=1.3)
        assert close(t.translate(r).data, ref.data, 1e-13)


class TestChangePoltype:
    def test_sw(self):
        b = treax.CylindricalWaveBasis([[2, 0, 0], [1, 0, 1]])
        x = treax.changepoltype(basis=b, where=[True, False])
        assert close(x.data, [[[-np.sqrt(0.5), 0], [0, 0]]])
        assert x.bases == (b, b) and x.poltypes == ("helicity", "parity")

    def test_cw(self):
        a = treax.SphericalWaveBasis([[2, 0, 0], [1, 0, 1]])
        x = treax.changepoltype(basis=(a, a), where=[True, False])
        assert close(x.data, [[[-np.sqrt(0.5), 0], [0, 0]]])
        assert x.poltypes == ("helicity", "parity")

    def test_pw(self):
        b = treax.PlaneWaveBasisByUnitVector([[2, 0, 0, 0], [1, 1, 0, 1]])
        x = treax.changepoltype(basis=b, where=[True, False])
        assert close(x.data, [[[-np.sqrt(0.5), 0], [0, 0]]])

    def test_pwp(self):
        b = treax.PlaneWaveBasisByComp([[2, 0, 0], [1, 0, 1]])
        x = treax.changepoltype(basis=b, where=[True, False])
        assert close(x.data, [[[-np.sqrt(0.5), 0], [0, 0]]])

    def test_attribute(self):
        # treams test_core.py TestPhysicsArray.test_changepoltype(_inv)
        b = treax.SphericalWaveBasis([[1, 0, 0], [1, 0, 1]])
        p = treax.PhysicsArray(np.eye(2)[None], basis=b, poltype="helicity")
        x = p.changepoltype.apply_left()
        assert close(x.data, np.sqrt(0.5) * np.array([[[-1, 1], [1, 1]]]))
        assert x.poltypes == ("parity", "helicity")
        x = p.changepoltype.apply_right()
        assert close(x.data, np.sqrt(0.5) * np.array([[[-1, 1], [1, 1]]]))
        assert x.poltypes == ("helicity", "parity")


class TestPermute:
    def test_pw(self):
        a = treax.PlaneWaveBasisByUnitVector([[1, 2, 3, 1], [1, 2, 3, 0]])
        b = treax.PlaneWaveBasisByUnitVector([[2, 3, 1, 1], [2, 3, 1, 0]])
        assert treax.permute(basis=b).bases[0] == a

    def test_pwp(self):
        a = treax.PlaneWaveBasisByComp([[1, 2, 1], [1, 2, 0]], "yz")
        b = treax.PlaneWaveBasisByComp([[1, 2, 1], [1, 2, 0]])
        assert treax.permute(basis=b, k0=5, material=1).bases[0] == a


class TestExpand:
    def test_sw_sw_sing(self):
        a = treax.SphericalWaveBasis([[2, 0, 0]], [0, 1, 1])
        b = treax.SphericalWaveBasis([[1, -1, 0], [1, 1, 0]])
        x = treax.expand(
            (a, b), ("regular", "singular"), k0=3, material=(1, 2, 0),
            where=[True, False],
        )  # fmt: skip
        y = sw.translate(2, 0, 0, 1, -1, 0, 6, 0.25 * np.pi, 0.5 * np.pi)
        assert close(x.data, [[[y, 0]]])
        assert x.bases == (a, b) and x.poltype == "helicity" and np.all(x.k0 == 3)
        assert x.material == treax.Material(1, 2, 0)
        assert x.modetypes == ("regular", "singular")

    def test_cw_cw_sing(self):
        a = treax.CylindricalWaveBasis([[0.2, 0, 0]], [0, 1, 1])
        b = treax.CylindricalWaveBasis([[0.2, -1, 0], [0.2, 1, 0]])
        x = treax.expand(
            (a, b), ("regular", "singular"), k0=3, material=(1, 2, 0),
            where=[True, False],
        )  # fmt: skip
        y = cw.translate(0.2, 0, 0, 0.2, -1, 0, np.sqrt(18 - 0.04), np.pi / 2, 1)
        assert close(x.data, [[[y, 0]]])
        assert x.modetypes == ("regular", "singular") and x.bases == (a, b)

    def test_sw_cw(self):
        a = treax.SphericalWaveBasis([[1, 1, 0]])
        b = treax.CylindricalWaveBasis([[0.3, 1, 0], [0.1, 1, 0]])
        x = treax.expand((a, b), k0=3, material=(1, 4, 0), where=[True, False])
        assert close(x.data, [[[cw.to_sw(1, 1, 0, 0.3, 1, 0, 6), 0]]])
        assert x.modetype == "regular" and x.poltype == "helicity"

    def test_pw_pw(self):
        a = treax.PlaneWaveBasisByUnitVector([[3, 0, 4, 0], [0, 0, 5, 0]])
        b = treax.PlaneWaveBasisByUnitVector([[3, 0, 4, 0], [0, 5, 0, 0]])
        x = treax.expand((a, b), k0=2.5, material=(2, 2, 0), where=[True, False])
        assert close(x.data, [[[1, 0], [0, 0]]])
        assert x.material == treax.Material(2, 2, 0)

    def test_cw_pw(self):
        a = treax.CylindricalWaveBasis([[3, 1, 0]], [1, 2, 3])
        b = treax.PlaneWaveBasisByUnitVector([[0, 4, 3, 0], [0, 4, 3, 1]])
        x = treax.expand((a, b), k0=5, where=[True, False])
        y = pw.to_cw(3, 1, 0, 0, 4, 3, 0) * pw.translate(0, 4, 3, 1, 2, 3)
        assert close(x.data, [[[y, 0]]])
        assert x.modetypes == ("regular", None)

    def test_sw_pw(self):
        a = treax.SphericalWaveBasis([[3, 1, 0]], [1, 2, 3])
        b = treax.PlaneWaveBasisByUnitVector([[0, 4, 3, 0], [0, 4, 3, 1]])
        x = treax.expand((a, b), k0=5, where=[True, False])
        y = pw.to_sw(3, 1, 0, 0, 4, 3, 0) * pw.translate(0, 4, 3, 1, 2, 3)
        assert close(x.data, [[[y, 0]]])
        assert x.modetypes == ("regular", None)

    def test_invalid(self):
        b = treax.SphericalWaveBasis.default(1)
        with pytest.raises(ValueError):
            treax.expand(b, ("singular", "regular"), k0=1)
        with pytest.raises(TypeError):
            treax.expand((treax.CylindricalWaveBasis.default([0], 1), b), k0=1)

    def test_attribute(self):
        # a T-matrix at the origin expanded into a basis with a shifted origin
        b0 = treax.SphericalWaveBasis.default(2)
        b1 = treax.SphericalWaveBasis.default(2, positions=[0.1, 0.2, 0.3])
        rng = np.random.default_rng(57)
        t = treax.PhysicsArray(
            rng.normal(size=(1, 16, 16)), k0=1.2, basis=b0,
            modetype=("singular", "regular"),
        )  # fmt: skip
        out = t.expand(b1)
        ref = treax.expand((b1, b0), "singular", k0=1.2) @ t
        ref = ref @ treax.expand((b0, b1), "regular", k0=1.2)
        assert close(out.data, ref.data, 1e-13)
        assert out.bases[0].compatible(b1)

    def test_k_axis_grad(self):
        pos = jnp.array([[0.0, 0, 0], [0.4, 0.1, -0.2]])

        def f(pos, k0):
            b = treax.SphericalWaveBasis.default(2, 2, pos)
            return treax.expand(b, ("regular", "singular"), k0=k0, material=2.25).data

        k0 = jnp.array([1.0, 1.7])
        full = f(pos, k0)
        assert full.shape == (2, 32, 32)
        assert close(full[1], f(pos, k0[1])[0], 1e-14)
        g = jax.grad(lambda p: jnp.sum(jnp.abs(f(p, k0)) ** 2))(pos)
        assert np.all(np.isfinite(g)) and np.any(g != 0)


class TestExpandLattice:
    def _check(self, x, ref, **ann):
        assert close(x.data, ref)
        for name, val in ann.items():
            got = getattr(x, name)
            if name == "kpar":
                assert got == treax.WaveVector(val), (got, val)
            else:
                assert got == val, (name, got, val)

    def test_sw_1d(self):
        b = treax.SphericalWaveBasis([[1, -1, 0], [1, 1, 0]])
        lattice = treax.Lattice(1)
        x = treax.expandlattice(lattice, 0, basis=b, k0=3, where=[[1, 0], [0, 0]])
        y = sw.translate_periodic(3, 0, lattice[...], [0, 0, 0], [[1], [-1], [0]])
        self._check(
            x, [[[y[0, 0], 0], [0, 0]]], basis=b, poltype="helicity",
            material=treax.Material(), modetype=("regular", "singular"),
            kpar=(np.nan, np.nan, 0), lattice=lattice,
        )  # fmt: skip

    def test_sw_2d(self):
        b = treax.SphericalWaveBasis([[1, -1, 0], [1, 1, 0]])
        lattice = treax.Lattice([[1, 0], [0, 1]])
        x = treax.expandlattice(lattice, [0, 0], basis=b, k0=3, where=[[1, 0], [0, 0]])
        y = sw.translate_periodic(3, [0, 0], lattice[...], [0, 0, 0], [[1], [-1], [0]])
        self._check(
            x, [[[y[0, 0], 0], [0, 0]]], modetype=("regular", "singular"),
            kpar=(0, 0, np.nan), lattice=lattice,
        )  # fmt: skip

    def test_sw_3d(self):
        b = treax.SphericalWaveBasis([[1, -1, 0], [1, 1, 0]])
        lattice = treax.Lattice(np.eye(3))
        x = treax.expandlattice(
            lattice, [0, 0, 0], basis=b, k0=3, where=[[1, 0], [0, 0]]
        )
        y = sw.translate_periodic(
            3, [0, 0, 0], lattice[...], [0, 0, 0], [[1], [-1], [0]]
        )
        self._check(x, [[[y[0, 0], 0], [0, 0]]], kpar=(0, 0, 0), lattice=lattice)

    def test_cw_sw(self):
        a = treax.CylindricalWaveBasis([[0.3, 2, 0]])
        b = treax.SphericalWaveBasis([[1, -1, 0], [1, 1, 0]])
        x = treax.expandlattice(
            2, basis=(a, b), k0=3, material=(1, 4, 0), where=[True, False]
        )
        y = sw.periodic_to_cw(2, 0, 0, 1, -1, 0, 6, 2)
        self._check(
            x, [[[y, 0]]], poltype="helicity", material=treax.Material(1, 4, 0),
            modetype="singular", lattice=treax.Lattice(2), kpar=(np.nan, np.nan, 0.3),
        )  # fmt: skip

    def test_pw_sw(self):
        a = treax.PlaneWaveBasisByUnitVector([[3, 0, 4, 0]])
        b = treax.SphericalWaveBasis([[1, -1, 0], [1, 1, 0]])
        lattice = treax.Lattice([[2, 0], [0, 2]])
        x = treax.expandlattice(
            lattice, [3, 0], basis=(a, b), k0=2.5, material=(1, 4, 0),
            where=[True, False],
        )  # fmt: skip
        y = sw.periodic_to_pw(3, 0, 4, 0, 1, -1, 0, 4)
        self._check(
            x, [[[y, 0]]], kpar=(3, 0, np.nan), lattice=lattice,
            modetypes=(None, "singular"), poltype="helicity",
        )  # fmt: skip

    def test_cw_1d(self):
        b = treax.CylindricalWaveBasis([[0.1, -1, 0], [0.1, 1, 0]])
        lattice = treax.Lattice(1, "x")
        x = treax.expandlattice(lattice, 0, basis=b, k0=3, where=[[1, 0], [0, 0]])
        y = cw.translate_periodic(3, 0, lattice[...], [0, 0, 0], [[0.1], [-1], [0]])
        self._check(
            x, [[[y[0, 0], 0], [0, 0]]], modetype=("regular", "singular"),
            kpar=(0, np.nan, 0.1), lattice=lattice,
        )  # fmt: skip

    def test_cw_2d(self):
        b = treax.CylindricalWaveBasis([[0.1, -1, 0], [0.1, 1, 0]])
        lattice = treax.Lattice([[1, 0], [0, 1]])
        x = treax.expandlattice(lattice, [0, 0], basis=b, k0=3, where=[[1, 0], [0, 0]])
        y = cw.translate_periodic(
            3, [0, 0], lattice[...], [0, 0, 0], [[0.1], [-1], [0]]
        )
        self._check(x, [[[y[0, 0], 0], [0, 0]]], kpar=(0, 0, 0.1), lattice=lattice)

    def test_pw_cw(self):
        a = treax.PlaneWaveBasisByUnitVector([[3, 0, 4, 0]])
        b = treax.CylindricalWaveBasis([[4, -1, 0], [4, 1, 0]])
        lattice = treax.Lattice(2, "x")
        x = treax.expandlattice(
            lattice, 3, basis=(a, b), k0=2.5, material=(1, 4, 0), where=[True, False]
        )
        y = cw.periodic_to_pw(3, 0, 4, 0, 4, -1, 0, 2)
        self._check(
            x, [[[y, 0]]], modetypes=(None, "singular"), lattice=lattice,
            kpar=(3, np.nan, np.nan),
        )  # fmt: skip

    def test_k_axis(self):
        b = treax.SphericalWaveBasis.default(1)
        lattice = treax.Lattice([[1.0, 0], [0.2, 1.1]])
        k0 = jnp.array([2.0, 3.0])
        x = treax.expandlattice(lattice, [0.1, 0.2], basis=b, k0=k0, material=2.0)
        assert x.data.shape == (2, 6, 6)
        y = treax.expandlattice(lattice, [0.1, 0.2], basis=b, k0=3.0, material=2.0)
        assert close(x.data[1], y.data[0], 1e-13)

    def test_attribute(self):
        b = treax.SphericalWaveBasis.default(1)
        t = treax.PhysicsArray(
            jnp.eye(6)[None] * 0.1, k0=2.0, basis=b, modetype=("singular", "regular"),
            lattice=treax.Lattice.square(1.0), kpar=[0.1, 0.2],
        )  # fmt: skip
        x = treax.ExpandLattice() @ t
        ref = treax.expandlattice(basis=(b, b), k0=2.0, lattice=t.lattice, kpar=t.kpar)
        assert close(x.data, (ref @ t).data, 1e-13)


class TestJax:
    def test_k_axis_and_grad(self):
        b = treax.SphericalWaveBasis.default(2)
        k0 = jnp.array([1.0, 1.5, 2.0])
        eps = jnp.array([2.0, 2.25, 2.5 + 0.1j])

        def f(k0, eps, r):
            x = treax.translate(r, basis=b, k0=k0, material=treax.Material(eps))
            return x.data

        r = jnp.array([0.1, -0.2, 0.3])
        full = f(k0, eps, r)
        assert full.shape == (3, 16, 16)
        for i in range(3):
            assert close(full[i], f(k0[i], eps[i], r)[0], 1e-14)
        assert close(jax.jit(f)(k0, eps, r), full, 1e-14)
        g = jax.grad(lambda r: jnp.sum(jnp.abs(f(k0, eps, r)) ** 2))(r)
        assert np.all(np.isfinite(g))

    def test_cw_traced_kz(self):
        @jax.jit
        def f(kz, phi):
            b = treax.CylindricalWaveBasis.default(kz, 2)
            return treax.rotate(phi, basis=b).data

        out = f(jnp.array([0.1, 0.2]), 0.4)
        b = treax.CylindricalWaveBasis.default([0.1, 0.2], 2)
        assert close(out, treax.rotate(0.4, basis=b).data)


@pytest.mark.oracle
@pytest.mark.filterwarnings("ignore:'where' used without 'out'")
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
class TestOracle:
    def test_sw_cw(self):
        treams = pytest.importorskip("treams")
        rng = np.random.default_rng(551)
        r = rng.normal(size=3)
        mat = (2.25 + 0.1j, 1.1, 0.05)
        pos = [[0, 0, 0], [0.5, 0.2, -0.1]]
        cases = [
            (treax.SphericalWaveBasis.default(2, 2, pos),
             treams.SphericalWaveBasis.default(2, 2, pos)),
            (treax.CylindricalWaveBasis.default([0.1, -0.3], 2, 2, pos),
             treams.CylindricalWaveBasis.default([0.1, -0.3], 2, 2, pos)),
        ]  # fmt: skip
        for i, (ours, ref) in enumerate(cases):
            theta = 0.7 if i == 0 else 0.0
            np.testing.assert_allclose(
                treax.translate(r, basis=ours, k0=1.3, material=mat).data[0],
                np.asarray(treams.translate(r, basis=ref, k0=1.3, material=mat)),
                rtol=1e-11, atol=1e-13,
            )  # fmt: skip
            np.testing.assert_allclose(
                treax.rotate(0.3, theta, 0.2, basis=ours).data[0],
                np.asarray(treams.rotate(0.3, theta, 0.2, basis=ref)),
                rtol=1e-12, atol=1e-14,
            )  # fmt: skip
            np.testing.assert_allclose(
                treax.changepoltype(basis=ours).data[0],
                np.asarray(treams.changepoltype(basis=ref)), rtol=1e-15,
            )  # fmt: skip

    def test_pw(self):
        treams = pytest.importorskip("treams")
        rng = np.random.default_rng(552)
        kpars = rng.uniform(-0.8, 0.8, (3, 2))
        r = rng.normal(size=3)
        for align in ("xy", "yz", "zx"):
            ours = treax.PlaneWaveBasisByComp.default(kpars, align)
            ref = treams.PlaneWaveBasisByComp.default(kpars, align)
            np.testing.assert_allclose(
                treax.translate(r, basis=ours, k0=1.3, material=2.25).data[0],
                np.asarray(treams.translate(r, basis=ref, k0=1.3, material=2.25)),
                rtol=1e-13,
            )
            for n in (1, 2):
                np.testing.assert_allclose(
                    treax.permute(n, basis=ours, k0=1.3, material=2.25).data[0],
                    np.asarray(treams.permute(n, basis=ref, k0=1.3, material=2.25)),
                    rtol=1e-13, atol=1e-15,
                )  # fmt: skip

    def test_expand(self):
        treams = pytest.importorskip("treams")
        pos = [[0, 0, 0], [0.5, 0.2, -0.1], [-0.3, 0.6, 0.4]]
        mat = (2.25 + 0.1j, 1.1, 0.05)
        ours = treax.SphericalWaveBasis.default(2, 3, pos)
        ref = treams.SphericalWaveBasis.default(2, 3, pos)
        for mt in ("regular", ("regular", "singular"), "singular"):
            np.testing.assert_allclose(
                treax.expand(ours, mt, k0=1.3, material=mat).data[0],
                np.asarray(treams.expand(ref, mt, k0=1.3, material=mat)),
                rtol=1e-11, atol=1e-13,
            )  # fmt: skip
        ours = treax.CylindricalWaveBasis.default([0.1, -0.3], 2, 3, pos)
        ref = treams.CylindricalWaveBasis.default([0.1, -0.3], 2, 3, pos)
        for mt in ("regular", ("regular", "singular")):
            np.testing.assert_allclose(
                treax.expand(ours, mt, k0=1.3, material=mat).data[0],
                np.asarray(treams.expand(ref, mt, k0=1.3, material=mat)),
                rtol=1e-11, atol=1e-13,
            )  # fmt: skip
        sph = (treax.SphericalWaveBasis.default(2, 3, pos),
               treams.SphericalWaveBasis.default(2, 3, pos))  # fmt: skip
        cyl = (treax.CylindricalWaveBasis.default([0.1, -0.3], 2, 3, pos),
               treams.CylindricalWaveBasis.default([0.1, -0.3], 2, 3, pos))  # fmt: skip
        kp = np.array([[0.1, 0.2], [0.3, -0.4]])
        pwb = (treax.PlaneWaveBasisByComp.default(kp),
               treams.PlaneWaveBasisByComp.default(kp))  # fmt: skip
        q = np.array([[0.1, 0.2, 0.9], [0.3, -0.4, 0.5]])
        pwa = (treax.PlaneWaveBasisByUnitVector.default(q),
               treams.PlaneWaveBasisByUnitVector.default(q))  # fmt: skip
        # treams' pw.to_cw rejects the complex kz of PlaneWaveBasisByComp.kvecs (D36)
        pairs = ((sph, cyl), (sph, pwb), (sph, pwa), (cyl, pwa))
        for (o_to, r_to), (o_in, r_in) in pairs:
            np.testing.assert_allclose(
                treax.expand((o_to, o_in), k0=1.3, material=2.25).data[0],
                np.asarray(treams.expand((r_to, r_in), k0=1.3, material=2.25)),
                rtol=1e-11, atol=1e-13,
            )  # fmt: skip

    def test_expandlattice(self):
        treams = pytest.importorskip("treams")
        pos = [[0, 0, 0], [0.3, 0.2, -0.1]]
        mat = (2.25 + 0.1j, 1.1, 0.05)
        ours = treax.SphericalWaveBasis.default(1, 2, pos)
        ref = treams.SphericalWaveBasis.default(1, 2, pos)
        for lat, kpar in ((1.2, 0.3), ([[1.1, 0], [0.3, 1.2]], [0.1, -0.2])):
            np.testing.assert_allclose(
                treax.expandlattice(lat, kpar, basis=ours, k0=1.3, material=mat)
                .data[0],
                np.asarray(
                    treams.expandlattice(lat, kpar, basis=ref, k0=1.3, material=mat)
                ),
                rtol=1e-7, atol=1e-9,
            )  # fmt: skip
        ours_c = treax.CylindricalWaveBasis.default([0.1], 2, 2, pos)
        ref_c = treams.CylindricalWaveBasis.default([0.1], 2, 2, pos)
        args = (1.2, 0.3)
        kw = {"k0": 1.3, "material": 2.25}
        np.testing.assert_allclose(
            treax.expandlattice(*args, basis=ours_c, **kw).data[0],
            np.asarray(treams.expandlattice(*args, basis=ref_c, **kw)),
            rtol=1e-7, atol=1e-9,
        )  # fmt: skip
