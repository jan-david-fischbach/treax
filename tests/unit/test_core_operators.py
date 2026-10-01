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
