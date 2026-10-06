"""Tests for the field operators of treax.core (#56).

References: treams' tests/unit/test_operators.py TestEField (ported against the
treax.special vector waves, rel 1e-13 instead of exact equality) and live treams
(oracle: all fields, bases, polarization and mode types).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import treax
from treax import special as sc


def close(x, y, tol=1e-13):
    x, y = np.asarray(x), np.asarray(y)
    return np.all(np.abs(x - y) <= tol * max(np.abs(y).max(), 1e-300))


R2 = np.array([[0, 1, 2], [3, 4, 5]], float)
POS = np.array([[0, 0, 0], [1, 0, 0]], float)


class TestEField:
    def test_sw_rh(self):
        b = treax.SphericalWaveBasis([[0, 3, -2, 0], [1, 1, 1, 1]], POS)
        x = treax.efield(R2, basis=b, k0=4, poltype="helicity", material=(4, 1, 1))
        rsph = sc.car2sph(R2[:, None] - POS)
        y = sc.vsw_rA(
            np.array([3, 1]), np.array([-2, 1]), 4 * rsph[..., 0] * np.array([1, 3]),
            rsph[..., 1], rsph[..., 2], np.array([0, 1]),
        )  # fmt: skip
        assert close(x.data[0], np.swapaxes(sc.vsph2car(y, rsph), -1, -2))
        assert x.bases == (None, None, b) and x.modetypes[-1] == "regular"

    def test_sw_sh(self):
        b = treax.SphericalWaveBasis([[0, 3, -2, 0], [1, 1, 1, 1]], POS)
        x = treax.efield(
            R2, basis=b, k0=4, poltype="helicity", material=(4, 1, 1),
            modetype="singular",
        )  # fmt: skip
        rsph = sc.car2sph(R2[:, None] - POS)
        y = sc.vsw_A(
            np.array([3, 1]), np.array([-2, 1]), 4 * rsph[..., 0] * np.array([1, 3]),
            rsph[..., 1], rsph[..., 2], np.array([0, 1]),
        )  # fmt: skip
        assert close(x.data[0], np.swapaxes(sc.vsph2car(y, rsph), -1, -2))

    def test_sw_rp(self):
        b = treax.SphericalWaveBasis([[0, 3, -2, 0], [1, 1, 1, 0]], POS)
        x = treax.efield(R2, basis=b, k0=4, poltype="parity", material=(4, 1))
        rsph = sc.car2sph(R2[:, None] - POS)
        y = sc.vsw_rM(
            np.array([3, 1]), np.array([-2, 1]), 8 * rsph[..., 0], rsph[..., 1],
            rsph[..., 2],
        )  # fmt: skip
        assert close(x.data[0], np.swapaxes(sc.vsph2car(y, rsph), -1, -2))

    def test_sw_sp(self):
        b = treax.SphericalWaveBasis([[0, 3, -2, 1], [1, 1, 1, 1]], POS)
        r = np.array([3.0, 4, 5])
        x = treax.efield(
            r, basis=b, k0=4, poltype="parity", material=(4, 1), modetype="singular"
        )
        rsph = sc.car2sph(r[None] - POS)
        y = sc.vsw_N(
            np.array([3, 1]), np.array([-2, 1]), 8 * rsph[..., 0], rsph[..., 1],
            rsph[..., 2],
        )  # fmt: skip
        assert x.data.shape == (1, 3, 2)
        assert close(x.data[0], np.swapaxes(sc.vsph2car(y, rsph), -1, -2))

    def test_cw_rh(self):
        b = treax.CylindricalWaveBasis([[0, 0.3, -2, 0], [1, 0.1, 1, 1]], POS)
        x = treax.efield(R2, basis=b, k0=4, poltype="helicity", material=(4, 1, 1))
        rcyl = sc.car2cyl(R2[:, None] - POS)
        ks = 4 * np.array([1.0, 3.0])
        krho = np.sqrt(ks**2 - np.array([0.3, 0.1]) ** 2)
        y = sc.vcw_rA(
            np.array([0.3, 0.1]), np.array([-2, 1]), krho * rcyl[..., 0],
            rcyl[..., 1], rcyl[..., 2], ks, np.array([0, 1]),
        )  # fmt: skip
        assert close(x.data[0], np.swapaxes(sc.vcyl2car(y, rcyl), -1, -2))

    def test_pw_h(self):
        b = treax.PlaneWaveBasisByUnitVector([[0, 3, 4, 0], [0, 4, 3, 1]])
        x = treax.efield(R2, basis=b, k0=5, poltype="helicity")
        y = sc.vpw_A(
            np.zeros(2), np.array([3.0, 4]), np.array([4.0, 3]), R2[..., None, 0],
            R2[..., None, 1], R2[..., None, 2], np.array([0, 1]),
        )  # fmt: skip
        assert close(x.data[0], np.swapaxes(y, -1, -2))

    def test_pw_p(self):
        b = treax.PlaneWaveBasisByUnitVector([[0, 3, 4, 1], [0, 4, 3, 1]])
        x = treax.efield(R2, basis=b, k0=5, poltype="parity")
        y = sc.vpw_N(
            np.zeros(2), np.array([3.0, 4]), np.array([4.0, 3]), R2[..., None, 0],
            R2[..., None, 1], R2[..., None, 2],
        )  # fmt: skip
        assert close(x.data[0], np.swapaxes(y, -1, -2))

    def test_pwp_h(self):
        b = treax.PlaneWaveBasisByComp([[0, 3, 0], [0, 4, 1]])
        x = treax.efield(R2, basis=b, k0=5, poltype="helicity")
        y = sc.vpw_A(
            np.zeros(2), np.array([3.0, 4]), np.array([4.0, 3]), R2[..., None, 0],
            R2[..., None, 1], R2[..., None, 2], np.array([0, 1]),
        )  # fmt: skip
        assert close(x.data[0], np.swapaxes(y, -1, -2))

    def test_pwp_p(self):
        b = treax.PlaneWaveBasisByComp([[0, 3, 1], [0, 4, 1]])
        x = treax.efield(
            R2, basis=b, k0=1, poltype="parity", material=(5, 5), modetype="down"
        )
        y = sc.vpw_N(
            np.zeros(2), np.array([3.0, 4]), np.array([-4.0, -3]), R2[..., None, 0],
            R2[..., None, 1], R2[..., None, 2],
        )  # fmt: skip
        assert close(x.data[0], np.swapaxes(y, -1, -2))

    def test_invalid(self):
        b = treax.SphericalWaveBasis.default(1)
        with pytest.raises(ValueError):
            treax.efield([1, 0], basis=b, k0=1)
        with pytest.raises(ValueError):
            treax.efield([1, 0, 0], basis=b, k0=1, modetype="up")
        with pytest.raises(ValueError):
            treax.gfield(2, [1, 0, 0], basis=b, k0=1)


class TestUse:
    def test_scattered_field_k_axis(self):
        k0 = jnp.array([1.0, 1.5])
        tm = treax.TMatrix.sphere(1, k0, 0.5, [4.0, 1])
        illu = treax.plane_wave([0, 0, 1], [1, 0], k0=k0, material=1)
        sca = tm @ illu.expand(tm.basis)
        grid = np.array([[[1.0, 0, 0], [0, 1.2, 0.3]], [[0, 0, 2.0], [0.5, 0.5, 0.5]]])
        e = sca.efield(grid)
        assert e.data.shape == (2, 2, 2, 3)
        for i in range(2):
            tm_i = treax.TMatrix.sphere(1, k0[i], 0.5, [4.0, 1])
            illu_i = treax.plane_wave([0, 0, 1], [1, 0], k0=k0[i], material=1)
            ref = (tm_i @ illu_i.expand(tm_i.basis)).efield(grid)
            assert close(e.data[i], ref.data[0], 1e-12)

    def test_jit_grad(self):
        b = treax.SphericalWaveBasis.default(2)
        coef = treax.PhysicsArray(
            jnp.ones((1, len(b))) * 0.1, k0=1.2, basis=b, modetype="singular"
        )

        def intensity(r):
            e = treax.efield(r, basis=b, k0=1.2, modetype="singular") @ coef
            return jnp.sum(jnp.abs(e.data) ** 2)

        r = jnp.array([0.7, -0.4, 1.1])
        assert np.isclose(jax.jit(intensity)(r), intensity(r), rtol=1e-13)
        g = jax.grad(intensity)(r)
        h = 1e-6
        fd = [
            (intensity(r.at[i].add(h)) - intensity(r.at[i].add(-h))) / (2 * h)
            for i in range(3)
        ]
        np.testing.assert_allclose(g, fd, rtol=1e-6)

    def test_operator(self):
        b = treax.SphericalWaveBasis.default(1)
        p = treax.PhysicsArray(jnp.ones((1, 6)), k0=1.0, basis=b, modetype="regular")
        ref = treax.efield([[0.1, 0.2, 0.3]], basis=b, k0=1.0) @ p
        assert close((treax.EField([[0.1, 0.2, 0.3]]) @ p).data, ref.data)
        g = treax.GField(1, [[0.1, 0.2, 0.3]]) @ p
        assert g.data.shape == (1, 1, 3)
        with pytest.raises(NotImplementedError):
            _ = treax.EField([0, 0, 1]).inv


class TestFusedApply:
    """``coefficients.efield(r)`` contracts without the field matrix (spherical)."""

    @pytest.mark.parametrize(
        "poltype, mats", [("helicity", [(4 + 0.1j, 1, 0.1), (1.5, 1, 0.05)]),
                          ("parity", [4 + 0.1j, 1.5])],
    )  # fmt: skip
    def test_equals_matrix(self, poltype, mats):
        k0 = jnp.array([1.0, 1.3])
        spheres = treax.TMatrix.spheres(3, k0, [0.6, 0.7], mats, poltype)
        tm = treax.TMatrix.cluster(spheres, [[0, 0, 0], [2, 0.5, 0]])
        inc = treax.plane_wave([0, 0.3, 1], 1, k0=k0, material=mats[-1],
                               poltype=poltype)  # fmt: skip
        r = np.random.default_rng(0).uniform(-4, 4, (4, 3, 3))
        for coef in (tm.interaction.solve() @ inc.expand(tm.basis),
                     inc.expand(tm.basis)):  # fmt: skip
            for kind in ("efield", "hfield", "dfield", "bfield", "gfield", "ffield"):
                pre = (1,) if kind in ("gfield", "ffield") else ()
                fused = getattr(coef, kind)(*pre, r)
                ref = getattr(coef, kind).eval(*pre, r) @ coef
                assert fused.data.shape == ref.data.shape == (2, 4, 3, 3)
                assert fused.bases == ref.bases and fused.modetypes == ref.modetypes
                assert close(fused.data, ref.data), kind
                op = getattr(treax.core._fields, kind[0].upper() + "Field")(*pre, r)
                assert close((op @ coef).data, ref.data), kind

    def test_jit_grad(self):
        def f(radius, r):
            tm = treax.TMatrix.sphere(2, 1.0, radius, [4, 1])
            inc = treax.plane_wave([0, 0, 1], 1, k0=1.0, material=1)
            sca = tm @ inc.expand(tm.basis)
            return jnp.sum(jnp.abs(sca.efield(r).data) ** 2)

        r = np.array([[1.0, 0.5, 0.3], [-1.2, 0.1, 2.0]])
        assert np.isclose(jax.jit(f)(0.5, r), f(0.5, r), rtol=1e-13)
        h = 1e-6
        fd = (f(0.5 + h, r) - f(0.5 - h, r)) / (2 * h)
        assert np.isclose(jax.grad(f)(0.5, r), fd, rtol=1e-6)


@pytest.mark.oracle
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
class TestOracle:
    def test_all(self):
        treams = pytest.importorskip("treams")
        r = np.array([[0.3, 0.2, 0.5], [1.0, -0.4, 0.2]])
        pos = [[0, 0, 0], [0.1, 0.2, 0.3]]
        kp = [[0.1, 0.2], [0.3, -0.4]]
        q = [[0.1, 0.2, 0.9], [0.3, -0.4, 0.5]]
        cases = [
            ("SphericalWaveBasis", (2, 2, pos), "default", ("regular", "singular")),
            ("CylindricalWaveBasis", ([0.1, -0.3], 2, 2, pos), "default",
             ("regular", "singular")),
            ("PlaneWaveBasisByComp", (kp,), "default", ("up", "down")),
            ("PlaneWaveBasisByUnitVector", (q,), "default", (None,)),
        ]  # fmt: skip
        for name, args, ctor, modetypes in cases:
            ours = getattr(getattr(treax, name), ctor)(*args)
            ref = getattr(getattr(treams, name), ctor)(*args)
            for kind in ("efield", "hfield", "dfield", "bfield", "gfield", "ffield"):
                for poltype in ("helicity", "parity"):
                    mat = (2.25, 1.1, 0.05 if poltype == "helicity" else 0)
                    for mt in modetypes:
                        pre = (-1,) if kind in ("gfield", "ffield") else ()
                        kw = dict(k0=1.3, material=mat, modetype=mt, poltype=poltype)
                        a = getattr(treax, kind)(*pre, r, basis=ours, **kw).data[0]
                        b = np.asarray(getattr(treams, kind)(*pre, r, basis=ref, **kw))
                        assert close(a, b, 1e-12), (name, kind, poltype, mt)
