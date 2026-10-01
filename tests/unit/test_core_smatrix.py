"""Tests for treax.SMatrix/SMatrices (#59).

References: treams' tests/unit/test_smatrix.py (init, interface, slab ported; the
from_array reference values are checked against live treams in the oracle tests) and
K > 1 against single wave numbers.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import treax
from treax import SMatrices


def test_init():
    b = treax.PlaneWaveBasisByComp.default([0, 0])
    sm = SMatrices(np.zeros((2, 2, 2, 2)), basis=b, k0=1)
    assert (sm["up", "down"].data == np.zeros((2, 2))).all()
    assert sm[0, 1].modetypes == ("up", "down")
    with pytest.raises(ValueError):
        SMatrices(np.zeros((3, 2, 2, 2)), basis=b, k0=1)


def test_interface():
    b = treax.PlaneWaveBasisByComp.default([1, 2])
    sm = SMatrices.interface(b, 2, [(2, 2, 1), (9, 1, 2)])
    m = treax.coeffs.fresnel(
        np.array([[2, 6], [2, 10]]),
        np.array([[1j, np.sqrt(31)], [1j, np.sqrt(95)]]),
        np.array([1, 1 / 3]),
    )
    for i in range(2):
        for j in range(2):
            np.testing.assert_allclose(
                sm[i, j].data[0], np.asarray(m[i, j, ::-1, ::-1]), rtol=1e-14
            )
    assert np.all(sm.k0 == 2) and sm.basis == b
    assert sm.material == (treax.Material(9, 1, 2), treax.Material(2, 2, 1))


def test_slab():
    b = treax.PlaneWaveBasisByComp.default([1, 2])
    sm = SMatrices.slab(3, b, 6, [1, 2, 3])
    stest = SMatrices.interface(b, 6, [1, 2])
    stest = stest.add(SMatrices.propagation([0, 0, 3], b, 6, 2))
    stest = stest.add(SMatrices.interface(b, 6, [2, 3]))
    assert sm == stest


def test_energy_conservation():
    b = treax.PlaneWaveBasisByComp.default([[0.1, 0.2]])
    sm = SMatrices.slab([0.4, 0.3], b, 1.5, [1, 2.25, (4, 1, 0.1), 1.2])
    for pol in ([1, 0], [0, 1]):
        ill = treax.plane_wave([0.1, 0.2], pol, k0=1.5, basis=b, material=1)
        t, r = sm.tr(ill)
        np.testing.assert_allclose(t + r, 1, rtol=1e-12)


def test_double_and_bands():
    b = treax.PlaneWaveBasisByComp.default([[0.1, 0.2]])
    cell = SMatrices.slab(0.3, b, 1.0, [1, 2.25, 1])
    two = cell.double()
    ref = cell.add(cell)
    assert two == ref
    kz, v = cell.bands_kz(0.3)
    assert kz.shape == (1, 4) and v.shape == (1, 4, 4)


def test_k_axis_jit_grad():
    b = treax.PlaneWaveBasisByComp.default([[0.1, 0.0]])
    k0 = jnp.array([1.0, 1.4, 2.0])

    def trans(d, k0):
        sm = SMatrices.slab(d, b, k0, [1, 2.25 + 0.05j, 1])
        ill = treax.plane_wave([0.1, 0.0], [1, 0], k0=k0, basis=b, material=1)
        return sm.tr(ill)[0]

    t = trans(0.5, k0)
    assert t.shape == (3,)
    for i in range(3):
        np.testing.assert_allclose(t[i], trans(0.5, k0[i])[0], rtol=1e-13)
    np.testing.assert_allclose(jax.jit(trans)(0.5, k0), t, rtol=1e-13)
    g = jax.grad(lambda d: jnp.sum(trans(d, k0)))(0.5)
    h = 1e-6
    fd = (jnp.sum(trans(0.5 + h, k0)) - jnp.sum(trans(0.5 - h, k0))) / (2 * h)
    np.testing.assert_allclose(g, fd, rtol=1e-6)


@pytest.mark.oracle
@pytest.mark.filterwarnings("ignore")
class TestOracle:
    def test_slab_tr_cd(self):
        treams = pytest.importorskip("treams")
        kp = [[0.1, 0.2], [0.3, -0.1]]
        b, rb = (m.PlaneWaveBasisByComp.default(kp) for m in (treax, treams))
        for pt in ("helicity", "parity"):
            chiral = (2.25 + 0.1j, 1, 0.05 if pt == "helicity" else 0)
            mats = [1, chiral, (4, 1, 0), 1.2]
            a = SMatrices.slab([0.3, 0.2], b, 1.3, mats, poltype=pt)
            r = treams.SMatrices.slab([0.3, 0.2], rb, 1.3, mats, poltype=pt)
            for i in range(2):
                for j in range(2):
                    np.testing.assert_allclose(
                        a[i, j].data[0], np.asarray(r[i, j]), rtol=1e-12, atol=1e-15
                    )
            pol = [1, 0.5j, 0]
            ill = treax.plane_wave(kp[0], pol, k0=1.3, basis=b, material=1, poltype=pt)
            rill = treams.plane_wave(
                kp[0], pol, k0=1.3, basis=rb, material=1, poltype=pt
            )
            np.testing.assert_allclose(np.ravel(a.tr(ill)), r.tr(rill), rtol=1e-12)
            if pt == "helicity":
                np.testing.assert_allclose(np.ravel(a.cd(ill)), r.cd(rill), rtol=1e-8)
            for z in ((0, 0), (0.1, 0.4)):
                for x, y in zip(
                    treax.chirality_density(b, 1.3, 2.25, pt, z),
                    treams.chirality_density(rb, 1.3, 2.25, pt, z),
                    strict=True,
                ):
                    np.testing.assert_allclose(x[0], np.asarray(y), rtol=1e-13)
            for x, y in zip(
                treax.poynting_avg_z(b, 1.3, 2.25, pt),
                treams.poynting_avg_z(rb, 1.3, 2.25, pt),
                strict=True,
            ):
                np.testing.assert_allclose(x[0], np.asarray(y), rtol=1e-13)
        np.testing.assert_allclose(
            np.sort_complex(np.asarray(a.bands_kz(0.5)[0][0])),
            np.sort_complex(r.bands_kz(0.5)[0]), rtol=1e-10,
        )  # fmt: skip

    def test_from_array(self):
        treams = pytest.importorskip("treams")
        rb = treams.PlaneWaveBasisByComp.diffr_orders([0.5, -1], np.eye(2), 7)
        b = treax.PlaneWaveBasisByComp.diffr_orders([0.5, -1], np.eye(2), 7)
        rtm = treams.TMatrix.sphere(3, 3, [0.2], [4, 1])
        rtm = rtm.latticeinteraction.solve(rb.lattice, rb.kpar[:2])
        tm = treax.TMatrix.sphere(3, 3, [0.2], [4, 1])
        tm = tm.latticeinteraction.solve(b.lattice, [0.5, -1])
        sm = SMatrices.from_array(tm, b)
        ref = treams.SMatrices.from_array(rtm, rb)
        for i in range(2):
            for j in range(2):
                np.testing.assert_allclose(
                    sm[i, j].data[0], np.asarray(ref[i, j]), rtol=1e-7, atol=1e-9
                )


def test_tr_jit_equals_eager():
    # regression: under jit the two side materials are tracers and must not be taken
    # as equal when reading SMatrices.material (found by the #64 gradient checks)
    b = treax.PlaneWaveBasisByComp.default([[0.2, 0.1]])

    def f(d):
        sm = SMatrices.slab(d, b, 1.3, [1.0, 2.25 + 0.1j, 1.2])
        ill = treax.plane_wave([0.2, 0.1], [1, 0.5j], k0=1.3, basis=b, material=1)
        return jnp.stack(sm.tr(ill))

    np.testing.assert_allclose(jax.jit(f)(0.5), f(0.5), rtol=1e-13)
