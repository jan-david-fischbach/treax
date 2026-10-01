# ruff: noqa: B018, B905 (ported verbatim from treams)
"""Tests for the wave bases of treax.core (#53).

References: treams' tests/unit/test_core.py (the basis classes, ported; comparisons of
JAX arrays with lists go through ``np.asarray``) and live treams (oracle).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import treax


class TestSWB:
    def test_init_empty(self):
        b = treax.SphericalWaveBasis([])
        assert b.l.size == 0 and b.m.size == 0 and b.pol.size == 0 and b.pidx.size == 0

    def test_init_numpy(self):
        b = treax.SphericalWaveBasis(np.array([[1, 0, 0]]), [0, 1, 0])
        assert (
            np.all(b.l == [1])
            and np.all(b.m == [0])
            and np.all(b.pol == [0])
            and np.all(b.pidx == [0])
        )

    def test_init_duplicate(self):
        b = treax.SphericalWaveBasis([[0, 1, 0, 0], [0, 1, 0, 0]])
        assert (
            np.all(b.l == [1])
            and np.all(b.m == [0])
            and np.all(b.pol == [0])
            and np.all(b.pidx == [0])
        )

    def test_init_invalid_shape(self):
        with pytest.raises(ValueError):
            treax.SphericalWaveBasis([[0, 0], [0, 0]])

    def test_init_invalid_positions(self):
        with pytest.raises(ValueError):
            treax.SphericalWaveBasis([[1, 0, 0]], [1, 2])

    def test_init_non_int_value(self):
        with pytest.raises(ValueError):
            treax.SphericalWaveBasis([[1.1, 0, 0]])

    def test_init_non_natural_l(self):
        with pytest.raises(ValueError):
            treax.SphericalWaveBasis([[0, 0, 0]])

    def test_init_non_too_large_m(self):
        with pytest.raises(ValueError):
            treax.SphericalWaveBasis([[1, -2, 0]])

    def test_init_invalid_pol(self):
        with pytest.raises(ValueError):
            treax.SphericalWaveBasis([[1, 0, 2]])

    def test_init_unsecified_positions(self):
        with pytest.raises(ValueError):
            treax.SphericalWaveBasis([[1, 1, 0, 0]])

    def test_property_positions(self):
        a = np.array([[1, 2, 3]])
        b = treax.SphericalWaveBasis([[1, 0, 0]], a)
        assert (a == b.positions).all()

    def test_repr(self):
        b = treax.SphericalWaveBasis(
            [[0, 1, 0, 0], [1, 1, 0, 0]], [[0.0, 0, 0], [1, 0, 0]]
        )
        assert (
            repr(b)
            == """SphericalWaveBasis(
    pidx=[0 1],
    l=[1 1],
    m=[0 0],
    pol=[0 0],
    positions=[[0. 0. 0.], [1. 0. 0.]],
)"""
        )

    def test_getitem_plms(self):
        b = treax.SphericalWaveBasis([[0, 2, -1, 1]])
        assert b.plms == ([0], [2], [-1], [1])

    def test_getitem_lms(self):
        b = treax.SphericalWaveBasis([[2, -1, 1]])
        assert b.lms == ([2], [-1], [1])

    def test_getitem_invalid_index(self):
        b = treax.SphericalWaveBasis([[1, 0, 0]])
        with pytest.raises(AttributeError):
            b.fail

    def test_getitem_int(self):
        b = treax.SphericalWaveBasis([[1, 0, 0], [1, 0, 1]])
        assert b[1] == (0, 1, 0, 1)

    def test_getitem_tuple(self):
        b = treax.SphericalWaveBasis([[1, 0, 0], [1, 0, 1]])
        assert (np.array(b[()]) == ([0, 0], [1, 1], [0, 0], [0, 1])).all()

    def test_getitem_slice(self):
        a = treax.SphericalWaveBasis([[1, 0, 0]])
        b = treax.SphericalWaveBasis([[1, 0, 0], [1, 0, 1]])
        assert a == b[:1]

    def test_default(self):
        a = treax.SphericalWaveBasis.default(2, 2, [[0, 0, 0], [1, 0, 0]])
        b = treax.SphericalWaveBasis(
            zip(
                16 * [0] + 16 * [1],
                2 * (6 * [1] + 10 * [2]),
                2 * [-1, -1, 0, 0, 1, 1, -2, -2, -1, -1, 0, 0, 1, 1, 2, 2],
                16 * [1, 0],
            ),
            [[0, 0, 0], [1, 0, 0]],
        )
        assert a == b

    def test_ebcm(self):
        a = treax.SphericalWaveBasis.ebcm(2, 2, positions=[[0, 0, 0], [1, 0, 0]])
        b = treax.SphericalWaveBasis(
            zip(
                16 * [0] + 16 * [1],
                2 * ([2, 2] + 3 * [1, 1, 2, 2] + [2, 2]),
                2 * [-2, -2, -1, -1, -1, -1, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2],
                16 * [1, 0],
            ),
            [[0, 0, 0], [1, 0, 0]],
        )
        assert a == b

    def test_ebcm_mmax(self):
        a = treax.SphericalWaveBasis.ebcm(2, mmax=1)
        b = treax.SphericalWaveBasis(
            zip(
                3 * [1, 1, 2, 2],
                [-1, -1, -1, -1, 0, 0, 0, 0, 1, 1, 1, 1],
                6 * [1, 0],
            ),
        )
        assert a == b

    def test_defaultlmax(self):
        assert treax.SphericalWaveBasis.defaultlmax(60, 2) == 3

    def test_defaultlmax_fail(self):
        with pytest.raises(ValueError):
            treax.SphericalWaveBasis.defaultlmax(1)

    def test_defaultdim(self):
        assert treax.SphericalWaveBasis.defaultdim(3, 2) == 60

    def test_defaultdim_fail(self):
        with pytest.raises(ValueError):
            treax.SphericalWaveBasis.defaultdim(1, -1)

    def test_property_isglobal_true(self):
        b = treax.SphericalWaveBasis([[1, 0, 0], [1, 0, 1]])
        assert b.isglobal

    def test_property_isglobal_false(self):
        b = treax.SphericalWaveBasis(
            [[0, 1, 0, 0], [1, 1, 0, 0]], [[0, 0, 0], [1, 0, 0]]
        )
        assert not b.isglobal

    def test_from_iterable(self):
        a = treax.SphericalWaveBasis.default(1)
        b = treax.SphericalWaveBasis.default(2)
        assert a & b == a

    def test_neq(self):
        b = treax.SphericalWaveBasis.default(1)
        assert not b == []


class TestCWB:
    def test_init_empty(self):
        b = treax.CylindricalWaveBasis([])
        assert b.kz.size == 0 and b.m.size == 0 and b.pol.size == 0 and b.pidx.size == 0

    def test_init_numpy(self):
        b = treax.CylindricalWaveBasis(np.array([[0.5, 0, 0]]), [0, 1, 0])
        assert (
            np.all(np.asarray(b.kz) == [0.5])
            and np.all(b.m == [0])
            and np.all(b.pol == [0])
            and np.all(b.pidx == [0])
        )

    def test_init_duplicate(self):
        b = treax.CylindricalWaveBasis([[0, 1, 0, 0], [0, 1, 0, 0]])
        assert (
            np.all(np.asarray(b.kz) == [1])
            and np.all(b.m == [0])
            and np.all(b.pol == [0])
            and np.all(b.pidx == [0])
        )

    def test_init_invalid_shape(self):
        with pytest.raises(ValueError):
            treax.CylindricalWaveBasis([[0, 0], [0, 0]])

    def test_init_invalid_positions(self):
        with pytest.raises(ValueError):
            treax.CylindricalWaveBasis([[1, 0, 0]], [1, 2])

    def test_init_non_int_value(self):
        with pytest.raises(ValueError):
            treax.CylindricalWaveBasis([[1, 0.2, 0]])

    def test_init_invalid_pol(self):
        with pytest.raises(ValueError):
            treax.CylindricalWaveBasis([[1, 0, 2]])

    def test_init_unsecified_positions(self):
        with pytest.raises(ValueError):
            treax.CylindricalWaveBasis([[1, 1, 0, 0]])

    def test_property_positions(self):
        a = np.array([[1, 2, 3]])
        b = treax.CylindricalWaveBasis([[1, 0, 0]], a)
        assert (a == b.positions).all()

    def test_repr(self):
        b = treax.CylindricalWaveBasis(
            [[0, 1, 0, 0], [1, 1, 0, 0]], [[0.0, 0, 0], [1, 0, 0]]
        )
        assert (
            repr(b)
            == """CylindricalWaveBasis(
    pidx=[0 1],
    kz=[1. 1.],
    m=[0 0],
    pol=[0 0],
    positions=[[0. 0. 0.], [1. 0. 0.]],
)"""
        )

    def test_getitem_pzms(self):
        b = treax.CylindricalWaveBasis([[0, 2, -1, 1]])
        assert tuple(np.asarray(x).tolist() for x in b.pzms) == ([0], [2], [-1], [1])

    def test_getitem_zms(self):
        b = treax.CylindricalWaveBasis([[2, -1, 1]])
        assert tuple(np.asarray(x).tolist() for x in b.zms) == ([2], [-1], [1])

    def test_getitem_invalid_index(self):
        b = treax.CylindricalWaveBasis([[1, 0, 0]])
        with pytest.raises(AttributeError):
            b.fail

    def test_getitem_int(self):
        b = treax.CylindricalWaveBasis([[1, 0, 0], [1, 0, 1]])
        assert b[1] == (0, 1, 0, 1)

    def test_getitem_tuple(self):
        b = treax.CylindricalWaveBasis([[1, 0, 0], [1, 0, 1]])
        assert (np.array(b[()]) == ([0, 0], [1, 1], [0, 0], [0, 1])).all()

    def test_getitem_slice(self):
        a = treax.CylindricalWaveBasis([[1, 0, 0]])
        b = treax.CylindricalWaveBasis([[1, 0, 0], [1, 0, 1]])
        assert a == b[:1]

    def test_default(self):
        a = treax.CylindricalWaveBasis.default(
            [0.3, -0.2], 2, 2, [[0, 0, 0], [1, 0, 0]]
        )
        b = treax.CylindricalWaveBasis(
            zip(
                20 * [0] + 20 * [1],
                2 * (10 * [0.3] + 10 * [-0.2]),
                4 * [-2, -2, -1, -1, 0, 0, 1, 1, 2, 2],
                20 * [1, 0],
            ),
            [[0, 0, 0], [1, 0, 0]],
        )
        assert a == b

    def test_defaultmmax(self):
        assert treax.CylindricalWaveBasis.defaultmmax(112, 4, 2) == 3

    def test_defaultmmax_fail(self):
        with pytest.raises(ValueError):
            treax.CylindricalWaveBasis.defaultmmax(1)

    def test_defaultdim(self):
        assert treax.CylindricalWaveBasis.defaultdim(3, 2, 4) == 120

    def test_defaultdim_fail(self):
        with pytest.raises(ValueError):
            treax.CylindricalWaveBasis.defaultdim(1, -1)

    def test_property_isglobal_true(self):
        b = treax.CylindricalWaveBasis([[1, 0, 0], [1, 0, 1]])
        assert b.isglobal

    def test_property_isglobal_false(self):
        b = treax.CylindricalWaveBasis(
            [[0, 1, 0, 0], [1, 1, 0, 0]], [[0, 0, 0], [1, 0, 0]]
        )
        assert not b.isglobal

    def test_from_iterable(self):
        a = treax.CylindricalWaveBasis.default(0, 1)
        b = treax.CylindricalWaveBasis.default(0, 2)
        assert a & b == a

    def test_neq(self):
        b = treax.CylindricalWaveBasis.default(0, 1)
        assert not b == []

    def test_diffr_orders(self):
        a = treax.CylindricalWaveBasis.diffr_orders(0.1, 1, 2 * np.pi, 1.5)
        b = treax.CylindricalWaveBasis(
            zip(
                *[
                    6 * [-0.9] + 6 * [0.1] + 6 * [1.1],
                    3 * [-1, -1, 0, 0, 1, 1],
                    18 * [1, 0],
                ]
            )
        )
        assert (
            a == b
            and a.lattice == treax.Lattice(2 * np.pi)
            and a.kpar == [np.nan, np.nan, 0.1]
        )


class TestPWBUV:
    def test_init_empty(self):
        b = treax.PlaneWaveBasisByUnitVector([])
        assert b.qx.size == 0 and b.qy.size == 0 and b.qz.size == 0 and b.pol.size == 0

    def test_init_numpy(self):
        b = treax.PlaneWaveBasisByUnitVector(np.array([[0.1, 0.2, 0.2, 0]]))
        assert (
            np.all(np.asarray(b.qx) == [1 / 3])
            and np.all(np.asarray(b.qy) == [2 / 3])
            and np.all(np.asarray(b.qz) == [2 / 3])
            and np.all(b.pol == [0])
        )

    def test_init_duplicate(self):
        b = treax.PlaneWaveBasisByUnitVector([[0.1, 0.2, 0.2, 0], [0.1, 0.2, 0.2, 0]])
        assert (
            np.all(np.asarray(b.qx) == [1 / 3])
            and np.all(np.asarray(b.qy) == [2 / 3])
            and np.all(np.asarray(b.qz) == [2 / 3])
            and np.all(b.pol == [0])
        )

    def test_init_invalid_shape(self):
        with pytest.raises(ValueError):
            treax.PlaneWaveBasisByUnitVector([[0, 0], [0, 0]])

    def test_init_invalid_pol(self):
        with pytest.raises(ValueError):
            treax.PlaneWaveBasisByUnitVector([[1, 0, 0, 2]])

    def test_repr(self):
        b = treax.PlaneWaveBasisByUnitVector([[0.0, 1.0, 0.0, 0], [1, 0, 0, 0]])
        assert (
            repr(b)
            == """PlaneWaveBasisByUnitVector(
    qx=[0. 1.],
    qy=[1. 0.],
    qz=[0. 0.],
    pol=[0 0],
)"""
        )

    def test_getitem_xyzs(self):
        b = treax.PlaneWaveBasisByUnitVector([[0, 4, -3, 1]])
        assert tuple(np.asarray(x).tolist() for x in b.xyzs) == (
            [0],
            [0.8],
            [-0.6],
            [1],
        )

    def test_getitem_xys(self):
        b = treax.PlaneWaveBasisByUnitVector([[0, 4, -3, 1]])
        assert tuple(np.asarray(x).tolist() for x in b.xys) == ([0], [0.8], [1])

    def test_getitem_invalid_index(self):
        b = treax.PlaneWaveBasisByUnitVector([[1, 0, 0, 0]])
        with pytest.raises(AttributeError):
            b.fail

    def test_getitem_int(self):
        b = treax.PlaneWaveBasisByUnitVector([[1, 0, 0, 0], [1, 0, 0, 1]])
        assert b[1] == (1, 0, 0, 1)

    def test_getitem_tuple(self):
        b = treax.PlaneWaveBasisByUnitVector([[1, 0, 0, 0], [1, 0, 0, 1]])
        assert (np.array(b[()]) == ([1, 1], [0, 0], [0, 0], [0, 1])).all()

    def test_getitem_slice(self):
        a = treax.PlaneWaveBasisByUnitVector([[1, 0, 0, 0]])
        b = treax.PlaneWaveBasisByUnitVector([[1, 0, 0, 0], [1, 0, 0, 1]])
        assert a == b[:1]

    def test_default(self):
        a = treax.PlaneWaveBasisByUnitVector.default([0.3, -0.2, 0.1])
        b = treax.PlaneWaveBasisByUnitVector([[0.3, -0.2, 0.1, 1], [0.3, -0.2, 0.1, 0]])
        assert a == b

    def test_property_isglobal_true(self):
        b = treax.PlaneWaveBasisByUnitVector([])
        assert b.isglobal

    def test_from_iterable(self):
        a = treax.PlaneWaveBasisByUnitVector.default([0, 0, 1])
        b = treax.PlaneWaveBasisByUnitVector.default([[0, 0, 1], [0, 1, 0]])
        assert a & b == a

    def test_bycomp(self):
        a = treax.PlaneWaveBasisByComp.default([0, 1], "yz")
        b = treax.PlaneWaveBasisByUnitVector.default([0, 0, 1])
        assert b.bycomp(1, "yz") == a


class TestPWBC:
    def test_init_empty(self):
        b = treax.PlaneWaveBasisByComp([])
        assert b.kx.size == 0 and b.ky.size == 0 and b.kz is None and b.pol.size == 0

    def test_init_numpy(self):
        b = treax.PlaneWaveBasisByComp(np.array([[0.4, 0.2, 0]]), "zx")
        assert (
            np.all(np.asarray(b.kz) == [0.4])
            and np.all(np.asarray(b.kx) == [0.2])
            and np.all(b.ky is None)
            and np.all(b.pol == [0])
        )

    def test_init_duplicate(self):
        b = treax.PlaneWaveBasisByComp([[0.4, 0.2, 0], [0.4, 0.2, 0]])
        assert (
            np.all(np.asarray(b.kx) == [0.4])
            and np.all(np.asarray(b.ky) == [0.2])
            and np.all(b.kz is None)
            and np.all(b.pol == [0])
        )

    def test_init_invalid_shape(self):
        with pytest.raises(ValueError):
            treax.PlaneWaveBasisByComp([[0, 0], [0, 0]])

    def test_init_invalid_pol(self):
        with pytest.raises(ValueError):
            treax.PlaneWaveBasisByComp([[1, 0, 2]])

    def test_repr(self):
        b = treax.PlaneWaveBasisByComp([[0.0, 1.0, 0], [1, 1, 0]], "yz")
        assert (
            repr(b)
            == """PlaneWaveBasisByComp(
    ky=[0. 1.],
    kz=[1. 1.],
    pol=[0 0],
)"""
        )

    def test_from_iterable(self):
        a = treax.PlaneWaveBasisByComp.default([0, 0])
        b = treax.PlaneWaveBasisByComp.default([[0, 0], [0, 1]])
        assert a & b == a

    def test_getitem_int(self):
        b = treax.PlaneWaveBasisByComp([[1, 0, 0], [1, 0, 1]])
        assert b[1] == (1, 0, 1)

    def test_getitem_tuple(self):
        b = treax.PlaneWaveBasisByComp([[1, 0, 0], [1, 0, 1]])
        assert (np.array(b[()]) == ([1, 1], [0, 0], [0, 1])).all()

    def test_getitem_slice(self):
        a = treax.PlaneWaveBasisByComp([[1, 0, 0]])
        # treams accepts the ragged row [1, 0, 0, 1] (zip truncates it); treax raises
        b = treax.PlaneWaveBasisByComp([[1, 0, 0], [1, 0, 1]])
        assert a == b[:1]

    def test_byunitvector(self):
        a = treax.PlaneWaveBasisByUnitVector.default([0, 0, 1])
        b = treax.PlaneWaveBasisByComp.default([0, 1], "yz")
        assert b.byunitvector(1) == a

    def test_diffr_orders(self):
        lattice = treax.Lattice(2 * np.pi * np.eye(2))
        b = treax.PlaneWaveBasisByComp.diffr_orders([0, 0], lattice, 1)
        a = treax.PlaneWaveBasisByComp.default(
            [[0, 0], [0, 1], [1, 0], [-1, 0], [0, -1]]
        )
        assert a <= b and b <= a and b.lattice == lattice and b.kpar == [0, 0, np.nan]


class TestJax:
    def test_pytree_static_modes(self):
        b = treax.CylindricalWaveBasis.default([0.1, 0.2], 2, 2, [[0, 0, 0], [1, 0, 0]])
        leaves, treedef = jax.tree_util.tree_flatten(b)
        assert len(leaves) == 2  # kz and positions; modes are static
        assert jax.tree_util.tree_unflatten(treedef, leaves) == b

    def test_traced_construction_and_grad(self):
        def f(kz, pos):
            b = treax.CylindricalWaveBasis.default(kz, 1, 2, pos)
            return jnp.sum(b.kz**2) + jnp.sum(b.positions)

        kz, pos = jnp.array([0.1, 0.3]), jnp.ones((2, 3))
        assert jax.jit(f)(kz, pos) == f(kz, pos)
        np.testing.assert_allclose(jax.grad(f)(kz, pos), 2 * kz * 2 * 2 * 3)

    def test_index_under_jit(self):
        full = treax.SphericalWaveBasis.default(2)
        sub = full[full.l == 1]

        @jax.jit
        def f(x, basis):
            return x[full.index(basis)]

        np.testing.assert_array_equal(f(jnp.arange(16.0), sub), np.arange(6.0))

    def test_getitem_under_jit(self):
        @jax.jit
        def f(b):
            return b[np.array([0, 3])].kz

        b = treax.CylindricalWaveBasis.default([0.1, 0.2], 1)
        np.testing.assert_array_equal(f(b), [0.1, 0.1])

    def test_compatible(self):
        a = treax.CylindricalWaveBasis.default([0.1], 1)
        b = treax.CylindricalWaveBasis.default([0.2], 1)
        assert a.compatible(b) and a != b
        assert not a.compatible(treax.SphericalWaveBasis.default(1))
        c = treax.PlaneWaveBasisByComp.default([0, 1], "yz")
        assert not c.compatible(treax.PlaneWaveBasisByComp.default([0, 1]))

    def test_set_ops(self):
        a, b = treax.SphericalWaveBasis.default(1), treax.SphericalWaveBasis.default(2)
        assert (a | b) == b and (b - a) == b[6:] and a <= b and not b <= a
        assert (b - a).isdisjoint(a)
        assert (0, 1, 0, 1) in a and (0, 2, 0, 1) not in a

    def test_kvecs_k_axis(self):
        k0 = jnp.array([1.0, 2.0, 3.0])
        eps = jnp.array([2.25, 4.0, 1.5 + 0.1j])
        b = treax.PlaneWaveBasisByComp.default([[0.1, 0.2], [0.3, -0.5]])
        kx, ky, kz = b.kvecs(k0, treax.Material(eps))
        assert kx.shape == ky.shape == kz.shape == (3, 4)
        for i in range(3):
            ref = b.kvecs(k0[i], treax.Material(eps[i]))
            for x, r in zip((kx, ky, kz), ref, strict=True):
                np.testing.assert_allclose(x[i], r, rtol=1e-15)
        uv = b.byunitvector(1.0)
        kvecs = uv.kvecs(k0)
        assert kvecs[0].shape == (3, 4)

    def test_byunitvector_zx(self):
        # D31: treams swaps the components for the misspelled alignment "zy"
        b = treax.PlaneWaveBasisByComp.default([0.6, 0.0], "zx")  # kz = 0.6, kx = 0
        uv = b.byunitvector(1)
        np.testing.assert_allclose(np.asarray(uv.qx), 0, atol=1e-16)
        np.testing.assert_allclose(np.asarray(uv.qy), 0.8)
        np.testing.assert_allclose(np.asarray(uv.qz), 0.6)

    def test_physicsarray_index(self):
        from treax.core._types import PhysicsArray

        b = treax.CylindricalWaveBasis.default([0.1, 0.2], 1)
        arr = PhysicsArray(jnp.arange(12.0)[None], basis=b)
        np.testing.assert_array_equal(arr[b[6:8]].data, [[6.0, 7.0]])


@pytest.mark.oracle
class TestOracle:
    def test_kvecs(self):
        treams = pytest.importorskip("treams")
        rng = np.random.default_rng(53)
        kpars = rng.uniform(-1.5, 1.5, (3, 2))
        mat = (2.25 + 0.1j, 1, 0.05)
        for align in ("xy", "yz", "zx"):
            ours = treax.PlaneWaveBasisByComp.default(kpars, align)
            ref = treams.PlaneWaveBasisByComp.default(kpars, align)
            assert repr(ours) == repr(ref)
            for modetype in ("up", "down"):
                a = ours.kvecs(1.3, mat, modetype)
                r = ref.kvecs(1.3, treams.Material(*mat), modetype)
                np.testing.assert_allclose(a, r, rtol=1e-14)
        q = rng.normal(size=(3, 3))
        ours = treax.PlaneWaveBasisByUnitVector.default(q)
        ref = treams.PlaneWaveBasisByUnitVector.default(q)
        np.testing.assert_allclose(
            ours.kvecs(1.3, mat), ref.kvecs(1.3, mat), rtol=1e-14
        )
        mat = (2.25, 1, 0.05)  # treams' bycomp needs real components
        for align in ("xy", "yz", "zx"):
            a = ours.bycomp(1.3, align, mat)
            r = ref.bycomp(1.3, align, treams.Material(*mat))
            np.testing.assert_allclose(a[()][:2], r[()][:2], rtol=1e-14)

    def test_default_orders(self):
        treams = pytest.importorskip("treams")
        pos = [[0, 0, 0], [1.0, 0.5, 0]]
        for ours, ref in (
            (treax.SphericalWaveBasis.ebcm(3, 2, 2, pos),
             treams.SphericalWaveBasis.ebcm(3, 2, 2, pos)),
            (treax.CylindricalWaveBasis.default([0.1, -0.2], 2, 2, pos),
             treams.CylindricalWaveBasis.default([0.1, -0.2], 2, 2, pos)),
        ):  # fmt: skip
            assert repr(ours) == repr(ref)
        lat = [[1.0, 0.2], [0.1, 1.3]]
        ours = treax.PlaneWaveBasisByComp.diffr_orders([0.1, 0.2], lat, 9)
        ref = treams.PlaneWaveBasisByComp.diffr_orders([0.1, 0.2], lat, 9)
        np.testing.assert_allclose(ours[()][:2], ref[()][:2], rtol=1e-14, atol=1e-15)
