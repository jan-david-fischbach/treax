"""Tests for treax.core Lattice and WaveVector (#52).

References: treams' tests/unit/test_lattice.py (ported verbatim) and live treams
(oracle).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from treax import Lattice, WaveVector


class TestLatticeTreams:
    def test_init(self):
        assert Lattice([1]) == Lattice(1, alignment="z")

    def test_init_lattice(self):
        assert Lattice(Lattice([1, 2])) == Lattice([[1, 0], [0, 2]])

    def test_init_invalid_shape(self):
        with pytest.raises(ValueError):
            Lattice([0, 1, 2, 3])

    def test_init_invalid_alignment(self):
        with pytest.raises(ValueError):
            Lattice(1, "a")

    def test_init_volume(self):
        with pytest.raises(ValueError):
            Lattice([[1, 2], [2, 4]])

    def test_square(self):
        assert Lattice.square(1) == Lattice([1, 1])

    def test_cubic(self):
        assert Lattice.cubic(1) == Lattice([1, 1, 1])

    def test_rectangular(self):
        assert Lattice.rectangular(1, 2) == Lattice([1, 2])

    def test_orthorhombic(self):
        assert Lattice.orthorhombic(1, 2, 3) == Lattice([1, 2, 3])

    def test_hexagonal_2d(self):
        assert Lattice.hexagonal(1) == Lattice([[1, 0], [0.5, np.sqrt(0.75)]])

    def test_hexagonal_3d(self):
        assert Lattice.hexagonal(1, 2) == Lattice(
            [[1, 0, 0], [0.5, 0.75**0.5, 0], [0, 0, 2]]
        )

    def test_reciprocal(self):
        rec = Lattice([np.pi, 2 * np.pi]).reciprocal  # jax arrays do not == lists
        assert (rec == np.array([[2, 0], [0, 1]])).all()

    def test_str(self):
        assert str(Lattice(1)) == "1.0"

    def test_repr(self):
        assert (
            repr(Lattice([1, 2]))
            == """Lattice([[1. 0.]
         [0. 2.]], alignment='xy')"""
        )

    def test_sublattice(self):
        assert Lattice(Lattice([1, 2, 3]), "xy") == Lattice([1, 2])

    def test_sublattice_1d(self):
        assert Lattice(Lattice(1), "z") == Lattice(1)

    def test_sublattice_1d_error(self):
        with pytest.raises(ValueError):
            Lattice(Lattice(1), "x")

    def test_sublattice_2d_error(self):
        with pytest.raises(ValueError):
            Lattice(Lattice([1, 2], "zx"), "xy")

    def test_sublattice_find_error(self):
        with pytest.raises(ValueError):
            Lattice(Lattice([[1, 1], [0, 1]]), "x")

    def test_permute(self):
        assert Lattice([1, 2]).permute(4) == Lattice([1, 2], "yz")

    def test_permute_3d(self):
        assert Lattice([1, 2, 3]).permute(2.0) == Lattice(
            [[0, 0, 1], [2, 0, 0], [0, 3, 0]]
        )

    def test_permute_error(self):
        with pytest.raises(ValueError):
            Lattice(1).permute(0.2)

    def test_bool(self):
        assert bool(Lattice(1))

    def test_or(self):
        assert Lattice(1) | Lattice([2, 3]) == Lattice([2, 3, 1])

    def test_or_none(self):
        assert Lattice(1) | None == Lattice(1)

    def test_or_1d(self):
        assert Lattice(1) | Lattice(2, "x") == Lattice([1, 2], "zx")

    def test_or_1d_swapped(self):
        assert Lattice(1, "x") | Lattice(2) == Lattice([2, 1], "zx")

    def test_or_2d(self):
        assert Lattice([1, 2]) | Lattice(1, "x") == Lattice([1, 2])

    def test_or_2d_swapped(self):
        assert Lattice(1, "x") | Lattice([1, 2]) == Lattice([1, 2])

    def test_or_3d(self):
        assert Lattice([1, 2, 3]) | Lattice(1, "x") == Lattice([1, 2, 3])

    def test_or_3d_swapped(self):
        assert Lattice(2, "y") | Lattice([1, 2, 3]) == Lattice([1, 2, 3])

    def test_or_3d_2d(self):
        assert Lattice([1, 2]) | Lattice([2, 3], "yz") == Lattice([1, 2, 3])

    def test_or_3d_2d_error(self):
        with pytest.raises(ValueError):
            Lattice([1, 2]) | Lattice([3, 3], "yz")

    def test_or_3d_x(self):
        assert Lattice(1, "x") | Lattice([2, 3], "yz") == Lattice([1, 2, 3])

    def test_or_3d_y(self):
        assert Lattice(2, "y") | Lattice([3, 1], "zx") == Lattice([1, 2, 3])

    def test_or_error(self):
        with pytest.raises(ValueError):
            Lattice(1) | Lattice(2)

    def test_and_none(self):
        assert Lattice(1) & None is None

    def test_and_same(self):
        assert Lattice(1) & Lattice(1) == Lattice(1)

    def test_and_empty(self):
        with pytest.raises(ValueError):
            Lattice(1) & Lattice(2)

    def test_and_error(self):
        with pytest.raises(ValueError):
            Lattice(1) & Lattice(1, "x")

    def test_and(self):
        assert Lattice([1, 2, 3]) & Lattice([[0, 1], [3, 0]], "zx") == Lattice(
            [[0, 1], [3, 0]], "zx"
        )

    def test_le(self):
        assert Lattice(3) <= Lattice([1, 2, 3])

    def test_le_false(self):
        assert not Lattice(3) >= Lattice([1, 2, 3])

    def test_isdisjoint(self):
        assert Lattice(1).isdisjoint(Lattice([1, 1]))

    def test_isdisjoint_false(self):
        assert not Lattice(1).isdisjoint(Lattice([1, 1, 1]))


class TestWaveVector:
    def test_init(self):
        assert WaveVector(1) == WaveVector((np.nan, np.nan, 1))
        assert WaveVector((1, 2), "zx") == WaveVector((2, np.nan, 1))
        assert WaveVector((1, 2), "yz").defined == (False, True, True)
        assert WaveVector().defined == (False,) * 3
        with pytest.raises(ValueError):
            WaveVector((1, 2), "x")
        with pytest.raises(ValueError):
            WaveVector((1, 2, 3, 4))

    def test_set_ops(self):
        a, b = WaveVector((1, 2)), WaveVector((1, 2, 3))
        assert a | b == a
        assert a & b == b
        assert b <= a
        assert not a <= b
        assert WaveVector(1, "x").isdisjoint(WaveVector((2, 3), "yz"))
        assert not a.isdisjoint(b)
        with pytest.raises(ValueError):
            a | WaveVector((1, 3))

    def test_permute(self):
        assert WaveVector((1, 2)).permute() == WaveVector((np.nan, 1, 2))
        assert WaveVector((1, 2, 3)).permute(2) == WaveVector((2, 3, 1))

    def test_k_axis(self):
        kx = jnp.linspace(0, 1, 4)
        wv = WaveVector((kx, 0.5))
        assert wv.vec.shape == (4, 3)
        np.testing.assert_array_equal(wv[0], kx)
        assert wv.defined == (True, True, False)

    def test_jit_grad(self):
        def f(kx):
            wv = WaveVector((kx, 2 * kx))
            return jnp.sum(wv[0] * wv[1])

        assert jax.jit(f)(1.5) == f(1.5) == 4.5
        assert jax.grad(f)(1.5) == 6.0

    def test_traced_eq_raises(self):
        @jax.jit
        def f(kx):
            return WaveVector((kx, 1)) == WaveVector((1, 1))

        with pytest.raises(ValueError, match="concrete"):
            f(1.0)


class TestLatticeTransformations:
    def test_pytree(self):
        lat = Lattice.hexagonal(1.5, 2)
        leaves, treedef = jax.tree_util.tree_flatten(lat)
        assert len(leaves) == 1
        assert jax.tree_util.tree_unflatten(treedef, leaves) == lat

    def test_jit_grad(self):
        def f(pitch):
            lat = Lattice.hexagonal(pitch)
            return lat.volume + jnp.sum(lat.reciprocal)

        def ref(p):
            return np.sqrt(0.75) * p**2 + 2 * np.pi / p * (
                1 - 1 / np.sqrt(3) + 2 / np.sqrt(3)
            )

        np.testing.assert_allclose(jax.jit(f)(1.3), ref(1.3), rtol=1e-14)
        h = 1e-6
        np.testing.assert_allclose(
            jax.grad(f)(1.3), (ref(1.3 + h) - ref(1.3 - h)) / (2 * h), rtol=1e-8
        )

    def test_traced_sublattice_raises(self):
        @jax.jit
        def f(a):
            return Lattice(Lattice(a), "x").lattice

        with pytest.raises(ValueError, match="concrete"):
            f(jnp.array([1.0, 2.0, 3.0]))

    def test_concrete_lattice_inside_jit(self):
        # a concrete Lattice used inside jit: the volume check must not be staged
        lat = Lattice.square(1.5)

        @jax.jit
        def f(x):
            return Lattice(lat, "xy").lattice * x

        np.testing.assert_allclose(f(2.0), 3 * np.eye(2))


@pytest.mark.oracle
class TestOracle:
    def test_lattices(self):
        treams = pytest.importorskip("treams")
        cases = [
            (1.2, None), ([1, 2], "yz"), ([[1, 0.3], [0.2, 1.4]], None),
            ([[1, 0.3, 0], [0.2, 1.4, 0.1], [0, 0.5, 2]], None),
        ]  # fmt: skip
        for arr, align in cases:
            ours, ref = Lattice(arr, align), treams.Lattice(arr, align)
            assert ours.alignment == ref.alignment
            np.testing.assert_allclose(ours.lattice, ref[...], rtol=1e-15)
            np.testing.assert_allclose(ours.volume, ref.volume, rtol=1e-14)
            np.testing.assert_allclose(ours.reciprocal, ref.reciprocal, rtol=1e-14)
            assert repr(ours) == repr(ref)
