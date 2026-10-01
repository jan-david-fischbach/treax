"""Parity of the treax examples with treams' docs/examples (#63).

Each example runs with reduced sizes (fewer wave numbers, coarser grids) and its key
outputs are compared with the same computation in treams (oracle). The K-batched
versions are compared with the loops.
"""

import numpy as np
import pytest

pytestmark = [
    pytest.mark.oracle,
    pytest.mark.filterwarnings("ignore"),
]


def _treams():
    return pytest.importorskip("treams")


def test_slab(example):
    treams = _treams()
    ex = example("slab")
    k0s = 2 * np.pi * np.linspace(1 / 1000, 1 / 300, 4)
    ours = ex.compute(k0s)
    ref = np.zeros((2, len(k0s), 2))
    for i, k0 in enumerate(k0s):
        pwb = treams.PlaneWaveBasisByComp.default([0, 0.5 * k0])
        slab = treams.SMatrices.slab(50, pwb, k0, ex.MATERIALS)
        ref[0, i] = slab.tr([1, 0])
        ref[1, i] = slab.tr([0, 1])
    np.testing.assert_allclose(ours["tr"], ref, rtol=1e-11)
    np.testing.assert_allclose(ex.compute_batched(k0s)["tr"], ours["tr"], rtol=1e-12)


@pytest.mark.slow  # lattice sums for several bases; ~10-20 s
def test_array_spheres(example):
    treams = _treams()
    ex = example("array_spheres")
    k0s = 2 * np.pi * np.linspace(1 / 600, 1 / 350, 2)
    ours = ex.compute(k0s, lmax=2)
    lattice = treams.Lattice.square(500)
    ref = []
    for k0 in k0s:
        kpar = [0, 0.3 * k0]
        sph = treams.TMatrix.sphere(2, k0, 100, [treams.Material(4, 1, 0.05), 1])
        sph = sph.latticeinteraction.solve(lattice, kpar)
        pwb = treams.PlaneWaveBasisByComp.diffr_orders(kpar, lattice, 0.02)
        plw = treams.plane_wave(kpar, [1, 0, 0], k0=k0, basis=pwb, material=1)
        slab = treams.SMatrices.slab(10, pwb, k0, [1, 3, 1])
        dist = treams.SMatrices.propagation([0, 0, 100], pwb, k0, 1)
        total = treams.SMatrices.stack(
            [slab, dist, treams.SMatrices.from_array(sph, pwb)]
        )
        ref.append(total.tr(plw))
    np.testing.assert_allclose(ours["tr"], ref, rtol=1e-6)


def test_band_structure(example):
    treams = _treams()
    ex = example("band_structure")
    k0s = 2 * np.pi * np.linspace(1 / 2000, 1 / 350, 2)
    ours = ex.compute(k0s, lmax=2)
    lattice = treams.Lattice.square(500)
    for i, k0 in enumerate(k0s):
        sph = treams.TMatrix.sphere(2, k0, 100, [treams.Material(4 + 0.1j, 1, 0.05), 1])
        sph = sph.latticeinteraction.solve(lattice, [0, 0])
        pwb = treams.PlaneWaveBasisByComp.diffr_orders([0, 0], lattice, 0.02)
        slab = treams.SMatrices.slab(10, pwb, k0, [1, 3, 1])
        dist = treams.SMatrices.propagation([0, 0, 100], pwb, k0, 1)
        arr = treams.SMatrices.from_array(sph, pwb)
        x, _ = treams.SMatrices.stack([slab, dist, arr, dist]).bands_kz(210)
        ref = np.sort_complex(x * 210 / np.pi)
        np.testing.assert_allclose(
            np.sort_complex(ours["kz"][i]), ref, rtol=1e-6, atol=1e-8
        )
    batched = ex.compute_batched(k0s, lmax=2)
    for i in range(2):
        np.testing.assert_allclose(
            np.sort_complex(batched["kz"][i]), np.sort_complex(ours["kz"][i]), rtol=1e-9
        )
