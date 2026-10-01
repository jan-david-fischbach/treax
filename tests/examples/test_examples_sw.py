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


def _intensity(treams, inc, sca, grid, valid):
    out = np.full(grid.shape[:-1], np.nan)
    e = np.asarray(inc.efield(grid[valid]) + sca.efield(grid[valid]))
    out[valid] = 0.5 * np.sum(np.abs(e) ** 2, -1)
    return out


def _lattice_ez(treams, inc, sca, grid, valid):
    out = np.full(grid.shape[:-1], np.nan)
    vals = []
    for r in grid[valid]:
        swb = treams.SphericalWaveBasis.default(1, positions=[r])
        field = sca.expandlattice(basis=swb).efield(r)
        vals.append(np.real(inc.efield(r)[2] + field[2]))
    out[valid] = vals
    return out


def test_sphere(example):
    treams = _treams()
    ex = example("sphere")
    k0s = 2 * np.pi * np.linspace(1 / 700, 1 / 300, 4)
    ours = ex.compute(k0s, npts=11)
    mats = [treams.Material(16 + 0.5j), treams.Material()]
    spheres = [treams.TMatrix.sphere(4, k0, 75, mats) for k0 in k0s]
    area = np.pi * 75**2
    swb1 = treams.SphericalWaveBasis.default(1)
    ref = dict(
        xs_sca=[tm.xs_sca_avg / area for tm in spheres],
        xs_ext=[tm.xs_ext_avg / area for tm in spheres],
        xs_sca1=[tm[swb1].xs_sca_avg / area for tm in spheres],
        xs_ext1=[tm[swb1].xs_ext_avg / area for tm in spheres],
    )
    for key, val in ref.items():
        np.testing.assert_allclose(ours[key], val, rtol=1e-11, err_msg=key)
    tm = spheres[-1]
    inc = treams.plane_wave([0, 0, tm.k0], 1, k0=tm.k0, material=tm.material)
    sca = tm @ inc.expand(tm.basis)
    grid = ex.grid_xz(100, 11)
    valid = tm.valid_points(grid, [75])
    e = np.asarray(inc.efield(grid[valid]) + sca.efield(grid[valid]))
    np.testing.assert_allclose(
        ours["intensity"][valid], 0.5 * np.sum(np.abs(e) ** 2, -1), rtol=1e-11
    )
    batched = ex.compute_batched(k0s)
    for key in ref:
        np.testing.assert_allclose(batched[key], ours[key], rtol=1e-13, err_msg=key)


def test_cluster(example):
    treams = _treams()
    ex = example("cluster")
    k0, lmax, lg, npts = 2 * np.pi / 1000, 2, 4, 9
    ours = ex.compute(k0, lmax, lg, npts)
    mats = [treams.Material(16 + 0.5j), treams.Material()]
    spheres = [treams.TMatrix.sphere(lmax, k0, r, mats) for r in ex.RADII]
    tm = treams.TMatrix.cluster(spheres, ex.POSITIONS).interaction.solve()
    inc = treams.plane_wave([k0, 0, 0], 0, k0=tm.k0, material=tm.material)
    grid = ex.grid_plane(300, 300, npts, npts)
    np.testing.assert_allclose(ours["xs"], tm.xs(inc), rtol=1e-10)
    ref = _intensity(treams, inc, tm @ inc.expand(tm.basis), grid,
                     tm.valid_points(grid, ex.RADII))  # fmt: skip
    np.testing.assert_allclose(ours["intensity"], ref, rtol=1e-10)
    tmg = tm.expand(treams.SphericalWaveBasis.default(lg))
    valid = tmg.valid_points(grid, [260])
    np.testing.assert_allclose(ours["xs_global"], tmg.xs(inc), rtol=1e-10)
    ref = _intensity(treams, inc, tmg @ inc.expand(tmg.basis), grid, valid)
    np.testing.assert_allclose(ours["intensity_global"], ref, rtol=1e-10)
    inc = treams.plane_wave([0, 0, -k0], 0, k0=tm.k0, material=tm.material)
    tmr = tmg.rotate(0, np.pi / 2)
    np.testing.assert_allclose(ours["xs_rotate"], tmr.xs(inc), rtol=1e-10)
    ref = _intensity(treams, inc, tmr @ inc.expand(tmr.basis), grid, valid)
    np.testing.assert_allclose(ours["intensity_rotate"], ref, rtol=1e-10)


def test_chain(example):
    treams = _treams()
    ex = example("chain")
    k0, lmax, npts = 2 * np.pi / 700, 2, 5
    ours = ex.compute(k0, lmax, npts=npts)
    mats = [treams.Material(-16.5 + 1j), treams.Material()]
    spheres = [treams.TMatrix.sphere(lmax, k0, r, mats) for r in ex.RADII]
    chain = treams.TMatrix.cluster(spheres, ex.POSITIONS).latticeinteraction.solve(
        300, 0
    )
    inc = treams.plane_wave([k0, 0, 0], [0, 0, 1], k0=k0, material=chain.material)
    grid = ex.grid_plane(150, 150, npts, npts)
    ref = _lattice_ez(treams, inc, chain @ inc.expand(chain.basis), grid,
                      chain.valid_points(grid, ex.RADII))  # fmt: skip
    np.testing.assert_allclose(ours["ez"], ref, rtol=1e-6, atol=1e-8)


def test_grid(example):
    treams = _treams()
    ex = example("grid")
    k0, lmax, npts = 2 * np.pi / 700, 2, 5
    ours = ex.compute(k0, lmax, npts=npts)
    mats = [treams.Material(-16.5 + 1j), treams.Material()]
    spheres = [treams.TMatrix.sphere(lmax, k0, r, mats) for r in ex.RADII]
    array = treams.TMatrix.cluster(spheres, ex.POSITIONS).latticeinteraction.solve(
        treams.Lattice.square(300), [0, 0]
    )
    inc = treams.plane_wave([0, 0, k0], [-1, 0, 0], k0=k0, material=array.material)
    grid = ex.grid_plane(150, 150, npts, npts)
    ref = _lattice_ez(treams, inc, array @ inc.expand(array.basis), grid,
                      array.valid_points(grid, ex.RADII))  # fmt: skip
    np.testing.assert_allclose(ours["ez"], ref, rtol=1e-6, atol=1e-8)


def test_crystal(example):
    treams = _treams()
    ex = example("crystal")
    k0s = 2 * np.pi * np.linspace(0.2, 1, 3)
    ours = ex.compute(k0s, lmax=2)
    mats = [treams.Material(12.4), treams.Material()]
    ref = []
    for k0 in k0s:
        sphere = treams.TMatrix.sphere(2, k0, 0.2, mats)
        m = sphere.latticeinteraction(treams.Lattice.cubic(0.5), [0, 0, 0])
        ref.append(np.linalg.svd(np.asarray(m), compute_uv=False)[-1])
    np.testing.assert_allclose(ours["svd_min"], ref, rtol=1e-6, atol=1e-10)
    batched = ex.compute_batched(k0s, lmax=2)
    np.testing.assert_allclose(batched["svd_min"], ours["svd_min"], rtol=1e-10)
