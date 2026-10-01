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


def _mats(treams, eps=-16.5 + 1j):
    return [treams.Material(eps), treams.Material()]


def _cyl_inc(treams, k0, kz, chain, pol):
    kvec = [np.sqrt(k0**2 - kz**2), 0, kz]
    return treams.plane_wave(kvec, pol, k0=k0, material=chain.material)


def test_cylinder_tmatrixc(example):
    treams = _treams()
    ex = example("cylinder_tmatrixc")
    k0s = 2 * np.pi * np.linspace(1 / 6000, 1 / 300, 3)
    ours = ex.compute(k0s, npts=11)
    cyls = [treams.TMatrixC.cylinder([0], 4, k0, 75, _mats(treams, 16 + 0.5j))
            for k0 in k0s]  # fmt: skip
    cwb0 = treams.CylindricalWaveBasis.default([0], 0)
    ref = dict(
        xw_sca=[t.xw_sca_avg / 150 for t in cyls],
        xw_ext=[t.xw_ext_avg / 150 for t in cyls],
        xw_sca0=[t[cwb0].xw_sca_avg / 150 for t in cyls],
        xw_ext0=[t[cwb0].xw_ext_avg / 150 for t in cyls],
    )  # fmt: skip
    for key, val in ref.items():
        np.testing.assert_allclose(ours[key], val, rtol=1e-11, err_msg=key)
    tm = cyls[-1]
    inc = treams.plane_wave([tm.k0, 0, 0], 1, k0=tm.k0, material=tm.material)
    grid = ex.grid_plane(100, 100, 11, 11, "xy")
    want = _intensity(treams, inc, tm @ inc.expand(tm.basis), grid,
                      tm.valid_points(grid, [75]))  # fmt: skip
    np.testing.assert_allclose(ours["intensity"], want, rtol=1e-10)
    batched = ex.compute_batched(k0s)
    for key in ref:
        np.testing.assert_allclose(batched[key], ours[key], rtol=1e-12, err_msg=key)


def test_crystal_tmatrixc(example):
    treams = _treams()
    ex = example("crystal_tmatrixc")
    k0s = 2 * np.pi * np.linspace(0.2, 1, 3)
    ours = ex.compute(k0s, mmax=2)
    ref = []
    for k0 in k0s:
        cyl = treams.TMatrixC.cylinder(0, 2, k0, 0.2, _mats(treams, 12.4))
        m = cyl.latticeinteraction(treams.Lattice.square(0.3), [0, 0])
        ref.append(np.linalg.svd(np.asarray(m), compute_uv=False)[-1])
    np.testing.assert_allclose(ours["svd_min"], ref, rtol=1e-6, atol=1e-10)
    np.testing.assert_allclose(
        ex.compute_batched(k0s, mmax=2)["svd_min"], ours["svd_min"], rtol=1e-10
    )


def test_chain_tmatrixc(example):
    treams = _treams()
    ex = example("chain_tmatrixc")
    k0, lmax, kz, npts = 2 * np.pi / 700, 2, 0.005, (7, 5)
    ours = ex.compute(k0, lmax, npts=npts)
    lattice = treams.Lattice(300)
    spheres = [treams.TMatrix.sphere(lmax, k0, r, _mats(treams)) for r in ex.RADII]
    chain = treams.TMatrix.cluster(spheres, ex.POSITIONS).latticeinteraction.solve(
        lattice, kz
    )
    cwb = treams.CylindricalWaveBasis.diffr_orders(
        kz, lmax, lattice, 3.1 * lattice.reciprocal, 2, ex.POSITIONS
    )
    tmc = treams.TMatrixC.from_array(chain, cwb)
    inc = _cyl_inc(treams, k0, kz, chain, [np.sqrt(0.5), np.sqrt(0.5)])
    grid = ex.grid_plane(300, 150, *npts)
    outside = tmc.valid_points(grid, ex.RADII)
    sca = tmc @ inc.expand(tmc.basis)
    ez = np.full(grid.shape[:-1], np.nan, complex)
    ez[outside] = np.asarray(inc.efield(grid[outside]) + sca.efield(grid[outside]))[
        ..., 2
    ]
    between = ~outside & chain.valid_points(grid, ex.RADII)
    sca = chain @ inc.expand(chain.basis)
    vals = []
    for r in grid[between]:
        swb = treams.SphericalWaveBasis.default(1, positions=[r])
        vals.append(inc.efield(r)[2] + sca.expandlattice(basis=swb).efield(r)[2])
    ez[between] = vals
    np.testing.assert_allclose(ours["ez"], ez, rtol=1e-6, atol=1e-8)


@pytest.mark.slow  # lattice sums for several bases; ~10-20 s
def test_cluster_tmatrixc(example):
    treams = _treams()
    ex = example("cluster_tmatrixc")
    k0, lmax, kz, npts = 2 * np.pi / 700, 2, 0.005, (7, 5)
    ours = ex.compute(k0, lmax, npts=npts)
    lattice = treams.Lattice(300)
    chain = treams.TMatrix.sphere(lmax, k0, ex.RADII[0], _mats(treams))
    chain = chain.latticeinteraction.solve(lattice, kz)
    cwb = treams.CylindricalWaveBasis.diffr_orders(
        kz, lmax, lattice, 3.1 * lattice.reciprocal
    )
    tmc = treams.TMatrixC.from_array(chain, cwb)
    cyl = treams.TMatrixC.cylinder(
        np.unique(cwb.kz), lmax, k0, ex.RADII[1], _mats(treams)
    )
    cluster = treams.TMatrixC.cluster([tmc, cyl], ex.POSITIONS).interaction.solve()
    inc = _cyl_inc(treams, k0, kz, chain, [np.sqrt(0.5), np.sqrt(0.5)])
    sca = cluster @ inc.expand(cluster.basis)
    grid = ex.grid_plane(300, 150, *npts)
    valid = cluster.valid_points(grid, ex.RADII)
    ez = np.full(grid.shape[:-1], np.nan, complex)
    ez[valid] = np.asarray(inc.efield(grid[valid]) + sca.efield(grid[valid]))[..., 2]
    np.testing.assert_allclose(ours["ez"], ez, rtol=1e-6, atol=1e-8)


@pytest.mark.slow  # lattice sums for several bases; ~10-20 s
def test_grating_tmatrixc(example):
    treams = _treams()
    ex = example("grating_tmatrixc")
    k0, lmax, kz, npts = 2 * np.pi / 700, 2, 0.005, 4
    ours = ex.compute(k0, lmax, npts=npts)
    lz, lx = treams.Lattice(300), treams.Lattice(300, "x")
    chain = treams.TMatrix.sphere(lmax, k0, ex.RADII[0], _mats(treams))
    chain = chain.latticeinteraction.solve(lz, kz)
    cwb = treams.CylindricalWaveBasis.diffr_orders(kz, lmax, lz, 1.1 * lz.reciprocal)
    kzs = np.unique(cwb.kz)
    tmc = treams.TMatrixC.from_array(chain, cwb)
    cyl = treams.TMatrixC.cylinder(kzs, lmax, k0, ex.RADII[1], _mats(treams))
    cluster = treams.TMatrixC.cluster([tmc, cyl], ex.POSITIONS)
    cluster = cluster.latticeinteraction.solve(lx, 0)
    kvec = [0, np.sqrt(k0**2 - kz**2), kz]
    inc = treams.plane_wave(kvec, [np.sqrt(0.5), -np.sqrt(0.5)], k0=k0,
                            material=chain.material)  # fmt: skip
    sca = cluster @ inc.expand(cluster.basis)
    grid = ex.grid_plane(150, 150, npts, npts, "yz")
    valid = cluster.valid_points(grid, ex.RADII)
    ref = np.full(grid.shape[:-1], np.nan)
    vals = []
    for r in grid[valid]:
        b = treams.CylindricalWaveBasis.default(kzs, 1, positions=[r])
        vals.append(np.real(inc.efield(r)[0] + sca.expandlattice(basis=b).efield(r)[0]))
    ref[valid] = vals
    np.testing.assert_allclose(ours["ex"], ref, rtol=1e-6, atol=1e-8)


@pytest.mark.slow  # lattice sums for several bases; ~10-20 s
def test_array_spheres_tmatrixc(example):
    treams = _treams()
    ex = example("array_spheres_tmatrixc")
    k0s = 2 * np.pi * np.linspace(1 / 600, 1 / 350, 2)
    ours = ex.compute(k0s, lmax=2)
    lattice = treams.Lattice.square(500)
    ref = []
    for k0 in k0s:
        kpar = [0, 0.3 * k0]
        sph = treams.TMatrix.sphere(2, k0, 100, [treams.Material(4, 1, 0.05), 1])
        sph = sph.latticeinteraction.solve(500, kpar[0])
        cwb = treams.CylindricalWaveBasis.diffr_orders(kpar[0], 2, 500, 0.02)
        chain = treams.TMatrixC.from_array(sph, cwb).latticeinteraction.solve(
            500, kpar[1]
        )
        pwb = treams.PlaneWaveBasisByComp.diffr_orders(kpar, lattice, 0.02)
        plw = treams.plane_wave(kpar, [1, 0, 0], k0=k0, basis=pwb, material=1)
        slab = treams.SMatrices.slab(10, pwb, k0, [1, 3, 1])
        dist = treams.SMatrices.propagation([0, 0, 100], pwb, k0, 1)
        arr = treams.SMatrices.from_array(chain, pwb)
        ref.append(treams.SMatrices.stack([slab, dist, arr]).tr(plw))
    np.testing.assert_allclose(ours["tr"], ref, rtol=1e-6)
