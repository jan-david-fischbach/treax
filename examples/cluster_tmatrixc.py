"""Sphere chain next to a cylinder (cylindrical T-matrices): E_z near field.

treax version of treams' ``docs/examples/cluster_tmatrixc.py``.
"""

import numpy as np
from _common import grid_plane

import treax

MATERIALS = [treax.Material(-16.5 + 1j), treax.Material()]
RADII = [65, 55]
POSITIONS = [[-40, -50, 0], [40, 50, 0]]


def compute(k0=2 * np.pi / 700, lmax=3, pitch=300, kz=0.005, npts=(61, 31)):
    """Complex ``E_z`` on the x-z plane (one unit cell)."""
    lattice = treax.Lattice(pitch)
    sphere = treax.TMatrix.sphere(lmax, k0, RADII[0], MATERIALS)
    chain = sphere.latticeinteraction.solve(lattice, kz)
    bmax = 3.1 * float(lattice.reciprocal)
    cwb = treax.CylindricalWaveBasis.diffr_orders(kz, lmax, lattice, bmax)
    chain_tmc = treax.TMatrixC.from_array(chain, cwb)
    kzs = np.unique(np.asarray(cwb.kz))
    cylinder = treax.TMatrixC.cylinder(kzs, lmax, k0, RADII[1], MATERIALS)
    cluster = treax.TMatrixC.cluster(
        [chain_tmc, cylinder], POSITIONS
    ).interaction.solve()
    kvec = [np.sqrt(k0**2 - kz**2), 0, kz]
    pol = [np.sqrt(0.5), np.sqrt(0.5)]
    inc = treax.plane_wave(kvec, pol, k0=k0, material=chain.material)
    sca = cluster @ inc.expand(cluster.basis)
    grid = grid_plane(300, 150, *npts)
    valid = np.asarray(cluster.valid_points(grid, RADII))
    ez = np.full(grid.shape[:-1], np.nan, complex)
    e = inc.efield(grid[valid]).data[0] + sca.efield(grid[valid]).data[0]
    ez[valid] = e[..., 2]
    return dict(ez=ez)


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    grid = grid_plane(300, 150, 61, 31)
    fig, ax = plt.subplots()
    pcm = ax.pcolormesh(grid[..., 0], grid[..., 2], compute()["ez"].real,
                        shading="nearest", vmin=-0.5, vmax=0.5)  # fmt: skip
    plt.colorbar(pcm).set_label("$E_z$")
    plt.show()
