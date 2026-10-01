"""Grating of sphere chains and cylinders (2d lattice of cylindrical T-matrices): E_x.

treax version of treams' ``docs/examples/grating_tmatrixc.py``.
"""

import numpy as np
from _common import grid_plane, lattice_field

import treax

MATERIALS = [treax.Material(-16.5 + 1j), treax.Material()]
RADII = [65, 55]
POSITIONS = [[-40, -50, 0], [40, 50, 0]]


def compute(k0=2 * np.pi / 700, lmax=3, pitch=300, kz=0.005, npts=16):
    """Real part of ``E_x`` on the y-z plane."""
    lattice_z = treax.Lattice(pitch)
    lattice_x = treax.Lattice(pitch, "x")
    sphere = treax.TMatrix.sphere(lmax, k0, RADII[0], MATERIALS)
    chain = sphere.latticeinteraction.solve(lattice_z, kz)
    bmax = 1.1 * float(lattice_z.reciprocal)
    cwb = treax.CylindricalWaveBasis.diffr_orders(kz, lmax, lattice_z, bmax)
    kzs = np.unique(np.asarray(cwb.kz))
    chain_tmc = treax.TMatrixC.from_array(chain, cwb)
    cylinder = treax.TMatrixC.cylinder(kzs, lmax, k0, RADII[1], MATERIALS)
    cluster = treax.TMatrixC.cluster([chain_tmc, cylinder], POSITIONS)
    cluster = cluster.latticeinteraction.solve(lattice_x, 0)
    kvec = [0, np.sqrt(k0**2 - kz**2), kz]
    pol = [np.sqrt(0.5), -np.sqrt(0.5)]
    inc = treax.plane_wave(kvec, pol, k0=k0, material=chain.material)
    sca = cluster @ inc.expand(cluster.basis)
    grid = grid_plane(150, 150, npts, npts, "yz")
    valid = np.asarray(cluster.valid_points(grid, RADII))

    def basis_at(r):
        return treax.CylindricalWaveBasis.default(kzs, 1, positions=[r])

    return dict(ex=np.real(lattice_field(inc, sca, grid, valid, 0, basis_at)))


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    grid = grid_plane(150, 150, 16, 16, "yz")
    fig, ax = plt.subplots()
    pcm = ax.pcolormesh(grid[..., 1], grid[..., 2], compute()["ex"], shading="nearest",
                        vmin=-1, vmax=1)  # fmt: skip
    plt.colorbar(pcm).set_label("$E_x$")
    plt.show()
