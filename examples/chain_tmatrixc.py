"""Chain of sphere pairs described by a cylindrical T-matrix: E_z near field.

treax version of treams' ``docs/examples/chain_tmatrixc.py``: outside the
circumscribing cylinders the field comes from the cylindrical T-matrix, between them
from the lattice expansion of the spherical one.
"""

import numpy as np
from _common import grid_plane, lattice_field, sw_at

import treax

MATERIALS = [treax.Material(-16.5 + 1j), treax.Material()]
RADII = [75, 65]
POSITIONS = [[-30, 0, -75], [30, 0, 75]]


def compute(k0=2 * np.pi / 700, lmax=3, pitch=300, kz=0.005, npts=(61, 31)):
    """Complex ``E_z`` on the x-z plane (one unit cell)."""
    lattice = treax.Lattice(pitch)
    spheres = [treax.TMatrix.sphere(lmax, k0, r, MATERIALS) for r in RADII]
    chain = treax.TMatrix.cluster(spheres, POSITIONS).latticeinteraction.solve(
        lattice, kz
    )
    bmax = 3.1 * float(lattice.reciprocal)
    cwb = treax.CylindricalWaveBasis.diffr_orders(kz, lmax, lattice, bmax, 2, POSITIONS)
    chain_tmc = treax.TMatrixC.from_array(chain, cwb)
    kvec = [np.sqrt(k0**2 - kz**2), 0, kz]
    pol = [np.sqrt(0.5), np.sqrt(0.5)]
    inc = treax.plane_wave(kvec, pol, k0=k0, material=chain.material)
    sca = chain_tmc @ inc.expand(chain_tmc.basis)
    grid = grid_plane(300, 150, *npts)
    outside = np.asarray(chain_tmc.valid_points(grid, RADII))
    ez = np.full(grid.shape[:-1], np.nan, complex)
    e = inc.efield(grid[outside]).data[0] + sca.efield(grid[outside]).data[0]
    ez[outside] = e[..., 2]
    between = ~outside & np.asarray(chain.valid_points(grid, RADII))
    sca = chain @ inc.expand(chain.basis)
    inner = lattice_field(inc, sca, grid, between, 2, sw_at)
    ez[between] = inner[between]
    return dict(ez=ez)


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    grid = grid_plane(300, 150, 61, 31)
    fig, ax = plt.subplots()
    pcm = ax.pcolormesh(grid[..., 0], grid[..., 2], compute()["ez"].real,
                        shading="nearest", vmin=-0.5, vmax=0.5)  # fmt: skip
    plt.colorbar(pcm).set_label("$E_z$")
    plt.show()
