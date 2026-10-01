"""Square array of sphere pairs (2d lattice): E_z near field.

treax version of treams' ``docs/examples/grid.py``.
"""

import numpy as np
from _common import grid_plane, lattice_field, sw_local

import treax

MATERIALS = [treax.Material(-16.5 + 1j), treax.Material()]
RADII = [75, 75]
POSITIONS = [[-75, 0, 30], [75, 0, -30]]


def compute(k0=2 * np.pi / 700, lmax=3, pitch=300, npts=31):
    """Real part of ``E_z`` on the x-z plane."""
    lattice = treax.Lattice.square(pitch)
    spheres = [treax.TMatrix.sphere(lmax, k0, r, MATERIALS) for r in RADII]
    array = treax.TMatrix.cluster(spheres, POSITIONS).latticeinteraction.solve(
        lattice, [0, 0]
    )
    inc = treax.plane_wave([0, 0, k0], [-1, 0, 0], k0=k0, material=array.material)
    sca = array @ inc.expand(array.basis)
    grid = grid_plane(150, 150, npts, npts)
    valid = np.asarray(array.valid_points(grid, RADII))
    ez = np.full(grid.shape[:-1], np.nan)
    ez[valid] = np.real(lattice_field(inc, sca, grid[valid], sw_local, 2))
    return dict(ez=ez)


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    grid = grid_plane(150, 150, 31, 31)
    fig, ax = plt.subplots()
    pcm = ax.pcolormesh(grid[..., 0], grid[..., 2], compute()["ez"], shading="nearest",
                        vmin=-1, vmax=1)  # fmt: skip
    plt.colorbar(pcm).set_label("$E_z$")
    plt.show()
