"""Chain of sphere pairs (1d lattice along z): E_z near field.

treax version of treams' ``docs/examples/chain.py``.
"""

import numpy as np
from _common import grid_plane, lattice_field, sw_local

import treax

MATERIALS = [treax.Material(-16.5 + 1j), treax.Material()]
RADII = [75, 75]
POSITIONS = [[-30, 0, -75], [30, 0, 75]]


def compute(k0=2 * np.pi / 700, lmax=3, lattice=300, kz=0, npts=31):
    """Real part of ``E_z`` on the x-z plane."""
    spheres = [treax.TMatrix.sphere(lmax, k0, r, MATERIALS) for r in RADII]
    chain = treax.TMatrix.cluster(spheres, POSITIONS).latticeinteraction.solve(
        lattice, kz
    )
    inc = treax.plane_wave([k0, 0, 0], [0, 0, 1], k0=k0, material=chain.material)
    sca = chain @ inc.expand(chain.basis)
    grid = grid_plane(150, 150, npts, npts)
    valid = np.asarray(chain.valid_points(grid, RADII))
    ez = np.full(grid.shape[:-1], np.nan)
    ez[valid] = np.real(lattice_field(inc, sca, grid[valid], sw_local, 2))
    return dict(ez=ez)


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    grid = grid_plane(150, 150, 31, 31)
    fig, ax = plt.subplots()
    pcm = ax.pcolormesh(grid[..., 0], grid[..., 2], compute()["ez"], shading="nearest",
                        vmin=-0.5, vmax=0.5)  # fmt: skip
    plt.colorbar(pcm).set_label("$E_z$")
    plt.show()
