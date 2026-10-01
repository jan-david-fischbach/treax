"""Sphere chain next to a cylinder (cylindrical T-matrices): E_z near field.

treax version of treams' ``docs/examples/cluster_tmatrixc.py``. The lattice sums of
the chain need a concrete kpar and run first; the cylinder, the cluster solve and the
field map then form one compiled program.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
from _common import grid_plane, masked

import treax

MATERIALS = [treax.Material(-16.5 + 1j), treax.Material()]
RADII = [65, 55]
POSITIONS = [[-40, -50, 0], [40, 50, 0]]


@functools.partial(jax.jit, static_argnums=(2,))
def _field(chain_tmc, k0, lmax, kz, grid):
    kzs = jnp.unique(
        chain_tmc.basis.kz, size=len(chain_tmc.basis) // (2 * (2 * lmax + 1))
    )
    cylinder = treax.TMatrixC.cylinder(kzs, lmax, k0, RADII[1], MATERIALS)
    cluster = treax.TMatrixC.cluster(
        [chain_tmc, cylinder], POSITIONS
    ).interaction.solve()
    kvec = jnp.stack([jnp.sqrt(k0**2 - kz**2), 0.0, kz])
    inc = treax.plane_wave(kvec, jnp.array([np.sqrt(0.5), np.sqrt(0.5)]), k0=k0,
                           material=cluster.material)  # fmt: skip
    sca = cluster @ inc.expand(cluster.basis)
    return (inc.efield(grid).data[0] + sca.efield(grid).data[0])[..., 2]


def compute(k0=2 * np.pi / 700, lmax=3, pitch=300, kz=0.005, npts=(61, 31)):
    """Complex ``E_z`` on the x-z plane (one unit cell)."""
    lattice = treax.Lattice(pitch)
    sphere = treax.TMatrix.sphere(lmax, k0, RADII[0], MATERIALS)
    chain = sphere.latticeinteraction.solve(lattice, kz)
    bmax = 3.1 * float(lattice.reciprocal)
    cwb = treax.CylindricalWaveBasis.diffr_orders(kz, lmax, lattice, bmax)
    chain_tmc = treax.TMatrixC.from_array(chain, cwb)
    grid = grid_plane(300, 150, *npts)
    valid = np.ones(grid.shape[:-1], bool)
    for r, p in zip(RADII, POSITIONS, strict=True):
        valid &= np.sum((grid[..., :2] - np.asarray(p[:2])) ** 2, -1) > r * r
    ez = _field(chain_tmc, k0, lmax, kz, jnp.asarray(grid))
    return dict(ez=masked(np.asarray(ez), valid))


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    grid = grid_plane(300, 150, 61, 31)
    fig, ax = plt.subplots()
    pcm = ax.pcolormesh(grid[..., 0], grid[..., 2], compute()["ez"].real,
                        shading="nearest", vmin=-0.5, vmax=0.5)  # fmt: skip
    plt.colorbar(pcm).set_label("$E_z$")
    plt.show()
