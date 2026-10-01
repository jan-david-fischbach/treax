"""Cluster of four spheres: cross sections, global T-matrix and rotation.

treax version of treams' ``docs/examples/cluster.py``.
"""

import numpy as np
from _common import grid_plane, intensity_map

import treax

MATERIALS = [treax.Material(16 + 0.5j), treax.Material()]
RADII = [110, 90, 80, 75]
POSITIONS = (220 / np.sqrt(24)) * np.array(
    [[np.sqrt(8), 0, -1], [-np.sqrt(2), np.sqrt(6), -1], [-np.sqrt(2), -np.sqrt(6), -1],
     [0, 0, 3]]
)  # fmt: skip


def compute(k0=2 * np.pi / 1000, lmax=3, lmax_global=6, npts=101):
    """Cross sections and intensity maps of the local, global and rotated T-matrix."""
    spheres = [treax.TMatrix.sphere(lmax, k0, r, MATERIALS) for r in RADII]
    tm = treax.TMatrix.cluster(spheres, POSITIONS).interaction.solve()
    inc = treax.plane_wave([k0, 0, 0], 0, k0=k0, material=tm.material)
    sca = tm @ inc.expand(tm.basis)
    grid = grid_plane(300, 300, npts, npts)
    out = dict(xs=np.ravel(tm.xs(inc)))
    out["intensity"] = intensity_map(
        inc, sca, grid, np.asarray(tm.valid_points(grid, RADII))
    )

    tm_global = tm.expand(treax.SphericalWaveBasis.default(lmax_global))
    sca = tm_global @ inc.expand(tm_global.basis)
    valid = np.sum(grid**2, -1) > 260**2
    out["xs_global"] = np.ravel(_xs(tm_global, inc))
    out["intensity_global"] = intensity_map(inc, sca, grid, valid)

    inc = treax.plane_wave([0, 0, -k0], 0, k0=k0, material=tm.material)
    tm_rotate = tm_global.rotate(0, np.pi / 2)
    sca = tm_rotate @ inc.expand(tm_rotate.basis)
    out["xs_rotate"] = np.ravel(_xs(tm_rotate, inc))
    out["intensity_rotate"] = intensity_map(inc, sca, grid, valid)
    return out


def _xs(pa, inc):
    """Cross sections of an operator result (a PhysicsArray with T-matrix layout)."""
    tm = treax.TMatrix(pa.data, pa.k0, pa.bases[0], material=pa.materials[0],
                       poltype=pa.poltypes[0])  # fmt: skip
    return tm.xs(inc)


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    res = compute()
    grid = grid_plane(300, 300, 101, 101)
    for key in ("intensity", "intensity_global", "intensity_rotate"):
        fig, ax = plt.subplots()
        pcm = ax.pcolormesh(grid[..., 0], grid[..., 2], res[key], shading="nearest",
                            vmin=0, vmax=2)  # fmt: skip
        plt.colorbar(pcm).set_label("Intensity")
        ax.set_title(key)
    plt.show()
