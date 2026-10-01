"""Cluster of four spheres: cross sections, global T-matrix and rotation.

treax version of treams' ``docs/examples/cluster.py``. All T-matrix algebra and the
three field maps run in one compiled program.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
from _common import grid_plane, masked

import treax

MATERIALS = [treax.Material(16 + 0.5j), treax.Material()]
RADII = [110, 90, 80, 75]
POSITIONS = (220 / np.sqrt(24)) * np.array(
    [[np.sqrt(8), 0, -1], [-np.sqrt(2), np.sqrt(6), -1], [-np.sqrt(2), -np.sqrt(6), -1],
     [0, 0, 3]]
)  # fmt: skip


def _as_tmatrix(pa):
    """T-matrix from an operator result with T-matrix layout."""
    return treax.TMatrix(pa.data, pa.k0, pa.bases[0], material=pa.materials[0],
                         poltype=pa.poltypes[0])  # fmt: skip


def _intensity(inc, sca, grid):
    e = inc.efield(grid).data[0] + sca.efield(grid).data[0]
    return 0.5 * jnp.sum(jnp.abs(e) ** 2, -1)


@functools.partial(jax.jit, static_argnums=(1, 2))
def _run(k0, lmax, lmax_global, grid):
    spheres = [treax.TMatrix.sphere(lmax, k0, r, MATERIALS) for r in RADII]
    tm = treax.TMatrix.cluster(spheres, POSITIONS).interaction.solve()
    inc = treax.plane_wave(jnp.stack([k0, 0.0, 0.0]), 0, k0=k0, material=tm.material)
    out = dict(xs=jnp.stack(tm.xs(inc))[:, 0])
    out["intensity"] = _intensity(inc, tm @ inc.expand(tm.basis), grid)
    tmg = _as_tmatrix(tm.expand(treax.SphericalWaveBasis.default(lmax_global)))
    out["xs_global"] = jnp.stack(tmg.xs(inc))[:, 0]
    out["intensity_global"] = _intensity(inc, tmg @ inc.expand(tmg.basis), grid)
    inc = treax.plane_wave(jnp.stack([0.0, 0.0, -k0]), 0, k0=k0, material=tm.material)
    tmr = _as_tmatrix(tmg.rotate(0, np.pi / 2))
    out["xs_rotate"] = jnp.stack(tmr.xs(inc))[:, 0]
    out["intensity_rotate"] = _intensity(inc, tmr @ inc.expand(tmr.basis), grid)
    return out


def compute(k0=2 * np.pi / 1000, lmax=3, lmax_global=6, npts=101):
    """Cross sections and intensity maps of the local, global and rotated T-matrix."""
    grid = grid_plane(300, 300, npts, npts)
    out = {
        k: np.asarray(v)
        for k, v in _run(k0, lmax, lmax_global, jnp.asarray(grid)).items()
    }
    local = np.ones(grid.shape[:-1], bool)
    for r, p in zip(RADII, POSITIONS, strict=True):
        local &= np.sum((grid - p) ** 2, -1) > r**2
    outside = np.sum(grid**2, -1) > 260**2
    out["intensity"] = masked(out["intensity"], local)
    for key in ("intensity_global", "intensity_rotate"):
        out[key] = masked(out[key], outside)
    return out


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
