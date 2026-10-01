"""Mie scattering by a sphere: cross sections and near field (treams docs/examples).

treax version of treams' ``docs/examples/sphere.py``. ``compute`` loops over the wave
numbers like treams; ``compute_batched`` evaluates the whole spectrum as one K-batched
T-matrix.
"""

import jax.numpy as jnp
import numpy as np

import treax

MATERIALS = [treax.Material(16 + 0.5j), treax.Material()]


def compute(k0s, lmax=4, radius=75, npts=101):
    """Efficiencies for all ``k0s`` and the intensity map at the last ``k0``."""
    spheres = [treax.TMatrix.sphere(lmax, k0, radius, MATERIALS) for k0 in k0s]
    area = np.pi * radius**2
    xs_sca = np.array([float(tm.xs_sca_avg[0]) for tm in spheres]) / area
    xs_ext = np.array([float(tm.xs_ext_avg[0]) for tm in spheres]) / area
    swb1 = treax.SphericalWaveBasis.default(1)
    xs_sca1 = np.array([float(tm[swb1].xs_sca_avg[0]) for tm in spheres]) / area
    xs_ext1 = np.array([float(tm[swb1].xs_ext_avg[0]) for tm in spheres]) / area
    intensity = _near_field(spheres[-1], radius, npts)
    return dict(xs_sca=xs_sca, xs_ext=xs_ext, xs_sca1=xs_sca1, xs_ext1=xs_ext1,
                intensity=intensity)  # fmt: skip


def compute_batched(k0s, lmax=4, radius=75):
    """The efficiency spectrum from one K-batched T-matrix."""
    tm = treax.TMatrix.sphere(lmax, jnp.asarray(k0s), radius, MATERIALS)
    area = np.pi * radius**2
    swb1 = treax.SphericalWaveBasis.default(1)
    return dict(
        xs_sca=np.asarray(tm.xs_sca_avg) / area,
        xs_ext=np.asarray(tm.xs_ext_avg) / area,
        xs_sca1=np.asarray(tm[swb1].xs_sca_avg) / area,
        xs_ext1=np.asarray(tm[swb1].xs_ext_avg) / area,
    )


def grid_xz(extent, npts, y=0.0):
    """Points ``(npts, npts, 3)`` on the x-z plane at ``y``."""
    x = np.linspace(-extent, extent, npts)
    xx, zz = np.meshgrid(x, x, indexing="ij")
    return np.stack((xx, np.full_like(xx, y), zz), axis=-1)


def _near_field(tm, radius, npts):
    k0 = float(tm.k0[0])
    inc = treax.plane_wave([0, 0, k0], 1, k0=k0, material=tm.material)
    sca = tm @ inc.expand(tm.basis)
    grid = grid_xz(100, npts)
    valid = np.asarray(tm.valid_points(grid, [radius]))
    intensity = np.full(grid.shape[:-1], np.nan)
    e = inc.efield(grid[valid]).data[0] + sca.efield(grid[valid]).data[0]
    intensity[valid] = 0.5 * np.sum(np.abs(e) ** 2, -1)
    return intensity


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    k0s = 2 * np.pi * np.linspace(1 / 700, 1 / 300, 200)
    res = compute(k0s)
    f = k0s * 299792.458 / (2 * np.pi)
    fig, ax = plt.subplots()
    ax.plot(f, res["xs_ext"])
    ax.plot(f, res["xs_sca"])
    ax.plot(f, res["xs_ext1"], color="C0", linestyle=":")
    ax.plot(f, res["xs_sca1"], color="C1", linestyle=":")
    ax.set_xlabel("Frequency (THz)")
    ax.set_ylabel("Efficiency")
    ax.legend(["Extinction", "Scattering", "Extinction $l=1$", "Scattering $l=1$"])
    fig, ax = plt.subplots()
    grid = grid_xz(100, 101)
    pcm = ax.pcolormesh(grid[..., 0], grid[..., 2], res["intensity"],
                        shading="nearest", vmin=0, vmax=1)  # fmt: skip
    plt.colorbar(pcm).set_label("Intensity")
    plt.show()
