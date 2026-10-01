"""Mie scattering by a sphere: cross sections and near field (treams docs/examples).

treax version of treams' ``docs/examples/sphere.py``. The spectrum is one K-batched
T-matrix and the near field one evaluation on the whole grid, each in a single
compiled program (``jax.jit``).
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
from _common import grid_plane, masked

import treax

MATERIALS = [treax.Material(16 + 0.5j), treax.Material()]
K0S = 2 * np.pi * np.linspace(1 / 700, 1 / 300, 200)


@functools.partial(jax.jit, static_argnums=(1,))
def _run(k0s, lmax, radius, grid):
    tm = treax.TMatrix.sphere(lmax, k0s, radius, MATERIALS)
    tm1 = tm[treax.SphericalWaveBasis.default(1)]
    area = jnp.pi * radius**2
    xs = [x / area for x in (tm.xs_sca_avg, tm.xs_ext_avg, tm1.xs_sca_avg,
                             tm1.xs_ext_avg)]  # fmt: skip
    k0 = k0s[-1]
    last = treax.TMatrix(tm.data[-1:], k0, tm.basis, material=tm.material)
    inc = treax.plane_wave(jnp.stack([0.0, 0.0, k0]), 1, k0=k0, material=tm.material)
    sca = last @ inc.expand(last.basis)
    e = inc.efield(grid).data[0] + sca.efield(grid).data[0]
    return xs, 0.5 * jnp.sum(jnp.abs(e) ** 2, -1)


def compute(k0s=K0S, lmax=4, radius=75, npts=101):
    """Efficiencies for all ``k0s`` and the intensity map at the last ``k0``."""
    grid = grid_plane(100, 100, npts, npts)
    valid = np.sum(grid**2, -1) > radius**2
    xs, intensity = _run(jnp.asarray(k0s), lmax, float(radius), jnp.asarray(grid))
    xs = [np.asarray(x) for x in xs]
    return dict(xs_sca=xs[0], xs_ext=xs[1], xs_sca1=xs[2], xs_ext1=xs[3],
                intensity=masked(intensity, valid))  # fmt: skip


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    res = compute()
    f = K0S * 299792.458 / (2 * np.pi)
    fig, ax = plt.subplots()
    ax.plot(f, res["xs_ext"])
    ax.plot(f, res["xs_sca"])
    ax.plot(f, res["xs_ext1"], color="C0", linestyle=":")
    ax.plot(f, res["xs_sca1"], color="C1", linestyle=":")
    ax.set_xlabel("Frequency (THz)")
    ax.set_ylabel("Efficiency")
    ax.legend(["Extinction", "Scattering", "Extinction $l=1$", "Scattering $l=1$"])
    fig, ax = plt.subplots()
    grid = grid_plane(100, 100, 101, 101)
    pcm = ax.pcolormesh(grid[..., 0], grid[..., 2], res["intensity"],
                        shading="nearest", vmin=0, vmax=1)  # fmt: skip
    plt.colorbar(pcm).set_label("Intensity")
    plt.show()
