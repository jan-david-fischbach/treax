"""Scattering by an infinite cylinder: cross widths and near field.

treax version of treams' ``docs/examples/cylinder_tmatrixc.py``: one K-batched
cylindrical T-matrix for the spectrum and one field evaluation on the whole grid, each
compiled once.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
from _common import grid_plane, masked

import treax

MATERIALS = [treax.Material(16 + 0.5j), treax.Material()]
K0S = 2 * np.pi * np.linspace(1 / 6000, 1 / 300, 200)


@functools.partial(jax.jit, static_argnums=(1,))
def _run(k0s, mmax, radius, grid):
    tm = treax.TMatrixC.cylinder([0], mmax, k0s, radius, MATERIALS)
    tm0 = tm[treax.CylindricalWaveBasis.default([0], 0)]
    w = 2 * radius
    xw = [x / w for x in (tm.xw_sca_avg, tm.xw_ext_avg, tm0.xw_sca_avg,
                          tm0.xw_ext_avg)]  # fmt: skip
    k0 = k0s[-1]
    last = treax.TMatrixC(tm.data[-1:], k0, tm.basis, material=tm.material)
    inc = treax.plane_wave(jnp.stack([k0, 0.0, 0.0]), 1, k0=k0, material=tm.material)
    sca = last @ inc.expand(last.basis)
    e = inc.efield(grid).data[0] + sca.efield(grid).data[0]
    return xw, 0.5 * jnp.sum(jnp.abs(e) ** 2, -1)


def compute(k0s=K0S, mmax=4, radius=75, npts=101):
    """Cross-width efficiencies for all ``k0s`` and the intensity at the last one."""
    grid = grid_plane(100, 100, npts, npts, "xy")
    valid = np.sum(grid[..., :2] ** 2, -1) > radius**2
    xw, intensity = _run(jnp.asarray(k0s), mmax, float(radius), jnp.asarray(grid))
    xw = [np.asarray(x) for x in xw]
    return dict(xw_sca=xw[0], xw_ext=xw[1], xw_sca0=xw[2], xw_ext0=xw[3],
                intensity=masked(intensity, valid))  # fmt: skip


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    res = compute()
    f = K0S * 299792.458 / (2 * np.pi)
    fig, ax = plt.subplots()
    for key in ("xw_ext", "xw_sca", "xw_ext0", "xw_sca0"):
        ax.plot(f, res[key], label=key)
    ax.set_xlabel("Frequency (THz)")
    ax.legend()
    fig, ax = plt.subplots()
    grid = grid_plane(100, 100, 101, 101, "xy")
    pcm = ax.pcolormesh(grid[..., 0], grid[..., 1], res["intensity"],
                        shading="nearest", vmin=0, vmax=1)  # fmt: skip
    plt.colorbar(pcm).set_label("Intensity")
    plt.show()
