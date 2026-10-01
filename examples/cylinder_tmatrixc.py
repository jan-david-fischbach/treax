"""Scattering by an infinite cylinder: cross widths and near field.

treax version of treams' ``docs/examples/cylinder_tmatrixc.py``; ``compute_batched``
uses one K-batched cylindrical T-matrix.
"""

import jax.numpy as jnp
import numpy as np
from _common import grid_plane, intensity_map

import treax

MATERIALS = [treax.Material(16 + 0.5j), treax.Material()]


def compute(k0s, mmax=4, radius=75, npts=101):
    """Cross-width efficiencies for all ``k0s`` and the intensity at the last one."""
    kzs = [0]
    cyls = [treax.TMatrixC.cylinder(kzs, mmax, k0, radius, MATERIALS) for k0 in k0s]
    cwb0 = treax.CylindricalWaveBasis.default(kzs, 0)
    w = 2 * radius
    out = dict(
        xw_sca=np.array([float(t.xw_sca_avg[0]) for t in cyls]) / w,
        xw_ext=np.array([float(t.xw_ext_avg[0]) for t in cyls]) / w,
        xw_sca0=np.array([float(t[cwb0].xw_sca_avg[0]) for t in cyls]) / w,
        xw_ext0=np.array([float(t[cwb0].xw_ext_avg[0]) for t in cyls]) / w,
    )
    tm = cyls[-1]
    k0 = float(tm.k0[0])
    inc = treax.plane_wave([k0, 0, 0], 1, k0=k0, material=tm.material)
    sca = tm @ inc.expand(tm.basis)
    grid = grid_plane(100, 100, npts, npts, "xy")
    out["intensity"] = intensity_map(
        inc, sca, grid, np.asarray(tm.valid_points(grid, [radius]))
    )
    return out


def compute_batched(k0s, mmax=4, radius=75):
    """The cross-width spectrum from one K-batched T-matrix."""
    tm = treax.TMatrixC.cylinder([0], mmax, jnp.asarray(k0s), radius, MATERIALS)
    cwb0 = treax.CylindricalWaveBasis.default([0], 0)
    w = 2 * radius
    return dict(
        xw_sca=np.asarray(tm.xw_sca_avg) / w, xw_ext=np.asarray(tm.xw_ext_avg) / w,
        xw_sca0=np.asarray(tm[cwb0].xw_sca_avg) / w,
        xw_ext0=np.asarray(tm[cwb0].xw_ext_avg) / w,
    )  # fmt: skip


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    k0s = 2 * np.pi * np.linspace(1 / 6000, 1 / 300, 200)
    res = compute_batched(k0s)
    f = k0s * 299792.458 / (2 * np.pi)
    fig, ax = plt.subplots()
    for key in res:
        ax.plot(f, res[key], label=key)
    ax.set_xlabel("Frequency (THz)")
    ax.legend()
    plt.show()
