"""Sphere array via chains (TMatrixC) above a thin slab: transmission and reflection.

treax version of treams' ``docs/examples/array_spheres_tmatrixc.py``: K-batched, with
the tangential wave vector passed per wave number.
"""

import _common  # noqa: F401 (persistent compilation cache)
import jax.numpy as jnp
import numpy as np

import treax

MATERIAL_SPHERE = treax.Material(4, 1, 0.05)
K0S = 2 * np.pi * np.linspace(1 / 600, 1 / 350, 100)


def compute(k0s=K0S, lmax=3, radius=100, pitch=500, thickness=10, material_slab=3):
    """``tr[k, (T, R)]``."""
    k0s = jnp.asarray(k0s)
    lattice = treax.Lattice.square(pitch)
    kx = np.zeros(len(k0s))
    ky = 0.3 * np.asarray(k0s)
    spheres = treax.TMatrix.sphere(lmax, k0s, radius, [MATERIAL_SPHERE, 1])
    spheres = spheres.latticeinteraction.solve(pitch, 0.0)  # kpar[0] = 0 for all k0
    cwb = treax.CylindricalWaveBasis.diffr_orders(0.0, lmax, pitch, 0.02)
    spheres_cw = treax.TMatrixC.from_array(spheres, cwb)
    chain_cw = spheres_cw.latticeinteraction.solve(pitch, [ky])  # one kpar per k0
    kpar = np.stack([kx, ky], -1)
    pwb = treax.PlaneWaveBasisByComp.diffr_orders(kpar, lattice, 0.02)
    plw = treax.plane_wave(kpar, [1, 0, 0], k0=k0s, basis=pwb, material=1)
    slab = treax.SMatrices.slab(thickness, pwb, k0s, [1, material_slab, 1])
    dist = treax.SMatrices.propagation([0, 0, radius], pwb, k0s, 1)
    array = treax.SMatrices.from_array(chain_cw, pwb)
    total = treax.SMatrices.stack([slab, dist, array])
    return dict(tr=np.stack([np.asarray(x) for x in total.tr(plw)], -1))


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    tr = compute()["tr"]
    f = 299792.458 * K0S / (2 * np.pi)
    fig, ax = plt.subplots()
    ax.plot(f, tr[:, 0], label="T")
    ax.plot(f, tr[:, 1], label="R")
    ax.legend()
    plt.show()
