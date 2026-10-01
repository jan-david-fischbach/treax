"""Sphere array above a thin slab: transmission and reflection.

treax version of treams' ``docs/examples/array_spheres.py``. The tangential wave
vector scales with k0; it is passed per wave number, so the whole spectrum is one
K-batched computation (one lattice sum call for all wave numbers).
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
    kpar = np.stack([np.zeros(len(k0s)), 0.3 * np.asarray(k0s)], -1)  # (K, 2)
    spheres = treax.TMatrix.sphere(lmax, k0s, radius, [MATERIAL_SPHERE, 1])
    spheres = spheres.latticeinteraction.solve(lattice, kpar)
    pwb = treax.PlaneWaveBasisByComp.diffr_orders(kpar, lattice, 0.02)
    plw = _plw(kpar, pwb, k0s)
    slab = treax.SMatrices.slab(thickness, pwb, k0s, [1, material_slab, 1])
    dist = treax.SMatrices.propagation([0, 0, radius], pwb, k0s, 1)
    array = treax.SMatrices.from_array(spheres, pwb)
    total = treax.SMatrices.stack([slab, dist, array])
    return dict(tr=np.stack([np.asarray(x) for x in total.tr(plw)], -1))


def _plw(kpar, pwb, k0s):
    """Plane wave with E along x per wave number (``treax.plane_wave`` with K kpar)."""
    return treax.plane_wave(kpar, [1, 0, 0], k0=k0s, basis=pwb, material=1)


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    tr = compute()["tr"]
    f = 299792.458 * K0S / (2 * np.pi)
    fig, ax = plt.subplots()
    ax.plot(f, tr[:, 0], label="T")
    ax.plot(f, tr[:, 1], label="R")
    ax.set_xlabel("Frequency (THz)")
    ax.legend()
    plt.show()
