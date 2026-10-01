"""Sphere array above a thin slab: transmission and reflection.

treax version of treams' ``docs/examples/array_spheres.py``. The tangential wave
vector scales with k0 here, so the lattice sums are evaluated per wave number (the
lattice expansions need a concrete kpar, #131).
"""

import numpy as np

import treax

MATERIAL_SPHERE = treax.Material(4, 1, 0.05)


def compute(k0s, lmax=3, radius=100, pitch=500, thickness=10, material_slab=3):
    """``tr[k, (T, R)]``."""
    lattice = treax.Lattice.square(pitch)
    tr = np.zeros((len(k0s), 2))
    for i, k0 in enumerate(k0s):
        kpar = [0, 0.3 * k0]
        spheres = treax.TMatrix.sphere(lmax, k0, radius, [MATERIAL_SPHERE, 1])
        spheres = spheres.latticeinteraction.solve(lattice, kpar)
        pwb = treax.PlaneWaveBasisByComp.diffr_orders(kpar, lattice, 0.02)
        plw = treax.plane_wave(kpar, [1, 0, 0], k0=k0, basis=pwb, material=1)
        slab = treax.SMatrices.slab(thickness, pwb, k0, [1, material_slab, 1])
        dist = treax.SMatrices.propagation([0, 0, radius], pwb, k0, 1)
        array = treax.SMatrices.from_array(spheres, pwb)
        total = treax.SMatrices.stack([slab, dist, array])
        tr[i, :] = np.ravel(total.tr(plw))
    return dict(tr=tr)


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    k0s = 2 * np.pi * np.linspace(1 / 600, 1 / 350, 100)
    tr = compute(k0s)["tr"]
    f = 299792.458 * k0s / (2 * np.pi)
    fig, ax = plt.subplots()
    ax.plot(f, tr[:, 0], label="T")
    ax.plot(f, tr[:, 1], label="R")
    ax.set_xlabel("Frequency (THz)")
    ax.legend()
    plt.show()
