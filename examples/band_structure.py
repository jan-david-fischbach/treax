"""Band structure of a stack of sphere arrays and slabs (Bloch kz from the S-matrix).

treax version of treams' ``docs/examples/band_structure.py``. With ``kpar = 0`` the
basis does not depend on k0, so ``compute_batched`` builds the whole stack K-batched.
"""

import jax.numpy as jnp
import numpy as np

import treax

MATERIAL_SPHERE = treax.Material(4 + 0.1j, 1, 0.05)


def _stack(k0, lmax, radius, pitch, thickness, material_slab):
    lattice = treax.Lattice.square(pitch)
    kpar = [0, 0]
    spheres = treax.TMatrix.sphere(lmax, k0, radius, [MATERIAL_SPHERE, 1])
    spheres = spheres.latticeinteraction.solve(lattice, kpar)
    pwb = treax.PlaneWaveBasisByComp.diffr_orders(kpar, lattice, 0.02)
    slab = treax.SMatrices.slab(thickness, pwb, k0, [1, material_slab, 1])
    dist = treax.SMatrices.propagation([0, 0, radius], pwb, k0, 1)
    array = treax.SMatrices.from_array(spheres, pwb)
    return treax.SMatrices.stack([slab, dist, array, dist])


def compute(k0s, lmax=3, radius=100, pitch=500, thickness=10, material_slab=3, az=210):
    """Bloch wave numbers ``kz az / pi`` per ``k0`` (all, unfiltered) ``(K, 2N)``."""
    res = []
    for k0 in k0s:
        total = _stack(k0, lmax, radius, pitch, thickness, material_slab)
        x, _ = total.bands_kz(az)
        res.append(np.asarray(x[0]) * az / np.pi)
    return dict(kz=np.array(res))


def compute_batched(k0s, lmax=3, radius=100, pitch=500, thickness=10, material_slab=3,
                    az=210):  # fmt: skip
    """The same from one K-batched stack."""
    total = _stack(jnp.asarray(k0s), lmax, radius, pitch, thickness, material_slab)
    x, _ = total.bands_kz(az)
    return dict(kz=np.asarray(x) * az / np.pi)


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    k0s = 2 * np.pi * np.linspace(1 / 10_000, 1 / 350, 200)
    kz = compute_batched(k0s)["kz"]
    fig, ax = plt.subplots()
    for k0, row in zip(k0s, kz, strict=True):
        sel = row[np.abs(np.imag(row)) < 0.1]
        f = 299792.458 * k0 / (2 * np.pi)
        ax.scatter(sel.real, len(sel) * [f], 0.2, c="C0")
        ax.scatter(sel.imag, len(sel) * [f], 0.2, c="C1")
    ax.set_xlabel("$k_z a / \\pi$")
    ax.set_ylabel("Frequency (THz)")
    plt.show()
