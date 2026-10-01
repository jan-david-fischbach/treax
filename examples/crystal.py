"""Simple cubic photonic crystal of spheres: smallest singular value of 1 - T C.

treax version of treams' ``docs/examples/crystal.py``. ``compute_batched`` builds the
spheres for all wave numbers at once and uses a batched SVD.
"""

import jax.numpy as jnp
import numpy as np

import treax

MATERIALS = [treax.Material(12.4), treax.Material()]


def compute(k0s, lmax=3, radius=0.2, pitch=0.5):
    """Smallest singular value of the lattice interaction matrix per ``k0``."""
    lattice = treax.Lattice.cubic(pitch)
    res = []
    for k0 in k0s:
        sphere = treax.TMatrix.sphere(lmax, k0, radius, MATERIALS)
        m = sphere.latticeinteraction(lattice, [0, 0, 0]).data[0]
        res.append(np.linalg.svd(np.asarray(m), compute_uv=False)[-1])
    return dict(svd_min=np.array(res))


def compute_batched(k0s, lmax=3, radius=0.2, pitch=0.5):
    """The same with one K-batched T-matrix and a batched SVD."""
    lattice = treax.Lattice.cubic(pitch)
    sphere = treax.TMatrix.sphere(lmax, jnp.asarray(k0s), radius, MATERIALS)
    m = sphere.latticeinteraction(lattice, [0, 0, 0]).data
    return dict(svd_min=np.asarray(jnp.linalg.svd(m, compute_uv=False)[:, -1]))


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    k0s = 2 * np.pi * np.linspace(0.01, 1, 200)
    fig, ax = plt.subplots()
    ax.semilogy(299.792458 * k0s / (2 * np.pi), compute_batched(k0s)["svd_min"])
    ax.set_xlabel("Frequency (THz)")
    ax.set_ylabel("Smallest singular value")
    plt.show()
