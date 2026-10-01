"""2d photonic crystal of cylinders: smallest singular value of 1 - T C.

treax version of treams' ``docs/examples/crystal_tmatrixc.py``.
"""

import jax.numpy as jnp
import numpy as np

import treax

MATERIALS = [treax.Material(12.4), treax.Material()]


def compute(k0s, mmax=3, radius=0.2, pitch=0.3):
    """Smallest singular value of the lattice interaction matrix per ``k0``."""
    lattice = treax.Lattice.square(pitch)
    res = []
    for k0 in k0s:
        cyl = treax.TMatrixC.cylinder(0, mmax, k0, radius, MATERIALS)
        m = cyl.latticeinteraction(lattice, [0, 0]).data[0]
        res.append(np.linalg.svd(np.asarray(m), compute_uv=False)[-1])
    return dict(svd_min=np.array(res))


def compute_batched(k0s, mmax=3, radius=0.2, pitch=0.3):
    """The same with one K-batched T-matrix and a batched SVD."""
    lattice = treax.Lattice.square(pitch)
    cyl = treax.TMatrixC.cylinder(0, mmax, jnp.asarray(k0s), radius, MATERIALS)
    m = cyl.latticeinteraction(lattice, [0, 0]).data
    return dict(svd_min=np.asarray(jnp.linalg.svd(m, compute_uv=False)[:, -1]))


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    k0s = 2 * np.pi * np.linspace(0.01, 1, 200)
    fig, ax = plt.subplots()
    ax.semilogy(299.792458 * k0s / (2 * np.pi), compute_batched(k0s)["svd_min"])
    ax.set_xlabel("Frequency (THz)")
    ax.set_ylabel("Smallest singular value")
    plt.show()
