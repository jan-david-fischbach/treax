"""2d photonic crystal of cylinders: smallest singular value of 1 - T C.

treax version of treams' ``docs/examples/crystal_tmatrixc.py``: one K-batched
cylindrical T-matrix, the lattice sums for all wave numbers in one call, and a batched
SVD.
"""

import _common  # noqa: F401 (persistent compilation cache)
import jax.numpy as jnp
import numpy as np

import treax

MATERIALS = [treax.Material(12.4), treax.Material()]
K0S = 2 * np.pi * np.linspace(0.01, 1, 200)


def compute(k0s=K0S, mmax=3, radius=0.2, pitch=0.3):
    """Smallest singular value of the lattice interaction matrix per ``k0``."""
    lattice = treax.Lattice.square(pitch)
    cyl = treax.TMatrixC.cylinder(0, mmax, jnp.asarray(k0s), radius, MATERIALS)
    m = cyl.latticeinteraction(lattice, [0, 0]).data
    return dict(svd_min=np.asarray(jnp.linalg.svd(m, compute_uv=False)[:, -1]))


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    ax.semilogy(299.792458 * K0S / (2 * np.pi), compute()["svd_min"])
    ax.set_xlabel("Frequency (THz)")
    ax.set_ylabel("Smallest singular value")
    plt.show()
