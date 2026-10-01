"""Transmission and reflection of a chiral slab (oblique incidence).

treax version of treams' ``docs/examples/slab.py``. ``compute_batched`` treats all
wave numbers in one K-batched S-matrix (the tangential wave vector scales with k0, so
the basis carries a K axis).
"""

import jax.numpy as jnp
import numpy as np

import treax

MATERIALS = [(), (12.4 + 1j, 1 + 0.1j, 0.5 + 0.05j), (2, 2)]


def compute(k0s, thickness=50):
    """``tr[pol, k, (T, R)]`` for the two helicities."""
    tr = np.zeros((2, len(k0s), 2))
    for i, k0 in enumerate(k0s):
        pwb = treax.PlaneWaveBasisByComp.default([0, 0.5 * k0])
        slab = treax.SMatrices.slab(thickness, pwb, k0, MATERIALS)
        tr[0, i, :] = np.ravel(slab.tr([1, 0]))
        tr[1, i, :] = np.ravel(slab.tr([0, 1]))
    return dict(tr=tr)


def compute_batched(k0s, thickness=50):
    """The same with one K-batched S-matrix."""
    k0s = jnp.asarray(k0s)
    kpars = jnp.stack([jnp.zeros_like(k0s), 0.5 * k0s], -1)[:, None, :]  # (K, 1, 2)
    pwb = treax.PlaneWaveBasisByComp.default(kpars)
    slab = treax.SMatrices.slab(thickness, pwb, k0s, MATERIALS)
    tr = [jnp.stack(slab.tr(jnp.asarray([p])), -1) for p in ([1, 0], [0, 1])]
    return dict(tr=np.asarray(jnp.stack(tr)))


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    k0s = 2 * np.pi * np.linspace(1 / 1000, 1 / 300, 50)
    tr = compute_batched(k0s)["tr"]
    f = 299792.458 * k0s / (2 * np.pi)
    fig, ax = plt.subplots()
    for i, name in enumerate(("negative", "positive")):
        ax.plot(f, tr[i, :, 0], label=f"T {name}")
        ax.plot(f, tr[i, :, 1], label=f"R {name}")
    ax.set_xlabel("Frequency (THz)")
    ax.legend()
    plt.show()
