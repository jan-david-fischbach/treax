"""Transmission and reflection of a chiral slab (oblique incidence).

treax version of treams' ``docs/examples/slab.py``: the tangential wave vector scales
with k0, so the plane wave basis carries a K axis; the whole spectrum is one compiled,
K-batched S-matrix computation.
"""

import _common  # noqa: F401 (persistent compilation cache)
import jax
import jax.numpy as jnp
import numpy as np

import treax

MATERIALS = [(), (12.4 + 1j, 1 + 0.1j, 0.5 + 0.05j), (2, 2)]
K0S = 2 * np.pi * np.linspace(1 / 1000, 1 / 300, 50)


@jax.jit
def _tr(k0s, thickness):
    kpars = jnp.stack([jnp.zeros_like(k0s), 0.5 * k0s], -1)[:, None, :]  # (K, 1, 2)
    pwb = treax.PlaneWaveBasisByComp.default(kpars)
    slab = treax.SMatrices.slab(thickness, pwb, k0s, MATERIALS)
    return jnp.stack(
        [jnp.stack(slab.tr(jnp.asarray([p])), -1) for p in ([1.0, 0], [0, 1.0])]
    )


def compute(k0s=K0S, thickness=50):
    """``tr[pol, k, (T, R)]`` for the two helicities."""
    return dict(tr=np.asarray(_tr(jnp.asarray(k0s), float(thickness))))


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    tr = compute()["tr"]
    f = 299792.458 * K0S / (2 * np.pi)
    fig, ax = plt.subplots()
    for i, name in enumerate(("negative", "positive")):
        ax.plot(f, tr[i, :, 0], label=f"T {name}")
        ax.plot(f, tr[i, :, 1], label=f"R {name}")
    ax.set_xlabel("Frequency (THz)")
    ax.legend()
    plt.show()
