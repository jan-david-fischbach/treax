"""Broadband scattering of a large random sphere cluster (K-batched solve).

Not in treams' examples: 64 dielectric spheres, the full multiple-scattering solve
``(1 - T C)^{-1} T`` and the cross sections for 100 wavelengths, all as one K-batched
computation (``(K, N, N)`` coupling, batched solve). treams solves one wavelength
after the other (``treams_reference``).
"""

import functools

import _common  # noqa: F401 (persistent compilation cache)
import jax
import jax.numpy as jnp
import numpy as np

import treax

MATERIALS = [treax.Material(6.25 + 0.01j), treax.Material()]  # TiO2-like in vacuum


def positions(n=64, spacing=180.0, jitter=40.0, seed=0):
    """Spheres on a jittered cubic grid (nm)."""
    side = int(np.ceil(n ** (1 / 3)))
    grid = np.stack(np.meshgrid(*(np.arange(side),) * 3, indexing="ij"), -1)
    pos = grid.reshape(-1, 3)[:n] * spacing
    pos = pos - pos.mean(0)
    return pos + np.random.default_rng(seed).uniform(-jitter, jitter, pos.shape)


WAVELENGTHS = np.linspace(400, 800, 100)


@functools.partial(jax.jit, static_argnums=(1,))
def _xs(k0s, lmax, radius, pos):
    sphere = treax.TMatrix.sphere(lmax, k0s, radius, MATERIALS)
    tm = treax.TMatrix.cluster([sphere] * pos.shape[0], pos).interaction.solve()
    illu = treax.plane_wave([0.0, 0.0, 1.0], [1.0, 0.0], k0=k0s, material=1)
    sca, ext = tm.xs(illu.expand(tm.basis))
    return jnp.stack([sca, ext], -1)


def compute(wavelengths=WAVELENGTHS, n=64, lmax=2, radius=50.0, chunk=25):
    """Scattering and extinction cross sections ``(K, 2)`` in nm^2.

    The spectrum is evaluated in chunks of ``chunk`` wavelengths to bound the memory
    of the ``(K, N, N)`` matrices.
    """
    k0s = 2 * np.pi / np.asarray(wavelengths)
    pos = jnp.asarray(positions(n))
    out = [np.asarray(_xs(jnp.asarray(k0s[i : i + chunk]), lmax, radius, pos))
           for i in range(0, len(k0s), chunk)]  # fmt: skip
    return dict(xs=np.concatenate(out))


def treams_reference(wavelengths=WAVELENGTHS, n=64, lmax=2, radius=50.0):
    """The same with treams, one wavelength after the other."""
    import treams

    mats = [treams.Material(6.25 + 0.01j), treams.Material()]
    pos = positions(n)
    res = []
    for wl in wavelengths:
        k0 = 2 * np.pi / wl
        sphere = treams.TMatrix.sphere(lmax, k0, radius, mats)
        tm = treams.TMatrix.cluster([sphere] * n, pos).interaction.solve()
        illu = treams.plane_wave([0, 0, 1], [1, 0], k0=k0, material=1)
        res.append(tm.xs(illu))
    return dict(xs=np.array(res))


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    xs = compute()["xs"]
    fig, ax = plt.subplots()
    ax.plot(WAVELENGTHS, xs[:, 1], label="extinction")
    ax.plot(WAVELENGTHS, xs[:, 0], label="scattering")
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Cross section (nm$^2$)")
    ax.legend()
    plt.show()
