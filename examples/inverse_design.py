"""Gradient-based inverse design of a sphere cluster (automatic differentiation).

Not in treams' examples: the positions and radii of 8 silicon-like spheres are
optimized to maximize the band-averaged extinction for a plane wave. treax computes
the exact gradient w.r.t. all 32 parameters with one reverse pass (``jax.grad``) over
the K-batched spectrum; with treams the gradient needs finite differences, i.e.
``2 * 32 + 1`` spectrum evaluations per step (``treams_fd_gradient``).
"""

import functools

import _common  # noqa: F401 (persistent compilation cache)
import jax
import jax.numpy as jnp
import numpy as np

import treax

EPS = 12.25 + 0.05j
WAVELENGTHS = np.linspace(600, 700, 16)
N = 8


def initial(n=N, seed=1):
    """Initial parameters: positions ``(n, 3)`` (nm) and radii ``(n,)`` (nm)."""
    rng = np.random.default_rng(seed)
    pos = rng.uniform(-200, 200, (n, 3))
    return dict(pos=jnp.asarray(pos), radii=jnp.full(n, 60.0))


def objective(params, k0s, lmax=2):
    """Band-averaged extinction cross section (nm^2)."""
    mats = [treax.Material(EPS), treax.Material()]
    spheres = [treax.TMatrix.sphere(lmax, k0s, r, mats) for r in params["radii"]]
    tm = treax.TMatrix.cluster(spheres, params["pos"]).interaction.solve()
    illu = treax.plane_wave([0.0, 0.0, 1.0], [1.0, 0.0], k0=k0s, material=1)
    _, ext = tm.xs(illu.expand(tm.basis))
    return jnp.mean(ext)


@functools.partial(jax.jit, static_argnums=(2,))
def value_and_grad(params, k0s, lmax=2):
    """Objective and its gradient w.r.t. all parameters (one compiled program)."""
    return jax.value_and_grad(objective)(params, k0s, lmax)


def compute(steps=30, lr=0.02, wavelengths=WAVELENGTHS, lmax=2):
    """Normalized gradient ascent; returns the objective history and the design."""
    k0s = jnp.asarray(2 * np.pi / np.asarray(wavelengths))
    params = initial()
    history = []
    for _ in range(steps):
        val, g = value_and_grad(params, k0s, lmax)
        history.append(float(val))
        scale = {"pos": 400.0, "radii": 60.0}
        params = {
            k: params[k] + lr * scale[k] * g[k] / (jnp.linalg.norm(g[k]) + 1e-30)
            for k in params
        }
        params["radii"] = jnp.clip(params["radii"], 30.0, 90.0)
    return dict(history=np.array(history), pos=np.asarray(params["pos"]),
                radii=np.asarray(params["radii"]))  # fmt: skip


def treams_objective(pos, radii, wavelengths=WAVELENGTHS, lmax=2):
    """The objective with treams (one wavelength after the other)."""
    import treams

    mats = [treams.Material(EPS), treams.Material()]
    ext = []
    for wl in wavelengths:
        k0 = 2 * np.pi / wl
        spheres = [treams.TMatrix.sphere(lmax, k0, r, mats) for r in radii]
        tm = treams.TMatrix.cluster(spheres, pos).interaction.solve()
        illu = treams.plane_wave([0, 0, 1], [1, 0], k0=k0, material=1)
        ext.append(tm.xs(illu)[1])
    return float(np.mean(ext))


def treams_fd_gradient(pos, radii, h=1e-3, **kw):
    """Central finite-difference gradient with treams (``2 * n_params + 1`` calls)."""
    x0 = np.concatenate([np.ravel(pos), radii])
    n = len(radii)

    def f(x):
        return treams_objective(x[: 3 * n].reshape(n, 3), x[3 * n :], **kw)

    val = f(x0)
    grad = np.zeros_like(x0)
    for i in range(len(x0)):
        e = np.zeros_like(x0)
        e[i] = h
        grad[i] = (f(x0 + e) - f(x0 - e)) / (2 * h)
    return val, grad


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    res = compute()
    fig, ax = plt.subplots()
    ax.plot(res["history"])
    ax.set_xlabel("Step")
    ax.set_ylabel("Mean extinction (nm$^2$)")
    plt.show()
