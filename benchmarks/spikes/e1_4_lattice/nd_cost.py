"""Spike E1.4: cost of the truncation strategies in 1d, 2d and 3d (surrogate summand).

Run: ``uv run python benchmarks/spikes/e1_4_lattice/nd_cost.py``

Only the lattice-point handling is real here. The summand is a cheap pure-JAX stand-in
with the right shapes, ``exp(-(k rho eta)^2 / 2) exp(i m phi) exp(-i kpar . R)`` on a
``(K, P, M)`` grid, with M modes: 2 lmax + 1 for cylindrical sums (1d, 2d) and
(lmax + 1)^2 for spherical sums (2d, 3d). Timings are therefore lower bounds; compiled
memory (XLA memory analysis: arguments + outputs + temporaries) is what the full kernel
also needs, up to the number of live (K, P, M) temporaries.
"""

import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent))
import esum  # noqa: E402

import run  # noqa: E402

K = 100
LMAX = 10


def summand(pts, valid, k, kpar, m):
    x = jnp.asarray(pts, float)
    rho = jnp.sqrt(jnp.sum(x * x, -1) + 1e-30)
    phi = jnp.arctan2(x[:, -1], x[:, 0])
    g = jnp.exp(-0.5 * (k[:, None] * rho[None] * 0.3) ** 2)
    ph = jnp.exp(-1j * (x @ kpar))
    t = g[..., None] * jnp.exp(1j * m[None, :] * phi[:, None])[None] * ph[None, :, None]
    return jnp.where(valid[None, :, None], t, 0)


def cube_fn(dim, n, m):
    pts, _ = esum.cube_points(n, dim)
    valid = np.ones(len(pts), bool)

    def f(k, kpar):
        return summand(pts, valid, k, kpar, m).sum(1)

    return f, len(pts)


def while_fn(dim, nshells, m):
    shells, mask = esum.padded_shells(nshells, dim)

    def f(k, kpar):
        def body(c):
            i, s = c
            t = summand(jnp.asarray(shells)[i], jnp.asarray(mask)[i], k, kpar, m)
            return i + 1, s + t.sum(1)

        s0 = jnp.zeros((k.shape[0], m.size), jnp.complex128)
        return jax.lax.while_loop(lambda c: c[0] < nshells, body, (0, s0))[1]

    return f, shells.shape[1]


def measure(f, k, kpar):
    t = time.perf_counter()
    comp = jax.jit(f).lower(k, kpar).compile()
    ct = time.perf_counter() - t
    comp(k, kpar).block_until_ready()
    best = np.inf
    for _ in range(3):
        t = time.perf_counter()
        comp(k, kpar).block_until_ready()
        best = min(best, time.perf_counter() - t)
    return ct, best, run._compiled_bytes(comp)


def main():
    k = jnp.asarray(np.geomspace(0.3, 30, K))
    rows = []
    setups = [
        ("1d cw", 1, 2 * LMAX + 1),
        ("2d cw", 2, 2 * LMAX + 1),
        ("2d sw", 2, (LMAX + 1) ** 2),
        ("3d sw", 3, (LMAX + 1) ** 2),
    ]
    for name, dim, nm in setups:
        m = np.arange(nm) % (2 * LMAX + 1) - LMAX
        kpar = jnp.asarray(np.linspace(0.1, 0.3, dim))
        nmax = esum.MAX_SHELLS[dim] - 1
        for label, (f, p) in [
            (f"a: cube N={nmax}", cube_fn(dim, nmax, m)),
            ("b: cube N=4", cube_fn(dim, 4, m)),
            ("b: cube N=8", cube_fn(dim, 8, m)),
            (f"c: while, {nmax + 1} shells", while_fn(dim, nmax + 1, m)),
        ]:
            if dim == 1 and label.startswith("b"):
                continue
            ct, rt, mem = measure(f, k, kpar)
            rows.append((name, nm, label, p, ct, rt, mem))
            print(rows[-1], flush=True)
    print(f"\nK = {K}, lmax = {LMAX}, surrogate summand\n")
    print(
        "| sum | modes M | strategy | points per step | compile [s] | run [s] "
        "| compiled MB |"
    )
    print("|---|---|---|---|---|---|---|")
    for name, nm, label, p, ct, rt, mem in rows:
        mb = "n/a" if mem is None else f"{mem / 1e6:.1f}"
        print(f"| {name} | {nm} | {label} | {p} | {ct:.2f} | {rt:.2e} | {mb} |")


if __name__ == "__main__":
    main()
