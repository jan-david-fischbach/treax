"""Spike E1.4: accuracy of the three truncation strategies against treams.

Run: ``uv run python benchmarks/spikes/e1_4_lattice/accuracy.py [K]``
"""

import sys
import time
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import treams.lattice as tl

sys.path.insert(0, str(Path(__file__).parent))
import esum  # noqa: E402

LMAX = 10
LS = np.arange(-LMAX, LMAX + 1)
CONFIGS = {
    # name: (a, kpar, r)
    "oblique, r=0": (np.array([[1.0, 0.0], [0.3, 1.1]]), [0.4, -0.2], [0.0, 0.0]),
    "square, r!=0": (np.array([[1.0, 0.0], [0.0, 1.0]]), [0.1, 0.3], [0.2, 0.35]),
}


def ks(n):
    return np.geomspace(0.3, 30.0, n)


def main(nk=8):
    k = ks(nk)
    rows = []
    for cname, (a, kpar, r) in CONFIGS.items():
        kpar, r = np.asarray(kpar, float), np.asarray(r, float)
        for kind, tf in [("real", tl.realsumcw2d), ("rec", tl.recsumcw2d)]:
            t0 = time.perf_counter()
            ref = tf(LS[None, :], k[:, None], kpar, a, r, 0)
            t_ref = time.perf_counter() - t0
            nb = esum.prepass_shells(kind, LMAX, k, kpar, a, r)
            res = {
                "a": (
                    esum.sum_cube(kind, LMAX, jnp.asarray(k), jnp.asarray(kpar), a, r),
                    19,
                ),
                "b": (
                    esum.sum_cube(
                        kind, LMAX, jnp.asarray(k), jnp.asarray(kpar), a, r, nb
                    ),
                    nb,
                ),
            }
            c, ns = esum.sum_while(kind, LMAX, jnp.asarray(k), jnp.asarray(kpar), a, r)
            res["c"] = (c, int(ns) - 1)
            scale = np.abs(ref).max(-1, keepdims=True)
            for s, (x, n) in res.items():
                x = np.asarray(x)
                err = np.abs(x - ref)
                rows.append(
                    (
                        cname,
                        kind,
                        s,
                        n,
                        err.max(),
                        (err / np.maximum(scale, 1e-300)).max(),
                    )
                )
            print(
                f"# {cname} {kind}: treams {t_ref:.3f}s, "
                f"|S| max {np.abs(ref).max():.2e}"
            )
    print(f"\nK = {nk} wavenumbers in [0.3, 30] (geomspace), lmax = {LMAX}\n")
    print(
        "| lattice | sum | strategy | N (max shell) | max abs err "
        "| max err / max_l|S| |"
    )
    print("|---|---|---|---|---|---|")
    for c, kind, s, n, ea, er in rows:
        print(f"| {c} | {kind} | {s} | {n} | {ea:.1e} | {er:.1e} |")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
