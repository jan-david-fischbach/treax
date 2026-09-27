"""Spike E1.4: Wood anomaly and treams' 3d 9-shell cap at large k a.

Run: ``uv run python benchmarks/spikes/e1_4_lattice/edge.py``

1. Wood anomaly: ``|kpar + G| = k`` for one reciprocal vector (``beta = 1``), where
   treams switches to its regularised ``_redincgamma`` branch. Compared for the
   reciprocal sums in 1d, 2d and 3d (lmax = 10), strategies (a), (b), (c).
2. 3d cap: treams sums at most 10 shells (N = 9). For k a in [10, 30] the uncapped
   pre-pass is evaluated and the capped result (treams, and our N = 9) is compared
   with a reference cube N = 16.
"""

import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import treams.lattice as tl

sys.path.insert(0, str(Path(__file__).parent))
import esum  # noqa: E402
import esum_nd as en  # noqa: E402

LMAX = 10
L1 = np.arange(-LMAX, LMAX + 1)
LS3, MS3 = en.sw_modes(LMAX)


def rel(x, ref):
    x = np.asarray(x)
    fin = np.isfinite(ref).all(-1) & np.isfinite(x).all(-1)
    scale = np.abs(ref).max(-1, keepdims=True)
    e = (np.abs(x - ref) / np.maximum(scale, 1e-300))[fin]
    return e.max() if e.size else np.nan, int((~fin).sum())


def row(dim, s, x, ref):
    e, nf = rel(x, ref)
    print(f"| {dim} | {s} | {e:.1e} | {nf} |")


def wood():
    kw = 2 * np.pi - 0.4  # |0.4 - 2 pi| = k: beta = -1 for G = -2 pi (a = 1)
    k = np.array([kw * 0.9, kw, kw * 1.1])
    print(f"\nWood anomaly: k = {k}, kpar_x = 0.4, a = 1 (beta = 1 at k[1])")
    print("| dim | strategy | max err / max|S| | non-finite k |")
    print("|---|---|---|---|")
    kj = jnp.asarray(k)
    # 1d
    ref = tl.recsumcw1d(L1[None], k[:, None], 0.4, 1.0, 0.0, 0)
    kp = jnp.asarray([0.4])
    nb = en.prepass_shells("rec", 1, LMAX, k, [0.4], 1.0, 0.0)
    for s, x in (
        ("a", en.sum_cube("rec", 1, LMAX, kj, kp, 1.0, 0.0)),
        ("b", en.sum_cube("rec", 1, LMAX, kj, kp, 1.0, 0.0, nb)),
        ("c", en.sum_while("rec", 1, LMAX, kj, kp, 1.0, 0.0)[0]),
    ):
        row("1d", s, x, ref)
    # 2d
    a2 = np.eye(2)
    ref = tl.recsumcw2d(L1[None], k[:, None], [0.4, 0.0], a2, [0.0, 0.0], 0)
    kp = jnp.asarray([0.4, 0.0])
    nb = esum.prepass_shells("rec", LMAX, k, [0.4, 0.0], a2, [0.0, 0.0])
    for s, x in (
        ("a", esum.sum_cube("rec", LMAX, kj, kp, a2, [0.0, 0.0])),
        ("b", esum.sum_cube("rec", LMAX, kj, kp, a2, [0.0, 0.0], nb)),
        ("c", esum.sum_while("rec", LMAX, kj, kp, a2, [0.0, 0.0])[0]),
    ):
        row("2d", s, x, ref)
    # 3d
    a3, r3, kp3 = np.eye(3), np.zeros(3), np.array([0.4, 0.0, 0.0])
    ref = tl.recsumsw3d(LS3[None], MS3[None], k[:, None], kp3, a3, r3, 0)
    kp = jnp.asarray(kp3)
    nb = en.prepass_shells("rec", 3, LMAX, k, kp3, a3, r3)
    for s, x in (
        ("a", en.sum_cube("rec", 3, LMAX, kj, kp, a3, r3)),
        ("b", en.sum_cube("rec", 3, LMAX, kj, kp, a3, r3, nb)),
        ("c", en.sum_while("rec", 3, LMAX, kj, kp, a3, r3)[0]),
    ):
        row("3d", s, x, ref)


def cap3d(nref=16):
    a3, r3, kp3 = np.eye(3), np.array([0.2, 0.1, 0.35]), np.array([0.1, 0.2, 0.3])
    k = np.array([10.0, 15.0, 20.0, 30.0])
    kj, kp = jnp.asarray(k), jnp.asarray(kp3)
    print(f"\n3d cap (cubic a = 1, r != 0), reference: our cube N = {nref}")
    print(
        "| sum | k | N wanted (uncapped pre-pass) | treams vs ref "
        "| ours N=9 vs ref | ours N=wanted vs ref |"
    )
    print("|---|---|---|---|---|---|")
    for kind in ("rec", "real"):
        f = tl.recsumsw3d if kind == "rec" else tl.realsumsw3d
        for kk in k:
            k1 = np.array([kk])
            nw = en.prepass_shells(kind, 3, LMAX, k1, kp3, a3, r3, cap=60)
            k1j = jnp.asarray(k1)
            ref = np.asarray(en.sum_cube(kind, 3, LMAX, k1j, kp, a3, r3, nref))
            tr = f(LS3[None], MS3[None], k1[:, None], kp3, a3, r3, 0)
            o9 = en.sum_cube(kind, 3, LMAX, k1j, kp, a3, r3, 9)
            ow = en.sum_cube(kind, 3, LMAX, k1j, kp, a3, r3, min(nw, nref))
            print(
                f"| {kind} | {kk:g} | {nw} | {rel(tr, ref)[0]:.1e} "
                f"| {rel(o9, ref)[0]:.1e} | {rel(ow, ref)[0]:.1e} |",
                flush=True,
            )
    del kj


if __name__ == "__main__":
    wood()
    cap3d()
