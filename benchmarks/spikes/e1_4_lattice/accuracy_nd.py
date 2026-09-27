"""Spike E1.4: 1d and 3d accuracy of the truncation strategies against treams.

Run: ``uv run python benchmarks/spikes/e1_4_lattice/accuracy_nd.py [K]``

Strategies (a) cube, (b) pre-pass N, (b') pre-pass N rounded to the bucket set,
(c) while_loop, (s) shell-block scan over the bucketed cube (ADR-005 kernel), for
treams' ``realsumcw1d``/``recsumcw1d`` and ``realsumsw3d``/``recsumsw3d`` at
lmax = 10 with the real summands (treams callbacks for the special functions).
Errors are normalised by ``max_modes |S|`` per k, as in ``accuracy.py``.
"""

import sys
import time
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import treams.lattice as tl
import treams.special as tsp

sys.path.insert(0, str(Path(__file__).parent))
import esum  # noqa: E402, F401  (enables x64)
import esum_nd as en  # noqa: E402

LMAX = 10
L1 = np.arange(-LMAX, LMAX + 1)
LS3, MS3 = en.sw_modes(LMAX)

CONFIGS = {
    # name: (dim, a, kpar, r, kmax)
    "1d, r=0": (1, 1.0, [0.4], 0.0, 30.0),
    "1d, r!=0": (1, 1.3, [-0.25], 0.3, 30.0),
    "1d, kpar=r=0": (1, 1.0, [0.0], 0.0, 30.0),
    "3d oblique, r=0": (
        3,
        np.array([[1.0, 0, 0], [0.2, 1.1, 0], [0.1, 0.3, 0.9]]),
        [0.3, -0.2, 0.1],
        [0.0, 0.0, 0.0],
        10.0,
    ),
    "3d cubic, r!=0": (3, np.eye(3), [0.1, 0.2, 0.3], [0.2, 0.1, 0.35], 10.0),
}


def check_ylm():
    th, ph = np.array([0.3, 1.1, 2.9]), np.array([-2.0, 0.4, 3.0])
    ref = np.stack([tsp.sph_harm(MS3, LS3, p, t) for t, p in zip(th, ph, strict=True)])
    got = np.asarray(en.ylm(LS3, MS3, jnp.asarray(th), jnp.asarray(ph), LMAX))
    err = np.abs(got - ref).max()
    assert err < 1e-12, err
    return err


def reference(kind, dim, k, kpar, a, r):
    if dim == 1:
        f = tl.realsumcw1d if kind == "real" else tl.recsumcw1d
        return f(L1[None, :], k[:, None], kpar[0], a, r, 0)
    f = tl.realsumsw3d if kind == "real" else tl.recsumsw3d
    return f(LS3[None, :], MS3[None, :], k[:, None], kpar, a, r, 0)


def run_config(name, dim, a, kpar, r, k):
    rows = []
    kpar = np.asarray(kpar, float)
    kj, kparj = jnp.asarray(k), jnp.asarray(kpar)
    for kind in ("real", "rec"):
        t0 = time.perf_counter()
        ref = reference(kind, dim, k, kpar, a, r)
        t_ref = time.perf_counter() - t0
        nb = en.prepass_shells(kind, dim, LMAX, k, kpar, a, r)
        nbk = en.bucket(nb, dim)
        nmax = en.MAX_SHELLS[dim] - 1
        res = {
            "a": (en.sum_cube(kind, dim, LMAX, kj, kparj, a, r), nmax),
            "b": (en.sum_cube(kind, dim, LMAX, kj, kparj, a, r, nb), nb),
            "b'": (en.sum_cube(kind, dim, LMAX, kj, kparj, a, r, nbk), nbk),
        }
        c, ns = en.sum_while(kind, dim, LMAX, kj, kparj, a, r)
        res["c"] = (c, int(ns) - 1)
        nblk = 1 if dim == 1 else 4
        res["s"] = (en.sum_scan(kind, dim, LMAX, kj, kparj, a, r, nbk, nblk), nbk)
        scale = np.abs(ref).max(-1, keepdims=True)
        for s, (x, n) in res.items():
            err = np.abs(np.asarray(x) - ref)
            rel = err / np.maximum(scale, 1e-300)
            rows.append((name, kind, s, n, err.max(), rel.max()))
        print(
            f"# {name} {kind}: treams {t_ref:.2f}s, |S| max {np.abs(ref).max():.2e}, "
            f"N(b) = {nb}",
            flush=True,
        )
    return rows


def main(nk=8):
    print(f"Y_lm check vs treams.special.sph_harm: {check_ylm():.1e}")
    rows = []
    for name, (dim, a, kpar, r, kmax) in CONFIGS.items():
        k = np.geomspace(0.3, kmax, nk)
        rows += run_config(name, dim, a, kpar, r, k)
    print(f"\nK = {nk} wavenumbers in [0.3, kmax] (geomspace), lmax = {LMAX}\n")
    print(
        "| lattice | sum | strategy | N (max shell) | max abs err "
        "| max err / max_modes|S| |"
    )
    print("|---|---|---|---|---|---|")
    for c, kind, s, n, ea, er in rows:
        print(f"| {c} | {kind} | {s} | {n} | {ea:.1e} | {er:.1e} |")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
