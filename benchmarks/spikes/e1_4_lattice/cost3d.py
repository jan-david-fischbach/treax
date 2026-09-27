"""Spike E1.4: 3d cost with the real summand, shell-block scan and N buckets.

Run: ``uv run python benchmarks/spikes/e1_4_lattice/cost3d.py [K]``

``recsumsw3d`` uses the full summand (pure JAX: Y_lm, beta^l, Gamma(1, z)/(-z)).
``realsumsw3d`` uses the full summand except ``intkambe``, which is the pure-JAX
surrogate of ``esum.py`` (the treams callback costs ~4 us per value and would
measure the host, not the truncation). K = 100, lmax = 10 (M = 121 modes), oblique
lattice, r != 0 (so no callback in the zero term and reverse mode works).

Also: (1) reverse mode through the scan kernel vs the plain cube, and (2) how many
distinct N (= compilations) the pre-pass produces over random k batches, raw and
rounded to the ADR-005 bucket set, with the accuracy cost of rounding.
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
import esum_nd as en  # noqa: E402

import run  # noqa: E402

LMAX = 10
A = np.array([[1.0, 0, 0], [0.2, 1.1, 0], [0.1, 0.3, 0.9]])
KPAR = np.array([0.3, -0.2, 0.1])
R = np.array([0.2, 0.1, 0.35])


def measure(f, *args):
    t = time.perf_counter()
    comp = jax.jit(f).lower(*args).compile()
    ct = time.perf_counter() - t
    jax.block_until_ready(comp(*args))
    best = np.inf
    for _ in range(3):
        t = time.perf_counter()
        jax.block_until_ready(comp(*args))
        best = min(best, time.perf_counter() - t)
    return ct, best, run._compiled_bytes(comp)


def strategies(kind, nb):
    nmax = en.MAX_SHELLS[3] - 1

    def cube(n):
        return lambda k, kp: en.sum_cube(kind, 3, LMAX, k, kp, A, R, n)

    def scan(n, nbl):
        return lambda k, kp: en.sum_scan(kind, 3, LMAX, k, kp, A, R, n, nbl)

    def whilef(k, kp):
        return en.sum_while(kind, 3, LMAX, k, kp, A, R)[0]

    return [
        (f"a: cube N={nmax}", cube(nmax), (2 * nmax + 1) ** 3),
        (f"b: cube N={nb}", cube(nb), (2 * nb + 1) ** 3),
        (f"s: scan N={nb}, 4 blocks", scan(nb, 4), (2 * nb + 1) ** 3 // 4),
        (f"s: scan N={nb}, 16 blocks", scan(nb, 16), (2 * nb + 1) ** 3 // 16),
        (f"s: scan N={nmax}, 16 blocks", scan(nmax, 16), (2 * nmax + 1) ** 3 // 16),
        (f"c: while, {nmax + 1} shells", whilef, 8 * nmax**2 * 3 + 2),
    ]


def cost(nk):
    esum.use_surrogate(True)
    rows = []
    for kmax in (3.0, 10.0):
        k = np.geomspace(0.3, kmax, nk)
        for kind in ("rec", "real"):
            nb = en.bucket(en.prepass_shells(kind, 3, LMAX, k, KPAR, A, R), 3)
            for label, f, p in strategies(kind, nb):
                ct, rt, mem = measure(f, jnp.asarray(k), jnp.asarray(KPAR))
                rows.append((kind, kmax, label, p, ct, rt, mem))
                print(rows[-1], flush=True)
    esum.use_surrogate(False)
    print(f"\n3d sw, K = {nk}, lmax = {LMAX}, M = 121\n")
    print(
        "| sum | k range | strategy | points per step | compile [s] | run [s] "
        "| compiled MB |"
    )
    print("|---|---|---|---|---|---|---|")
    for kind, kmax, label, p, ct, rt, mem in rows:
        mb = "n/a" if mem is None else f"{mem / 1e6:.0f}"
        print(f"| {kind} | 0.3-{kmax:g} | {label} | {p} | {ct:.2f} | {rt:.3f} | {mb} |")


def grad_check(nk):
    """Reverse mode w.r.t. k and kpar: scan kernel vs plain cube (rec, pure JAX)."""
    k = jnp.asarray(np.geomspace(0.5, 5.0, nk))
    kp = jnp.asarray(KPAR)
    nb = en.bucket(en.prepass_shells("rec", 3, LMAX, np.asarray(k), KPAR, A, R), 3)

    s0 = en.sum_cube("rec", 3, LMAX, k, kp, A, R, nb)
    w = 1 / (jnp.abs(s0) ** 2 + 1)  # fixed weights: every mode contributes O(1)

    def loss(f):
        def g(k, kp):
            return jnp.sum(jnp.abs(f(k, kp)) ** 2 * w)

        return g

    fc = loss(lambda k, kp: en.sum_cube("rec", 3, LMAX, k, kp, A, R, nb))
    fs = loss(lambda k, kp: en.sum_scan("rec", 3, LMAX, k, kp, A, R, nb, 8))
    out = {}
    for name, f in (("cube", fc), ("scan", fs)):
        gf = jax.grad(f, argnums=(0, 1))
        ct, rt, mem = measure(gf, k, kp)
        out[name] = (jax.jit(gf)(k, kp), ct, rt, mem)
    gk = (
        np.abs(out["scan"][0][0] - out["cube"][0][0]).max()
        / np.abs(out["cube"][0][0]).max()
    )
    gp = (
        np.abs(out["scan"][0][1] - out["cube"][0][1]).max()
        / np.abs(out["cube"][0][1]).max()
    )
    # finite-difference check of the scan gradient w.r.t. k[0]
    h = 1e-6 * float(k[0])
    e = jnp.zeros_like(k).at[0].set(h)
    fd = (fs(k + e, kp) - fs(k - e, kp)) / (2 * h)
    fderr = abs(float(fd) - float(out["scan"][0][0][0])) / abs(float(fd))
    print(f"\nreverse mode, rec 3d, K = {nk}, N = {nb}")
    print("| kernel | compile [s] | run [s] | compiled MB |")
    print("|---|---|---|---|")
    for name, (_, ct, rt, mem) in out.items():
        print(f"| {name} | {ct:.2f} | {rt:.3f} | {mem / 1e6:.0f} |")
    print(f"scan vs cube grad: k {gk:.1e}, kpar {gp:.1e}; scan vs FD (k0): {fderr:.1e}")


def buckets(ntrials=200, nk=16, seed=0):
    """Distinct N over random k batches (log-uniform in [0.05, 40]), raw vs bucketed."""
    rng = np.random.default_rng(seed)
    print("\n| dim | sum | distinct N raw | distinct N bucketed | max N_bucket / N |")
    print("|---|---|---|---|---|")
    cfg = {1: (1.0, [0.4], 0.3), 2: None, 3: (A, KPAR, R)}
    for dim in (1, 2, 3):
        for kind in ("real", "rec"):
            raw, bk = set(), set()
            ratio = 1.0
            for _ in range(ntrials):
                lo, hi = np.sort(rng.uniform(np.log(0.05), np.log(40), 2))
                k = np.exp(np.linspace(lo, hi, nk))
                if dim == 2:
                    a2 = np.array([[1.0, 0.0], [0.3, 1.1]])
                    n = esum.prepass_shells(kind, 10, k, [0.4, -0.2], a2, [0, 0])
                else:
                    a, kp, r = cfg[dim]
                    n = en.prepass_shells(kind, dim, LMAX, k, kp, a, r)
                b = en.bucket(n, dim)
                raw.add(n)
                bk.add(b)
                ratio = max(ratio, ((2 * b + 1) / (2 * n + 1)) ** dim)
            print(
                f"| {dim}d | {kind} | {len(raw)} ({sorted(raw)}) | {len(bk)} "
                f"({sorted(bk)}) | {ratio:.2f} (points) |"
            )


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    nk = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    if what in ("all", "buckets"):
        buckets()
    if what in ("all", "grad"):
        grad_check(8)
    if what in ("all", "cost"):
        cost(nk)
