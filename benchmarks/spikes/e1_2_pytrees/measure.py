# ruff: noqa: B023  (lambdas are timed immediately inside the loop)
"""Spike E1.2 (#15) measurements: jit caching, retrace cost, static-metadata hashing,
and gradients for the PyTree design of ADR-003.

Usage:
    uv run python benchmarks/spikes/e1_2_pytrees/measure.py [--quick]

Prints markdown tables (copied into docs/benchmarks/e1.2.md).
"""

from __future__ import annotations

import argparse
import platform
import sys
import time
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import toy  # noqa: E402

import treax  # noqa: E402, F401
from treax.core._types import HashableArray, SphericalWaveBasis  # noqa: E402


def best_of(fn, repeat=7, number=1):
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        for _ in range(number):
            jax.block_until_ready(fn())
        best = min(best, (time.perf_counter() - t0) / number)
    return best


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    print("\n".join(out) + "\n")


# --------------------------------------------------------------------------- A
def trace_counts():
    print("## A. Trace counts (cluster interaction solve, jax.jit)\n")
    n_traces = 0

    @jax.jit
    def solve_cluster(basis, k0):
        nonlocal n_traces
        n_traces += 1  # Python side effect: runs only while tracing
        tm = toy.TMatrix.from_diagonal(toy.toy_mie(basis, k0), k0, basis)
        return tm.interacted(toy.toy_coupling(basis, k0)).data

    rng = np.random.default_rng(0)
    k0 = jnp.linspace(1.0, 2.0, 4)
    pos = rng.normal(size=(2, 3))
    b = SphericalWaveBasis.default(2, 2, pos)
    rows = []

    def step(label, basis, k):
        before = n_traces
        jax.block_until_ready(solve_cluster(basis, k))
        rows.append((label, n_traces - before, n_traces))

    step("first call (lmax=2, K=4)", b, k0)
    step("new k0 values", b, k0 + 0.1)
    step(
        "new positions (`eqx.tree_at`)",
        eqx.tree_at(lambda x: x.positions, b, jnp.asarray(rng.normal(size=(2, 3)))),
        k0,
    )
    step(
        "basis rebuilt from scratch, same modes",
        SphericalWaveBasis.default(2, 2, rng.normal(size=(2, 3))),
        k0,
    )
    step("different lmax (modes change)", SphericalWaveBasis.default(3, 2, pos), k0)
    step("back to lmax=2 (cache hit)", b, k0)
    step("different K (shape change)", b, jnp.linspace(1.0, 2.0, 8))
    step("float32 k0 (dtype change)", b, k0.astype(jnp.float32))
    table(["call", "new traces", "total traces"], rows)


# --------------------------------------------------------------------------- B
def retrace_cost(lmaxs, K=16, nparticles=2):
    print(f"## B. Retrace/compile cost vs basis size (K={K}, {nparticles} particles)\n")
    rng = np.random.default_rng(1)
    k0 = jnp.linspace(1.0, 2.0, K)
    pos = jnp.asarray(rng.normal(size=(nparticles, 3)) * 2)

    def make_f():
        # A fresh function object per measurement: jax.jit shares its caches between
        # wrappers of the same function, which would hide the compile cost.
        def f(basis, k0):
            tm = toy.TMatrix.from_diagonal(toy.toy_mie(basis, k0), k0, basis)
            return tm.interacted(toy.toy_coupling(basis, k0)).data

        return f

    rows = []
    for lmax in lmaxs:
        basis = SphericalWaveBasis.default(lmax, nparticles, pos)
        jf = jax.jit(make_f())
        t0 = time.perf_counter()
        traced = jf.trace(basis, k0)
        t_trace = time.perf_counter() - t0
        t0 = time.perf_counter()
        lowered = traced.lower()
        t_lower = time.perf_counter() - t0
        t0 = time.perf_counter()
        lowered.compile()
        t_compile = time.perf_counter() - t0
        jf2 = jax.jit(make_f())
        t0 = time.perf_counter()
        jax.block_until_ready(jf2(basis, k0))
        t_first = time.perf_counter() - t0
        t_run = best_of(lambda b=basis, jf2=jf2: jf2(b, k0))
        rows.append(
            (
                lmax,
                len(basis),
                f"{t_trace * 1e3:.1f}",
                f"{t_lower * 1e3:.1f}",
                f"{t_compile * 1e3:.1f}",
                f"{t_first * 1e3:.1f}",
                f"{t_run * 1e3:.3f}",
            )
        )
    table(
        [
            "lmax",
            "N",
            "trace [ms]",
            "lower [ms]",
            "XLA compile [ms]",
            "first call total [ms]",
            "cached call [ms]",
        ],
        rows,
    )


# --------------------------------------------------------------------------- C
def hashing(ns):
    print("## C. Static metadata: hash / equality cost vs number of modes N\n")
    rows = []
    for n in ns:
        arr = np.stack(
            [np.zeros(n, int), np.arange(n) + 1, np.zeros(n, int), np.arange(n) % 2], 1
        )
        rows_t = tuple(tuple(int(v) for v in r) for r in arr)
        rows_t2 = tuple(tuple(int(v) for v in r) for r in arr)
        cols_t = tuple(tuple(int(v) for v in c) for c in arr.T)
        cols_t2 = tuple(tuple(int(v) for v in c) for c in arr.T)
        num = max(1, 20_000 // n)
        t_build_h = best_of(lambda a=arr: HashableArray(a), number=num)
        ha, ha2 = HashableArray(arr), HashableArray(arr)
        rows.append(
            (
                n,
                f"{best_of(lambda: hash(rows_t), number=num) * 1e6:.1f}",
                f"{best_of(lambda: rows_t == rows_t2, number=num) * 1e6:.1f}",
                f"{best_of(lambda: hash(cols_t), number=num) * 1e6:.1f}",
                f"{best_of(lambda: cols_t == cols_t2, number=num) * 1e6:.1f}",
                f"{t_build_h * 1e6:.1f}",
                f"{best_of(lambda: hash(ha), number=1000) * 1e6:.2f}",
                f"{best_of(lambda: ha == ha2, number=num) * 1e6:.1f}",
                f"{best_of(lambda: ha == ha, number=1000) * 1e6:.2f}",
            )
        )
    table(
        [
            "N",
            "tuple rows hash [us]",
            "tuple rows eq [us]",
            "tuple cols hash [us]",
            "tuple cols eq [us]",
            "HashableArray build [us]",
            "HA hash [us]",
            "HA eq distinct [us]",
            "HA eq same [us]",
        ],
        rows,
    )


def dispatch(ns):
    print("## D. jit dispatch overhead (cache hit) vs N, trivial function\n")

    def f(b):
        return b.positions.sum()

    rows = []
    pos = jnp.zeros((1, 3))
    for n in ns:
        arr = np.stack(
            [np.zeros(n, int), np.arange(n) + 1, np.zeros(n, int), np.arange(n) % 2], 1
        )
        cols = tuple(tuple(int(v) for v in c) for c in arr.T)
        tb = toy.TupleBasis(cols, pos)
        tb_new = toy.TupleBasis(tuple(tuple(int(v) for v in c) for c in arr.T), pos)
        hb = SphericalWaveBasis(HashableArray(arr), pos)
        jt, jh, jeqx = jax.jit(f), jax.jit(f), eqx.filter_jit(f)
        for j, b in ((jt, tb), (jh, hb), (jeqx, hb)):
            j(b).block_until_ready()
        hb_new = SphericalWaveBasis(HashableArray(arr), pos)  # equal, distinct object
        jh(hb_new).block_until_ready()
        jt(tb_new).block_until_ready()
        rows.append(
            (
                n,
                f"{best_of(lambda: jt(tb), number=200) * 1e6:.1f}",
                f"{best_of(lambda: jt(tb_new), number=200) * 1e6:.1f}",
                f"{best_of(lambda: jh(hb), number=200) * 1e6:.1f}",
                f"{best_of(lambda: jh(hb_new), number=200) * 1e6:.1f}",
                f"{best_of(lambda: jeqx(hb), number=200) * 1e6:.1f}",
            )
        )
    table(
        [
            "N",
            "jax.jit, tuple modes [us]",
            "jax.jit, tuple equal copy [us]",
            "jax.jit, HashableArray [us]",
            "jax.jit, HA equal copy [us]",
            "eqx.filter_jit, HA [us]",
        ],
        rows,
    )


# --------------------------------------------------------------------------- E
def positions_options():
    print("## E. Where positions live: in the basis vs separate field\n")
    rng = np.random.default_rng(3)
    k0 = jnp.linspace(1.0, 2.0, 4)
    arr = toy.default_modes(3, 2)
    counts = {"in basis": 0, "separate": 0}

    @jax.jit
    def in_basis(b, k0):
        counts["in basis"] += 1
        return toy.toy_coupling(b, k0).data

    @jax.jit
    def separate(b: toy.ModesOnlyBasis, positions, k0):
        counts["separate"] += 1
        full = SphericalWaveBasis(b.modes, positions)  # re-attach inside
        return toy.toy_coupling(full, k0).data

    for _ in range(3):
        pos = jnp.asarray(rng.normal(size=(2, 3)))
        in_basis(SphericalWaveBasis(HashableArray(arr), pos), k0)
        separate(toy.ModesOnlyBasis(HashableArray(arr)), pos, k0)
    table(["option", "traces for 3 position changes"], list(counts.items()))


# --------------------------------------------------------------------------- F
def gradients():
    print("## F. Gradients through positions and k0\n")
    rng = np.random.default_rng(4)
    pos0 = jnp.asarray(rng.normal(size=(2, 3)) * 2)
    k00 = jnp.linspace(1.0, 2.0, 4)

    def loss(pos, k0):
        return jnp.sum(jnp.abs(toy.cluster_tmatrix(2, pos, k0).data) ** 2)

    gp, gk = jax.jit(jax.grad(loss, argnums=(0, 1)))(pos0, k00)
    h = 1e-6
    e = jnp.zeros_like(pos0).at[0, 2].set(h)
    fd_p = (loss(pos0 + e, k00) - loss(pos0 - e, k00)) / (2 * h)
    ek = jnp.zeros_like(k00).at[1].set(h)
    fd_k = (loss(pos0, k00 + ek) - loss(pos0, k00 - ek)) / (2 * h)
    table(
        ["quantity", "autodiff", "central FD (h=1e-6)"],
        [
            ("d/d pos[0, z]", f"{gp[0, 2]:.10e}", f"{fd_p:.10e}"),
            ("d/d k0[1]", f"{gk[1]:.10e}", f"{fd_k:.10e}"),
        ],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    print(
        f"JAX {jax.__version__}, equinox {eqx.__version__}, backend "
        f"{jax.default_backend()}, {platform.processor() or platform.machine()}, "
        f"python {platform.python_version()}\n"
    )
    trace_counts()
    retrace_cost([1, 2, 4] if args.quick else [1, 2, 4, 6, 8, 10])
    ns = [100, 1_000, 10_000] if args.quick else [100, 1_000, 10_000, 100_000]
    hashing(ns)
    dispatch(ns)
    positions_options()
    gradients()


if __name__ == "__main__":
    main()
