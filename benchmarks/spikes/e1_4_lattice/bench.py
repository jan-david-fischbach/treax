"""Spike E1.4: time and compiled memory of the truncation strategies (harness cases).

Run (writes docs/benchmarks/e1.4.md):

    uv run python benchmarks/spikes/e1_4_lattice/bench.py \
        --out benchmarks/results/e1.4.json --report docs/benchmarks/e1.4.md

``recsumcw2d`` is pure JAX (Gamma(1, z) = exp(-z)); its timings are real. For
``realsumcw2d`` the timing uses ``esum.intkambe_surrogate`` (pure JAX, same shapes)
instead of the ~130 us/eval treams callback, so the numbers show the cost of the
truncation strategy, not of the special function.
The treams column is the full treams call.
"""

import argparse
import shlex
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import treams.lattice as tl

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent))
import esum  # noqa: E402

import run  # noqa: E402
from run import Case  # noqa: E402

A = np.array([[1.0, 0.0], [0.3, 1.1]])
R = np.zeros(2)
KPAR = np.array([0.4, -0.2])
KRANGES = {"0.3-3": (0.3, 3.0), "0.3-30": (0.3, 30.0)}
TREAMS = {"real": tl.realsumcw2d, "rec": tl.recsumcw2d}


def _k(K, krange):
    return np.geomspace(*KRANGES[krange], K)


def make_case(kind, strategy):
    def make(K, lmax, krange):
        k = _k(K, krange)
        if strategy == "b":
            n = esum.prepass_shells(kind, lmax, k, KPAR, A, R)
            return (n, lmax, k, KPAR)
        return (lmax, k, KPAR)

    if strategy == "a":

        def fn(lmax, k, kpar):
            return esum.sum_cube(kind, lmax, k, kpar, A, R)

        static = (0,)
    elif strategy == "b":

        def fn(n, lmax, k, kpar):
            return esum.sum_cube(kind, lmax, k, kpar, A, R, n)

        static = (0, 1)
    else:

        def fn(lmax, k, kpar):
            return esum.sum_while(kind, lmax, k, kpar, A, R)[0]

        static = (0,)

    def treams_fn(*args):
        lmax, k, kpar = args[-3:]
        ls = np.arange(-lmax, lmax + 1)
        return TREAMS[kind](ls[None, :], np.asarray(k)[:, None], kpar, A, R, 0)

    return Case(
        name=f"spike.{kind}sumcw2d.{strategy}",
        make_inputs=make,
        treax_fn=fn,
        treams_fn=treams_fn if strategy == "a" else None,
        grid=dict(K=[1, 100], lmax=[10], krange=list(KRANGES)),
        static_argnums=static,
        evals=lambda K, lmax, krange: K * (2 * lmax + 1),
    )


CASES = [make_case(kind, s) for kind in ["rec", "real"] for s in "abc"]


def prepass_table():
    """Shell counts chosen by (b) and reached by (c), and the pre-pass host cost."""
    lines = [
        "| sum | k range | K | N (a) | N (b, pre-pass) | pre-pass [ms] | shells (c) |",
        "|---|---|---|---|---|---|---|",
    ]
    for kind in ["rec", "real"]:
        for kr in KRANGES:
            for K in [1, 100]:
                k = _k(K, kr)
                t = time.perf_counter()
                n = esum.prepass_shells(kind, 10, k, KPAR, A, R)
                dt = (time.perf_counter() - t) * 1e3
                _, ns = jax.jit(
                    lambda k, kind=kind: esum.sum_while(
                        kind, 10, k, jnp.asarray(KPAR), A, R
                    )
                )(jnp.asarray(k))
                lines.append(
                    f"| {kind} | {kr} | {K} | 19 | {n} | {dt:.2f} | {int(ns) - 1} |"
                )
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out")
    p.add_argument("--report")
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--filter", default="")
    args = p.parse_args(argv)
    esum.use_surrogate(True)
    records = []
    for case in CASES:
        if args.filter in case.name:
            records += run.run_case(
                case, case.points(), repeat=args.repeat, min_time=0.0
            )
    print(run.format_table(records))
    table = prepass_table()
    print(table)
    meta = run.metadata()
    if args.out:
        import json

        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(
            json.dumps(dict(meta=meta, records=records), indent=1)
        )
    if args.report:
        cmd = shlex.join(
            [
                "uv",
                "run",
                "python",
                "benchmarks/spikes/e1_4_lattice/bench.py",
                *sys.argv[1:],
            ]
        )
        text = run.format_report(
            meta, records, "[1.4] Spike: lattice-sum truncation", cmd
        )
        Path(args.report).write_text(text + "\n## Shell counts\n\n" + table + "\n")


if __name__ == "__main__":
    main()
