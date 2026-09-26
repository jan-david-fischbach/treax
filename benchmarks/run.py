"""Benchmark runner.

Discovers `bench_*.py` modules in this directory. Each module defines `CASES`, a list
of `Case` objects. Every case is timed for treax (compile time and steady-state run
time, measured with `block_until_ready`) and, when available, for the treams baseline.

Usage:
    uv run python benchmarks/run.py [--quick] [--filter SUBSTR] [--out results/x.json]

Results: JSON (machine readable, one record per case/size/backend) and a markdown
table on stdout. Commit notable results to docs/benchmarks/ in the relevant PR.
"""

from __future__ import annotations

import argparse
import importlib
import json
import platform
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import jax

import treax  # noqa: F401  (x64)

HERE = Path(__file__).resolve().parent


@dataclass
class Case:
    """A benchmark case.

    Attributes:
        name: Case name, e.g. "special.spherical_hankel1_table".
        make_inputs: size -> tuple of inputs (host NumPy arrays).
        treax_fn: Function under test (jitted by the runner).
        treams_fn: Optional baseline taking the same inputs (NumPy).
        sizes: Problem sizes for the full run; quick_sizes for --quick.
        static_argnums: Passed to jax.jit.
    """

    name: str
    make_inputs: Callable[[Any], tuple]
    treax_fn: Callable
    treams_fn: Callable | None = None
    sizes: list = field(default_factory=lambda: [1_000, 100_000])
    quick_sizes: list = field(default_factory=lambda: [1_000])
    static_argnums: tuple = ()


def _timeit(fn, repeat=5):
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        jax.block_until_ready(fn())
        best = min(best, time.perf_counter() - t0)
    return best


def run_case(case: Case, sizes) -> list[dict]:
    recs = []
    jitted = jax.jit(case.treax_fn, static_argnums=case.static_argnums)
    for size in sizes:
        inputs = case.make_inputs(size)
        dev_inputs = [
            x if i in case.static_argnums else jax.device_put(x)
            for i, x in enumerate(inputs)
        ]
        t0 = time.perf_counter()
        jax.block_until_ready(jitted(*dev_inputs))
        compile_s = time.perf_counter() - t0
        run_s = _timeit(lambda d=dev_inputs: jitted(*d))
        rec = dict(
            case=case.name,
            size=str(size),
            backend=jax.default_backend(),
            compile_s=compile_s,
            treax_s=run_s,
            treams_s=None,
        )
        if case.treams_fn is not None:
            try:
                rec["treams_s"] = _timeit(lambda i=inputs: case.treams_fn(*i), repeat=3)
            except ImportError:
                pass
        recs.append(rec)
    return recs


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--filter", default="")
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)

    sys.path.insert(0, str(HERE))
    records = []
    for mod_path in sorted(HERE.glob("bench_*.py")):
        mod = importlib.import_module(mod_path.stem)
        for case in mod.CASES:
            if args.filter in case.name:
                sizes = case.quick_sizes if args.quick else case.sizes
                records += run_case(case, sizes)

    meta = dict(
        jax=jax.__version__,
        devices=[str(d) for d in jax.devices()],
        python=platform.python_version(),
        machine=platform.machine(),
    )
    print("| case | size | backend | compile [s] | treax [s] | treams [s] | speedup |")
    print("|---|---|---|---|---|---|---|")
    for r in records:
        ts = r["treams_s"]
        sp = f"{ts / r['treax_s']:.2f}x" if ts else "-"
        tss = f"{ts:.3e}" if ts else "-"
        print(
            f"| {r['case']} | {r['size']} | {r['backend']} | {r['compile_s']:.2f} | "
            f"{r['treax_s']:.3e} | {tss} | {sp} |"
        )
    if args.out:
        Path(args.out).write_text(
            json.dumps(dict(meta=meta, records=records), indent=1)
        )


if __name__ == "__main__":
    main()
