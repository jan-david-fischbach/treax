"""Spike E1.1 benchmark: strategies (a)-(d) on the harness of benchmarks/run.py.

Run from the repository root:

    uv run python benchmarks/spikes/e1_1_eval/bench.py [--filter table] [--no-treams] \
        [--out results.json] [--repeat 3]

Output shape (K, N, lmax+1) complex128. `evals` = K * N * (lmax+1). Skipped points
(memory/time; the output alone is 16 B * evals): table (b) above 6e7 evals, loop (a),
callback (c) and xsf (d) above 1e7 evals.
"""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))  # benchmarks/ (run.py)

import numpy as np  # noqa: E402
import strategies as s  # noqa: E402
import xsf_strategy as xs  # noqa: E402

import run  # noqa: E402

GRID = dict(k=[1, 64, 1024], n=[100, 10_000, 1_000_000], lmax=[5, 20, 50])


def make(k, n, lmax):
    rng = np.random.default_rng(0)
    z = rng.uniform(0.1, 30, (k, n)) + 1j * rng.uniform(-2, 2, (k, n))
    return (lmax, z)


def _evals(k, n, lmax):
    return k * n * (lmax + 1)


def _skip(cap):
    return lambda k, n, lmax: _evals(k, n, lmax) > cap


def _treams_sph(lmax, z):
    import treams.special as ts

    return ts.spherical_hankel1(np.arange(lmax + 1), z[..., None])


def _treams_cyl(lmax, z):
    import treams.special as ts

    return ts.hankel1(np.arange(lmax + 1), z[..., None])


def cases():
    out = []
    for fn_name, strat, treams_fn in [
        ("spherical_hankel1", s, _treams_sph),
        ("hankel1", s, _treams_cyl),
    ]:
        table = [
            ("b_table", getattr(strat, f"{fn_name}_table"), 6e7, treams_fn),
            ("a_loop", getattr(strat, f"{fn_name}_loop"), 1e7, None),
            ("c_callback", getattr(strat, f"{fn_name}_callback"), 1e7, None),
        ]
        if xs.available():
            table.append(("d_xsf", getattr(xs, f"{fn_name}_xsf"), 1e7, None))
        for label, f, cap, tf in table:
            out.append(
                run.Case(
                    name=f"e1.1.{fn_name}.{label}",
                    make_inputs=make,
                    treax_fn=f,
                    treams_fn=tf,
                    grid=GRID,
                    static_argnums=(0,),
                    evals=_evals,
                    skip=_skip(cap),
                    treams_max_evals=10**7,
                )
            )
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--filter", default="")
    p.add_argument("--no-treams", action="store_true")
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--min-time", type=float, default=0.0)
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    recs = []
    for c in cases():
        if a.filter in c.name:
            recs += run.run_case(
                c,
                c.points(),
                repeat=a.repeat,
                min_time=a.min_time,
                treams=not a.no_treams,
            )
            if a.out:  # write incrementally so partial sweeps survive
                Path(a.out).write_text(
                    json.dumps(dict(meta=run.metadata(), records=recs), indent=1)
                )
    print(run.format_table(recs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
