"""Pivot bench.py JSON results into markdown tables (one row per grid point).

uv run python benchmarks/spikes/e1_1_eval/report.py cpu.json [gpu.json ...]
"""

import json
import sys

STRATS = ["a_loop", "b_table", "c_callback", "d_xsf"]


def _s(x):
    return "-" if x is None else f"{x:.2e}"


def pivot(meta, recs):
    rows = {}
    for r in recs:
        fn, strat = r["case"].split(".")[2:4]
        p = r["params"]
        key = (fn, p["k"], p["n"], p["lmax"])
        row = rows.setdefault(key, {})
        row[strat] = r
    out = [
        f"### {meta['backend']}: {', '.join(meta['devices'])} ({meta.get('cpu', '')}), "
        f"jax {meta['jax']}, measured {meta['date']}\n",
        "Run time [s] (best of >= 3); compile [s] in parentheses; treams = "
        "`treams.special.*(arange(lmax+1), z[..., None])`.\n",
        "| function | K | N | lmax | evals | (a) loop | (b) table | (c) callback | "
        "(d) xsf | treams | (b) evals/s |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for key in sorted(rows):
        fn, k, n, lmax = key
        row = rows[key]
        cells = []
        for s in STRATS:
            r = row.get(s)
            cells.append(
                "-" if r is None else f"{_s(r['treax_s'])} ({r['compile_s']:.2f})"
            )
        b = row.get("b_table", {})
        evals = k * n * (lmax + 1)
        out.append(
            f"| {fn} | {k} | {n} | {lmax} | {evals:.1e} | "
            + " | ".join(cells)
            + f" | {_s(b.get('treams_s'))} | {_s(b.get('throughput'))} |"
        )
    return "\n".join(out)


def main(paths):
    for p in paths:
        d = json.loads(open(p).read())
        print(pivot(d["meta"], d["records"]))
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
