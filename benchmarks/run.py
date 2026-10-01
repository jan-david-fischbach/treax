"""Benchmark runner.

Discovers `bench_*.py` modules in this directory. Each module defines `CASES`, a list
of `Case` objects. Every case is expanded over its parameter grid (the cartesian
product of `Case.grid`), and every grid point is timed for treax and, when available,
for the treams baseline.

Per grid point the runner records:

- `compile_s`: wall time of `jax.jit(...).lower(...).compile()` (tracing + XLA
  compilation), measured separately from the run time;
- `treax_s`: best steady-state run time of the compiled executable
  (`block_until_ready`); `treax_median_s` is the median;
- `treams_s`: best run time of the treams baseline (None if treams is missing);
- `evals` and `throughput` (evaluations/s, see `Case.evals`);
- `compiled_bytes`: argument + output + temp bytes from XLA's compiled memory analysis
  (available on every backend);
- `peak_bytes`: `jax.devices()[0].memory_stats()["peak_bytes_in_use"]` after the case,
  None where the backend does not report it (CPU). This counter is process-wide and
  monotone, so on GPU it is an upper bound for the grid point.

Usage:
    uv run python benchmarks/run.py [--quick] [--filter SUBSTR ...] [--grid n=100,1e4]
        [--out results/x.json] [--report docs/benchmarks/<id>.md] [--no-treams]
    uv run python benchmarks/run.py --compare old.json new.json
        [--threshold 1.10] [--fail-on-regression]

Defining a case (in `benchmarks/bench_<module>.py`):

    def make(k, n, lmax):                   # grid parameters as keyword arguments
        return (lmax, rng.random((k, n)))   # positional inputs, host NumPy
    CASES = [Case(
        name="special.foo_table",
        make_inputs=make,
        treax_fn=foo_table,                 # jitted by the runner
        treams_fn=treams_foo_table,         # optional, same inputs, NumPy
        grid=dict(k=[1, 64, 1024], n=[100, 10_000, 1_000_000], lmax=[5, 20, 50]),
        quick_grid=dict(k=[1], n=[100], lmax=[5]),
        static_argnums=(0,),                # lmax fixes shapes
        evals=lambda k, n, lmax: k * n * (lmax + 1),
    )]

Reference results for an issue go in `docs/benchmarks/<issue id>.md` (see
docs/benchmarks/README.md); `--report` writes that file.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import itertools
import json
import platform
import shlex
import statistics
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import jax
import numpy as np

import treax  # noqa: F401  (x64)

HERE = Path(__file__).resolve().parent


@dataclass
class Case:
    """A benchmark case.

    Attributes:
        name: Case name, e.g. "special.spherical_hankel1_table". `--filter` matches it.
        make_inputs: Called with one grid point as keyword arguments
            (`make_inputs(**params)`); returns the tuple of positional inputs for
            `treax_fn` (host NumPy arrays or static Python values).
        treax_fn: Function under test (jitted by the runner).
        treams_fn: Optional baseline taking the same inputs (NumPy). Skipped if it
            raises ImportError (treams not installed).
        grid: Full-run parameter grid, `{param: [values]}`; the runner benchmarks the
            cartesian product, in insertion order.
        quick_grid: Grid for `--quick`. Defaults to the first value of every axis.
        static_argnums: Passed to jax.jit; those inputs are not device-put.
        evals: `evals(**params) -> int`, the number of "evaluations" per call, used
            for throughput. Defaults to the total number of elements of the treax
            output (all leaves).
        skip: `skip(**params) -> bool`; grid points where it returns True are not
            run (e.g. to drop combinations that do not fit in memory).
        treams_max_evals: Skip the treams baseline for points with more `evals`
            than this (the baseline can be orders of magnitude slower).
    """

    name: str
    make_inputs: Callable[..., tuple]
    treax_fn: Callable
    treams_fn: Callable | None = None
    grid: dict[str, list] = field(default_factory=lambda: {"n": [1_000, 100_000]})
    quick_grid: dict[str, list] | None = None
    static_argnums: tuple = ()
    evals: Callable[..., int] | None = None
    skip: Callable[..., bool] | None = None
    treams_max_evals: int | None = None

    def points(self, quick: bool = False, override: Mapping[str, list] | None = None):
        """Grid points (list of dicts) for a full or `--quick` run.

        `override` replaces the values of axes the case declares; unknown axes are
        ignored so one `--grid` flag can be applied to many cases.
        """
        if quick:
            grid = self.quick_grid or {k: v[:1] for k, v in self.grid.items()}
        else:
            grid = self.grid
        grid = dict(grid)
        for k, v in (override or {}).items():
            if k in self.grid:
                grid[k] = list(v)
        points = expand_grid(grid)
        if self.skip is not None:
            points = [p for p in points if not self.skip(**p)]
        return points


# --------------------------------------------------------------------------- helpers


def expand_grid(grid: Mapping[str, Sequence]) -> list[dict]:
    """Cartesian product of a `{name: values}` grid, first axis varying slowest."""
    keys = list(grid)
    return [
        dict(zip(keys, vals, strict=True)) for vals in itertools.product(*grid.values())
    ]


def params_str(params: Mapping[str, Any]) -> str:
    """Stable string key of a grid point, e.g. `k=1,n=100`."""
    return ",".join(f"{k}={v}" for k, v in params.items())


def parse_value(s: str):
    """Parse a CLI grid value: int (also `1e4`), float, or string."""
    try:
        return int(s)
    except ValueError:
        pass
    try:
        f = float(s)
    except ValueError:
        return s
    return int(f) if f.is_integer() else f


def parse_grid_args(items: Sequence[str]) -> dict[str, list]:
    """Parse `["n=100,1e4", "lmax=5"]` into `{"n": [100, 10000], "lmax": [5]}`."""
    out = {}
    for item in items:
        name, _, vals = item.partition("=")
        if not name or not vals:
            raise ValueError(f"bad --grid item {item!r}, expected NAME=v1,v2,...")
        out[name.strip()] = [parse_value(v.strip()) for v in vals.split(",")]
    return out


def _timeit(fn, repeat=5, min_time=0.0):
    """Best and median wall time over at least `repeat` calls (and `min_time` s)."""
    times = []
    t_start = time.perf_counter()
    while len(times) < repeat or time.perf_counter() - t_start < min_time:
        t0 = time.perf_counter()
        jax.block_until_ready(fn())
        times.append(time.perf_counter() - t0)
        if len(times) >= 1000:
            break
    return min(times), statistics.median(times)


def _peak_bytes():
    try:
        stats = jax.devices()[0].memory_stats()
    except Exception:  # noqa: BLE001  (backend-specific failures)
        return None
    if not stats:
        return None
    return stats.get("peak_bytes_in_use")


def _compiled_bytes(compiled):
    try:
        m = compiled.memory_analysis()
        return int(
            m.argument_size_in_bytes + m.output_size_in_bytes + m.temp_size_in_bytes
        )
    except Exception:  # noqa: BLE001
        return None


def _num_elements(tree) -> int:
    return sum(int(np.size(x)) for x in jax.tree_util.tree_leaves(tree))


# ---------------------------------------------------------------------------- runner


def run_point(case: Case, params: dict, repeat=5, min_time=0.0, treams=True) -> dict:
    """Benchmark one grid point of `case`; returns a JSON-serialisable record."""
    inputs = case.make_inputs(**params)
    static = set(case.static_argnums)
    dev_inputs = [x if i in static else jax.device_put(x) for i, x in enumerate(inputs)]
    dyn_inputs = [x for i, x in enumerate(dev_inputs) if i not in static]
    jitted = jax.jit(case.treax_fn, static_argnums=case.static_argnums)

    t0 = time.perf_counter()
    compiled = jitted.lower(*dev_inputs).compile()
    compile_s = time.perf_counter() - t0

    out = jax.block_until_ready(compiled(*dyn_inputs))  # warm-up
    run_s, run_med = _timeit(lambda: compiled(*dyn_inputs), repeat, min_time)
    evals = case.evals(**params) if case.evals else _num_elements(out)
    del out

    rec = dict(
        case=case.name,
        params=params,
        size=params_str(params),
        backend=jax.default_backend(),
        compile_s=compile_s,
        treax_s=run_s,
        treax_median_s=run_med,
        evals=int(evals),
        throughput=evals / run_s if run_s > 0 else None,
        compiled_bytes=_compiled_bytes(compiled),
        peak_bytes=_peak_bytes(),
        treams_s=None,
    )
    too_big = case.treams_max_evals is not None and evals > case.treams_max_evals
    if treams and case.treams_fn is not None and not too_big:
        try:
            rec["treams_s"], _ = _timeit(
                lambda: case.treams_fn(*inputs), max(1, min(repeat, 3)), min_time
            )
        except ImportError:
            pass
    return rec


def run_case(case: Case, points, **kw) -> list[dict]:
    """Benchmark all grid `points` of `case`."""
    recs = []
    for params in points:
        try:
            rec = run_point(case, params, **kw)
        except Exception as e:  # noqa: BLE001  (e.g. OOM: keep sweeping)
            msg = f"{type(e).__name__}: {e}".splitlines()[0][:200]
            print(f"  {case.name} [{params_str(params)}] FAILED {msg}", file=sys.stderr)
            continue
        print(f"  {case.name} [{rec['size']}] {rec['treax_s']:.3e} s", file=sys.stderr)
        recs.append(rec)
    return recs


def load_cases(pattern: str = "bench_*.py") -> list[Case]:
    """Import all `bench_*.py` modules next to this file and collect their CASES."""
    # bench modules do `from run import Case`; make that resolve to this module
    sys.modules.setdefault("run", sys.modules[__name__])
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    cases = []
    for mod_path in sorted(HERE.glob(pattern)):
        cases += importlib.import_module(mod_path.stem).CASES
    return cases


# --------------------------------------------------------------------------- reports


def _fmt_s(x):
    return f"{x:.3e}" if x is not None else "-"


def _fmt_bytes(x):
    if x is None:
        return "-"
    for unit in ("B", "KiB", "MiB", "GiB"):
        if abs(x) < 1024 or unit == "GiB":
            return f"{x:.0f} {unit}" if unit == "B" else f"{x:.1f} {unit}"
        x /= 1024


def _fmt_rate(x):
    if x is None:
        return "-"
    return f"{x:.2e}"


def format_table(records: Sequence[dict]) -> str:
    """Markdown table of benchmark records."""
    lines = [
        "| case | params | backend | compile [s] | treax [s] | treams [s] | speedup "
        "| evals/s | compiled mem | peak mem |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in records:
        ts = r.get("treams_s")
        sp = f"{ts / r['treax_s']:.2f}x" if ts else "-"
        lines.append(
            f"| {r['case']} | {r['size']} | {r['backend']} | {r['compile_s']:.2f} | "
            f"{_fmt_s(r['treax_s'])} | {_fmt_s(ts)} | {sp} | "
            f"{_fmt_rate(r.get('throughput'))} | "
            f"{_fmt_bytes(r.get('compiled_bytes'))} | "
            f"{_fmt_bytes(r.get('peak_bytes'))} |"
        )
    return "\n".join(lines)


def _key(r):
    return (r["case"], r["size"], r["backend"])


def compare_records(old: Sequence[dict], new: Sequence[dict], threshold: float = 1.10):
    """Match records by (case, params, backend) and compute new/old run-time ratios.

    Returns a list of rows `dict(case, size, backend, old_s, new_s, ratio,
    compile_ratio, status)` where status is "regression" if ratio > threshold,
    "improvement" if ratio < 1/threshold, "ok" otherwise, and "new"/"removed" for
    unmatched records.
    """
    old_by = {_key(r): r for r in old}
    new_by = {_key(r): r for r in new}
    rows = []
    for key in list(old_by) + [k for k in new_by if k not in old_by]:
        o, n = old_by.get(key), new_by.get(key)
        row = dict(
            case=key[0],
            size=key[1],
            backend=key[2],
            old_s=o["treax_s"] if o else None,
            new_s=n["treax_s"] if n else None,
            ratio=None,
            compile_ratio=None,
        )
        if o is None:
            row["status"] = "new"
        elif n is None:
            row["status"] = "removed"
        else:
            row["ratio"] = n["treax_s"] / o["treax_s"]
            if o.get("compile_s") and n.get("compile_s") is not None:
                row["compile_ratio"] = n["compile_s"] / o["compile_s"]
            if row["ratio"] > threshold:
                row["status"] = "regression"
            elif row["ratio"] < 1 / threshold:
                row["status"] = "improvement"
            else:
                row["status"] = "ok"
        rows.append(row)
    return rows


def format_compare(rows: Sequence[dict], threshold: float) -> str:
    """Markdown regression table for `compare_records` rows."""

    def ratio(x):
        return f"{x:.2f}x" if x is not None else "-"

    marks = {"regression": "**REGRESSION**", "improvement": "improvement"}
    lines = [
        f"Run-time ratio new/old; regression if > {threshold:.2f}x.",
        "",
        "| case | params | backend | old [s] | new [s] | ratio | compile ratio | "
        "status |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['case']} | {r['size']} | {r['backend']} | {_fmt_s(r['old_s'])} | "
            f"{_fmt_s(r['new_s'])} | {ratio(r['ratio'])} | "
            f"{ratio(r['compile_ratio'])} | {marks.get(r['status'], r['status'])} |"
        )
    n_reg = sum(r["status"] == "regression" for r in rows)
    lines += ["", f"{n_reg} regression(s) in {len(rows)} row(s)."]
    return "\n".join(lines)


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def metadata() -> dict:
    """Environment metadata stored with every result file."""
    meta = dict(
        date=time.strftime("%Y-%m-%d %H:%M:%S %z"),
        jax=jax.__version__,
        backend=jax.default_backend(),
        devices=[str(d) for d in jax.devices()],
        python=platform.python_version(),
        machine=platform.machine(),
        cpu=_cpu_model(),
    )
    try:
        meta["treams"] = importlib.metadata.version("treams")
    except importlib.metadata.PackageNotFoundError:
        meta["treams"] = None
    return meta


def format_section(meta: dict, records: Sequence[dict], cmd: str) -> str:
    """One run of the report: environment, command and the result table."""
    env = ", ".join(
        f"{k} {meta[k]}"
        for k in ("jax", "treams", "python", "machine", "cpu")
        if meta.get(k)
    )
    return (
        f"## {meta['date']}, {', '.join(meta['devices'])}\n\n"
        f"- environment: {env}\n"
        f"- command: `{cmd}`\n\n"
        f"{format_table(records)}\n"
    )


def format_report(meta: dict, records: Sequence[dict], title: str, cmd: str) -> str:
    """New markdown report (docs/benchmarks/<issue id>.md) with one section."""
    return f"# {title}\n\n{format_section(meta, records, cmd)}"


def write_report(path, meta: dict, records: Sequence[dict], title: str, cmd: str):
    """Write a new report, or append a section if ``path`` exists (keeps the header)."""
    path = Path(path)
    if path.exists():
        old = path.read_text().rstrip("\n")
        path.write_text(f"{old}\n\n{format_section(meta, records, cmd)}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(format_report(meta, records, title, cmd))


def selected(name: str, filters: Sequence[str]) -> bool:
    """Whether a case runs: no filter, or any filter is a substring of its name."""
    return not filters or any(f in name for f in filters)


# ------------------------------------------------------------------------------- CLI


def main(argv=None) -> int:
    """CLI entry point; returns the process exit code."""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--quick", action="store_true", help="use each case's quick_grid")
    p.add_argument(
        "--filter",
        action="append",
        default=[],
        help="substring of case names to run (repeatable: a case runs if any matches)",
    )
    p.add_argument(
        "--grid",
        nargs="+",
        default=[],
        metavar="NAME=V1,V2",
        help="override grid axes, e.g. --grid k=1,64 n=1e2,1e4",
    )
    p.add_argument("--repeat", type=int, default=5, help="min timed calls per point")
    p.add_argument(
        "--min-time", type=float, default=0.05, help="min timed seconds per point"
    )
    p.add_argument("--no-treams", action="store_true", help="skip treams baseline")
    p.add_argument("--out", default=None, help="write JSON results here")
    p.add_argument(
        "--report",
        default=None,
        help="write a markdown report here (an existing report gets a new section)",
    )
    p.add_argument("--title", default=None, help="title for --report")
    p.add_argument(
        "--compare",
        nargs=2,
        metavar=("OLD", "NEW"),
        help="compare two JSON result files instead of running",
    )
    p.add_argument("--threshold", type=float, default=1.10, help="regression ratio")
    p.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="exit with status 1 if --compare finds a regression",
    )
    args = p.parse_args(argv)

    if args.compare:
        old, new = (json.loads(Path(f).read_text())["records"] for f in args.compare)
        rows = compare_records(old, new, args.threshold)
        print(format_compare(rows, args.threshold))
        regressed = any(r["status"] == "regression" for r in rows)
        return 1 if (regressed and args.fail_on_regression) else 0

    override = parse_grid_args(args.grid)
    records = []
    for case in load_cases():
        if selected(case.name, args.filter):
            records += run_case(
                case,
                case.points(args.quick, override),
                repeat=args.repeat,
                min_time=args.min_time,
                treams=not args.no_treams,
            )

    meta = metadata()
    print(format_table(records))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(
            json.dumps(dict(meta=meta, records=records), indent=1)
        )
    if args.report:
        cmd = shlex.join(
            ["python", "benchmarks/run.py", *(sys.argv[1:] if argv is None else argv)]
        )
        title = args.title or f"Benchmarks: {Path(args.report).stem}"
        write_report(args.report, meta, records, title, cmd)
    return 0


if __name__ == "__main__":
    sys.exit(main())
