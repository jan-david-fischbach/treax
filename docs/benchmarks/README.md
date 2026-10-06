# Benchmark reports

## Convention

One reference file per issue that produces benchmark numbers (kernel tasks, spikes,
benchmark issues), named after the issue id from its title: issue `[0.4]` →
`docs/benchmarks/0.4.md`, spike `[3.7]` → `docs/benchmarks/3.7.md`. Generate it with
the harness so that hardware, JAX/treams versions and the exact command are recorded:

```bash
uv run python benchmarks/run.py --quick --filter <case> \
    --out benchmarks/results/<id>.json --report docs/benchmarks/<id>.md \
    --title "[<id>] <short description>"
```

Add free-text notes (conclusions, caveats) below the generated table, paste the table
into the PR description, and commit the `.md` (the JSON in `benchmarks/results/` is
git-ignored; attach it to the PR if a later comparison needs it). Running again with
the same `--report` (other cases, other hardware) appends a new dated section below the
existing ones and keeps the header. `--filter` can be repeated: a case runs if any of
the substrings matches (`--filter special.erfc --filter special.wofz`).

GPU benchmarks run locally (there is no GPU CI runner). On a machine with a CUDA GPU:

```bash
uv sync --extra bench --extra cuda
uv run python benchmarks/run.py --quick --filter <case> --report docs/benchmarks/<id>.md
```

## Harness (`benchmarks/run.py`)

A case lives in `benchmarks/bench_<module>.py`, in a module-level list `CASES`:

```python
import numpy as np
from run import Case


def make(k, n, lmax):  # one grid point, as keyword arguments
    rng = np.random.default_rng(0)
    return (lmax, rng.random((k, n)) + 0.1)  # positional inputs of treax_fn


CASES = [
    Case(
        name="special.spherical_jn_table",
        make_inputs=make,
        treax_fn=special.spherical_jn_table,  # jitted by the runner
        treams_fn=treams_spherical_jn_table,  # optional baseline, same inputs
        grid=dict(k=[1, 64, 1024], n=[100, 10_000, 1_000_000], lmax=[5, 20, 50]),
        quick_grid=dict(k=[1, 64], n=[100], lmax=[5, 20]),  # default: first values
        static_argnums=(0,),  # lmax fixes shapes -> static
        evals=lambda k, n, lmax: k * n * (lmax + 1),  # default: output elements
        skip=lambda k, n, lmax: k * n * (lmax + 1) > 1e9,  # drop points (memory)
        treams_max_evals=10**7,  # no baseline above this (treams is slow)
    ),
]
```

The runner benchmarks the cartesian product of `grid` (first axis varies slowest). Per
grid point it records:

| field | meaning |
|---|---|
| `compile_s` | `jit(...).lower(...).compile()` wall time (trace + XLA compile) |
| `treax_s`, `treax_median_s` | best / median steady-state run time of the compiled executable |
| `treams_s` | best run time of `treams_fn` (None if absent or treams not installed) |
| `evals`, `throughput` | `evals(**params)` and evaluations per second |
| `compiled_bytes` | argument + output + temp bytes from XLA's memory analysis (all backends) |
| `peak_bytes` | `jax.devices()[0].memory_stats()["peak_bytes_in_use"]`; None on CPU; process-wide, monotone |

Useful flags:

```bash
uv run python benchmarks/run.py --quick                   # quick grids, all cases
uv run python benchmarks/run.py --filter spherical_jn \
    --grid k=1,64,1024 n=1e2,1e4,1e6 lmax=5,20,50       # override grid axes
uv run python benchmarks/run.py --no-treams --repeat 10 --min-time 0.5
uv run python benchmarks/run.py --compare old.json new.json \
    --threshold 1.10 --fail-on-regression               # regression table
```

A grid point that raises (for example out of memory) is reported on stderr and
skipped; the sweep continues. `--grid` values accept `1e4` (parsed as int); axes a case does not declare are ignored.
`--compare` matches records by (case, params, backend) and flags run-time ratios
new/old above `--threshold` as regressions (below `1/threshold` as improvements); with
`--fail-on-regression` it exits with status 1.

## Comparing implementations (`benchmarks/compare_treams_rs.py`)

`compare_treams_rs.py` times treax against [treams-rs](https://github.com/yaugenst/treams-rs),
the Rust port of treams, on kernels and complete workflows (sphere spectra, clusters,
field maps, periodic arrays, gradients). treams-rs is not a dependency; add it for the
run:

```bash
uv run --with treams-rs python benchmarks/compare_treams_rs.py --cpus 0-7 \
    --out benchmarks/results/treams_rs.json --md table.md [--filter cluster]
```

treax on the GPU against earlier treams-rs CPU numbers (treams-rs is not rerun; the GPU
results are checked against treax on the CPU, which that run checked against treams-rs):

```bash
uv sync --extra bench --extra cuda
CUDA_VISIBLE_DEVICES=0 uv run python benchmarks/compare_treams_rs.py --platform cuda \
    --reuse benchmarks/results/treams_rs.json --out benchmarks/results/treams_rs_gpu.json
```

The rules, adopted from the treams-rs benchmark methodology, hold for every
comparison between two implementations:

- **Agreement first.** Both sides compute the same quantity from identical inputs,
  and the report shows their relative difference next to the times.
- **Isolated processes.** Each (case, library) runs in a fresh process, so the idle
  thread pool or memory of one library never affects the other.
- **Matched threads.** Both run on the same CPU set (`taskset -c`, also sets
  `TREAMS_RS_NUM_THREADS`); XLA uses the CPUs of the affinity mask.
- **Compile time is reported.** treax runs as one `jax.jit` program: "first" is the
  first call (trace, compile, run), "warm" the median of the later calls.
- **Every result counts.** Slower cases stay in the report.

## Bootstrap baseline (2026-09-26)

CPU (local workstation), JAX 0.10.1, treams 0.4.7:

| case | size | backend | compile [s] | treax [s] | treams [s] | speedup |
|---|---|---|---|---|---|---|
| special.car2sph | 1000 | cpu | 0.10 | 1.204e-04 | 2.200e-04 | 1.83x |
| special.car2sph | 1000000 | cpu | 0.10 | 1.996e-02 | 2.082e-01 | 10.43x |
