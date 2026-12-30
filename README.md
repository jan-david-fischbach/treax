# treax

[![CI](https://github.com/jan-david-fischbach/treax/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/jan-david-fischbach/treax/actions/workflows/ci.yml)

**treax** is a port of [treams](https://github.com/tfp-photonics/treams) (T-matrix
based electromagnetic scattering) from Cython to [JAX](https://github.com/jax-ml/jax).

Goals:

- **Accelerators**: special functions, vector waves and lattice sums run vectorised on
  CPU and GPU (XLA).
- **Wavenumber batching**: the wavenumber `k` is a low-level leading batch axis `K`.
  One `TMatrix` holds a whole spectrum (`k0.shape == (K,)`, data `(K, N, N)`), which
  gives dispersive materials for free.
- **Autodiff**: gradients with respect to frequency, positions, radii and material
  parameters (`jax.grad`, custom JVPs for the special functions).
- **treams-compatible API**: treams is the reference oracle for every kernel
  (float64/complex128, matching to about 1e-12 where treams itself is accurate).

> Status: **alpha**: the treams API is ported (E0–E6); validation and release (E7). The workplan lives exclusively in GitHub
> [issues](../../issues) and [milestones](../../milestones): epics E0–E7 with
> sub-issues and "blocked by" dependencies. See [AGENTS.md](AGENTS.md) for how to pick up work.

## Development

```bash
uv sync --extra test --extra bench   # jax (CPU), test + bench tooling
uv sync --extra dev                  # additionally treams (oracle), h5py, ruff
uv run pytest                        # unit tests (golden data, no treams needed)
uv run pytest -m oracle              # live comparison against treams
uv run ruff check . && uv run ruff format --check .
uv run python benchmarks/run.py --quick
uv run python scripts/gen_golden.py  # regenerate golden data from treams
```

For GPU: `uv sync --extra dev --extra cuda`. Consumer GPUs have low FP64 throughput;
performance is judged on CPU and datacenter GPUs (see ADR-002). GPU benchmarks run
locally, not in CI (see docs/benchmarks/README.md).

## Documentation

Published docs: [Jupyter Book on GitHub Pages](https://jan-david-fischbach.github.io/treax/).
User guides (build the MkDocs site with `uv run --extra docs mkdocs serve` or the
Jupyter Book site with `uv run --extra docs jb build docs`):
[getting started](docs/getting-started.md), [migrating from treams](docs/migration.md),
[examples](docs/examples.md), [performance guide](docs/performance.md); runnable
scripts in [examples/](examples/).

Design and porting notes:

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): layers, K convention, static and dynamic data
- [docs/adr/](docs/adr/): architecture decision records
- [docs/PORTING_MAP.md](docs/PORTING_MAP.md): treams source → treax module → issue
- [docs/treams_discrepancies.md](docs/treams_discrepancies.md): known treams quirks and bugs, and how treax handles them

## License

MIT. treax is derived from treams (Copyright (c) 2025 Dominik Beutel).
