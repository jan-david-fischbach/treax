# treax and treams-rs

[treams-rs](https://github.com/yaugenst/treams-rs) (0.1.1) is a Rust port of treams with
analytic gradients. This page compares it with treax on CPU, before and after the changes
of the `treams-rs-comparison` branch (main at `2a4fc78`, branch at `3d9c83b`).

**Setup.** Intel(R) Xeon(R) Gold 6248R CPU @ 3.00GHz, both libraries pinned to CPUs 0-7 (`taskset`,
`TREAMS_RS_NUM_THREADS=8`), JAX 0.11.2 (CPU), NumPy 2.5.3, 2026-10-06. One fresh
process per (case, library); median of at least 1 s of repeated calls. treax runs as one
`jax.jit` program ("first" = trace + compile + first run); treams-rs runs eagerly and
loops over wave numbers in Python (its API takes a scalar `k0`). "rel. diff" is the
largest difference between the two libraries' results, relative to the largest value.
Speedup = treams-rs time / treax time (above 1: treax is faster).

```bash
uv run --with treams-rs python benchmarks/compare_treams_rs.py --cpus 0-7 --out after.json
```

| case | params | treams-rs | treax before | treax after | first call before | first call after | speedup before | speedup after | rel. diff |
|---|---|---|---|---|---|---|---|---|---|
| special.spherical_jn | n=10000 lmax=10 | 19.6 ms | 17.2 ms | 17.3 ms | 425 ms | 301 ms | 1.13x | 1.13x | 4e-15 |
| special.spherical_jn | n=1000000 lmax=10 | 1.99 s | 515 ms | 498 ms | 773 ms | 791 ms | 3.84x | 4.00x | 5e-15 |
| sw.translate_matrix | k=1 lmax=4 | 0.278 ms | 0.327 ms | 0.327 ms | 476 ms | 454 ms | 0.86x | 0.85x | 4e-15 |
| sw.translate_matrix | k=1 lmax=10 | 8.37 ms | 1.9 ms | 1.71 ms | 949 ms | 885 ms | 4.41x | 4.89x | 2e-14 |
| sw.translate_matrix | k=64 lmax=10 | 563 ms | 79.5 ms | 79.6 ms | 1.11 s | 1.03 s | 6.94x | 7.07x | 2e-14 |
| sphere.spectrum | k=1 lmax=10 | 1.8 ms | 0.999 ms | 1.19 ms | 631 ms | 618 ms | 1.93x | 1.51x | 2e-15 |
| sphere.spectrum | k=100 lmax=10 | 110 ms | 43.3 ms | 44.1 ms | 711 ms | 723 ms | 2.70x | 2.50x | 5e-15 |
| cluster.xs | n=8 lmax=3 k=1 | 8.55 ms | 10.4 ms | 9.58 ms | 3.38 s | 1.78 s | 0.89x | 0.89x | 2e-15 |
| cluster.xs | n=64 lmax=3 k=1 | 748 ms | 665 ms | 397 ms | 19.5 s | 2.54 s | 1.14x | 1.89x | 1e-14 |
| cluster.xs | n=8 lmax=3 k=32 | 283 ms | 154 ms | 152 ms | 3.47 s | 2.04 s | 1.89x | 1.87x | 0e+00 |
| cluster.xs | n=64 lmax=3 k=16 | 11.9 s | 9.83 s | 5.18 s | 27.6 s | 7.51 s | 1.34x | 2.30x | 0e+00 |
| cluster.xs | n=216 lmax=3 k=1 | 13.5 s | 18.3 s | 6.49 s | 145 s | 9.33 s | 0.76x | 2.08x | 2e-14 |
| cluster.field | npts=101 lmax=3 | 32.2 ms | 203 ms | 78.6 ms | 3.06 s | 2.35 s | 0.16x | 0.41x | 3e-14 |
| array.spectrum | k=1 lmax=3 | 6.17 ms | — | 3.77 ms | — | 8.79 s | failed | 1.64x | 3e-17 |
| array.spectrum | k=20 lmax=3 | 104 ms | — | 53.3 ms | — | 10.9 s | failed | 1.95x | 3e-15 |
| cluster.grad | n=8 lmax=2 k=1 | 364 ms | 9.49 ms | 5.87 ms | 5.59 s | 3.05 s | 40.26x | 62.04x | 9e-15 |
| cluster.grad | n=8 lmax=2 k=16 | 6.29 s | 84.7 ms | 67 ms | 6.52 s | 3.11 s | 77.51x | 93.97x | 0e+00 |

Cases: `special.spherical_jn` orders 0..lmax at n complex points; `sw.translate_matrix`
the full (K, N, N) matrix; `sphere.spectrum` orientation-averaged cross sections of a
silicon-like sphere (r = 100 nm); `cluster.xs` n spheres on a cubic grid, full
interaction solve and plane-wave cross sections for k wave numbers; `cluster.field` the
4-sphere cluster of treams' example, scattered field at 8620 grid points;
`array.spectrum` treams' `array_spheres` example (square array on a slab, oblique
incidence); `cluster.grad` the gradient of the band-averaged extinction with respect to
8 radii and 24 coordinates (treams-rs through its JAX adapter, one record per wave
number).

## Notes

- `array.spectrum` failed in treax before: a concrete `Lattice` inside `jit` hit a staged
  volume check (fixed).
- The large-cluster rows gain from `TMatrix.spheres` (one batched Mie call: compile time
  145 s to 9 s for 216 spheres) and from the block-diagonal `T C` (warm time 18.3 s to
  6.5 s at N = 6480; the LU of treams-rs and XLA are on par).
- `cluster.field` is still 2.4x slower than treams-rs (was 6x): XLA:CPU parallelises the
  elementwise table code poorly (1 to 8 cores: about 1.5x), while treams-rs evaluates
  points on its thread pool. Field maps on the GPU are not part of this comparison.
- Small calls (below about 2 ms, `translate` k=1, `sphere` k=1) vary by about 30 %
  between runs; `cluster.xs n=8 k=1` and `translate lmax=4` stay at parity.
- A `lax.cond` that skipped the `j_n` recurrence in Hankel tables for real wave numbers
  was tried and dropped: it blocked XLA fusion (a 32-wave-number cluster spectrum got 20 ms
  slower) and added compile time to every Mie call.
