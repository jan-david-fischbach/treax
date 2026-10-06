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

## treax on the GPU

treax on one NVIDIA A100-PCIE-40GB (JAX 0.11.2, `jax[cuda12]`), host work pinned to the same CPUs
0-7, 2026-10-06, treax at `1a67cd6` (same library code as the CPU run).
treams-rs is CPU only and was **not rerun**: its times are the CPU run above
(`--reuse`). The GPU results are checked against treax on the CPU, which agrees with
treams-rs (table above); "rel. diff" here is GPU against CPU treax.

```bash
uv sync --extra bench --extra cuda
CUDA_VISIBLE_DEVICES=0 uv run python benchmarks/compare_treams_rs.py --platform cuda \
    --reuse after.json --out gpu.json
```

| case | params | treams-rs (CPU) | treax CPU | treax GPU | GPU first call | speedup CPU | speedup GPU | rel. diff GPU vs CPU |
|---|---|---|---|---|---|---|---|---|
| special.spherical_jn | n=10000 lmax=10 | 19.6 ms | 17.3 ms | 1.43 ms | 8.52 s | 1.13x | 13.74x | 4e-16 |
| special.spherical_jn | n=1000000 lmax=10 | 1.99 s | 498 ms | 12.6 ms | 8.74 s | 4.00x | 158.58x | 6e-16 |
| sw.translate_matrix | k=1 lmax=4 | 0.278 ms | 0.327 ms | 1.94 ms | 8.8 s | 0.85x | 0.14x | 5e-16 |
| sw.translate_matrix | k=1 lmax=10 | 8.37 ms | 1.71 ms | 3.12 ms | 9.36 s | 4.89x | 2.68x | 1e-15 |
| sw.translate_matrix | k=64 lmax=10 | 563 ms | 79.6 ms | 4.99 ms | 9.4 s | 7.07x | 112.77x | 1e-15 |
| sphere.spectrum | k=1 lmax=10 | 1.8 ms | 1.19 ms | 1.65 ms | 994 ms | 1.51x | 1.09x | 1e-15 |
| sphere.spectrum | k=100 lmax=10 | 110 ms | 44.1 ms | 2.29 ms | 1.05 s | 2.50x | 48.24x | 1e-15 |
| cluster.xs | n=8 lmax=3 k=1 | 8.55 ms | 9.58 ms | 3.61 ms | 2.45 s | 0.89x | 2.37x | 2e-15 |
| cluster.xs | n=64 lmax=3 k=1 | 748 ms | 397 ms | 536 ms | 3.6 s | 1.89x | 1.40x | 1e-14 |
| cluster.xs | n=8 lmax=3 k=32 | 283 ms | 152 ms | 9.2 ms | 2.22 s | 1.87x | 30.76x | 0e+00 |
| cluster.xs | n=64 lmax=3 k=16 | 11.9 s | 5.18 s | 1.68 s | 5.76 s | 2.30x | 7.09x | 0e+00 |
| cluster.xs | n=216 lmax=3 k=1 | 13.5 s | 6.49 s | 1.96 s | 9.19 s | 2.08x | 6.89x | 3e-14 |
| cluster.field | npts=101 lmax=3 | 32.2 ms | 78.6 ms | 3.74 ms | 3.77 s | 0.41x | 8.59x | 4e-14 |
| array.spectrum | k=1 lmax=3 | 6.17 ms | 3.77 ms | 7.96 ms | 19.3 s | 1.64x | 0.77x | 3e-16 |
| array.spectrum | k=20 lmax=3 | 104 ms | 53.3 ms | 9.11 ms | 16.9 s | 1.95x | 11.43x | 1e-15 |
| cluster.grad | n=8 lmax=2 k=1 | 364 ms | 5.87 ms | 3.55 ms | 5.93 s | 62.04x | 102.60x | 6e-15 |
| cluster.grad | n=8 lmax=2 k=16 | 6.29 s | 67 ms | 4.75 ms | 5.05 s | 93.97x | 1326.34x | 0e+00 |

- Batched work gains most: 64 wave numbers of translation matrices (113x over treams-rs),
  100-point sphere spectra (48x), a 32-wave-number cluster (31x), the field map (8.6x;
  2.4x *slower* than treams-rs on the CPU) and the 16-wavelength gradient (1300x).
- Single small calls are latency bound on the GPU (kernel launches, ~2-8 ms floor):
  `translate` at lmax 4 (0.14x) and one array wave number (0.77x) are slower than
  treams-rs, as they are slower than treax on the CPU.
- Large dense solves at K = 1 gain less: the 1920-mode cluster is slower on the GPU
  (536 ms) than on the CPU (397 ms); 6480 modes gain 3.3x over the CPU.
- The first call includes CUDA initialisation and GPU compilation (about 8-9 s for the
  first program in a process; the kernels are cached across processes only with the
  persistent compilation cache, docs/performance.md).

## First call and the persistent compilation cache

First call = trace + compile + first run in a fresh process (treams-rs: its first call). "cached":
a fresh process whose persistent compilation cache (`jax_compilation_cache_dir`) an earlier
run filled; tracing still runs, XLA compilation is read from disk. treax at
`f2bf1a3`, same CPUs / GPU as above; treams-rs not rerun except for the
new qBIC cases.

```bash
uv run --with treams-rs python benchmarks/compare_treams_rs.py --jax-cache --reuse after.json
CUDA_VISIBLE_DEVICES=0 uv run python benchmarks/compare_treams_rs.py --platform cuda \
    --jax-cache --reuse cpu_cache.json
```

| case | params | treams-rs first | treax CPU first | CPU cached | treax GPU first | GPU cached |
|---|---|---|---|---|---|---|
| special.spherical_jn | n=10000 lmax=10 | 20.9 ms | 301 ms | 191 ms | 8.52 s | 8.28 s |
| special.spherical_jn | n=1000000 lmax=10 | 2.01 s | 791 ms | 664 ms | 8.74 s | 8.26 s |
| sw.translate_matrix | k=1 lmax=4 | 2.07 ms | 454 ms | 302 ms | 8.8 s | 8.37 s |
| sw.translate_matrix | k=1 lmax=10 | 11.7 ms | 885 ms | 729 ms | 9.36 s | 8.79 s |
| sw.translate_matrix | k=64 lmax=10 | 564 ms | 1.03 s | 796 ms | 9.4 s | 8.85 s |
| sphere.spectrum | k=1 lmax=10 | 3 ms | 618 ms | 259 ms | 994 ms | 283 ms |
| sphere.spectrum | k=100 lmax=10 | 115 ms | 723 ms | 311 ms | 1.05 s | 285 ms |
| cluster.xs | n=8 lmax=3 k=1 | 98.8 ms | 1.78 s | 852 ms | 2.45 s | 819 ms |
| cluster.xs | n=64 lmax=3 k=1 | 874 ms | 2.54 s | 1.38 s | 3.6 s | 1.46 s |
| cluster.xs | n=8 lmax=3 k=32 | 393 ms | 2.04 s | 998 ms | 2.22 s | 829 ms |
| cluster.xs | n=64 lmax=3 k=16 | 12.1 s | 7.51 s | 6.08 s | 5.76 s | 2.65 s |
| cluster.xs | n=216 lmax=3 k=1 | 13.6 s | 9.33 s | 7.56 s | 9.19 s | 3.12 s |
| cluster.field | npts=101 lmax=3 | 110 ms | 2.35 s | 1.04 s | 3.77 s | 1 s |
| array.spectrum | k=1 lmax=3 | 60.8 ms | 8.79 s | 2.2 s | 19.3 s | 2.07 s |
| array.spectrum | k=20 lmax=3 | 179 ms | 10.9 s | 2.32 s | 16.9 s | 1.95 s |
| cluster.grad | n=8 lmax=2 k=1 | 2.82 s | 3.05 s | 1.47 s | 5.93 s | 1.36 s |
| cluster.grad | n=8 lmax=2 k=16 | 8.38 s | 3.11 s | 1.56 s | 5.05 s | 1.47 s |
| qbic.asymmetry_map | kind=asymmetry nwl=200 n=20 lmax=3 | 35.9 s | 119 s | 96.7 s | 73.2 s | 7.04 s |
| qbic.angle_map | kind=angle nwl=200 n=20 lmax=3 | 42.8 s | 119 s | 96.9 s | 67.5 s | 7.36 s |

- The cache shortens the CPU first call 1.2-4.7x (most for the lattice cases, whose
  programs are large) and the GPU first call up to 10x. Tracing remains, and on the GPU
  about 8 s of CUDA start-up per process, so small single calls stay far behind
  treams-rs on the first call.

## qBIC metasurface maps

treams' documentation has no qBIC example, so these are new: transmission of a square
array (pitch 450 nm) of silicon sphere dimers along x (radii 95 nm +- dr/2, lmax 3) at
650-950 nm. The radius difference turns a symmetry-protected bound state in the
continuum into a quasi-BIC near 710 nm. `qbic.asymmetry_map` scans 200 wavelengths x
20 asymmetries dr = 0..20 nm at normal incidence, `qbic.angle_map` 200 wavelengths x 20
angles 0-25 deg (s polarized, dr = 10 nm): 4000 configurations each, in jitted chunks
of 500 (treams-rs: one configuration after the other).

| case | treams-rs (CPU) | treax CPU | treax GPU | rel. diff (CPU vs treams-rs) |
|---|---|---|---|---|
| qbic.asymmetry_map | 36.7 s | 92.8 s (0.39x) | 3.53 s (10.4x) | 1e-13 |
| qbic.angle_map | 42.8 s | 92.4 s (0.46x) | 3.56 s (12.0x) | 6e-13 |

The CPU numbers expose a weakness of the shifted lattice sums of a two-sphere cell
(#150): they computed branches and Kambe orders that were then discarded. With the fix
(#151) both maps take 22.4 s and 22.6 s on the CPU (first call 36 s), faster than
treams-rs.

## Notes

- `array.spectrum` failed in treax before: a concrete `Lattice` inside `jit` hit a staged
  volume check (fixed).
- The large-cluster rows gain from `TMatrix.spheres` (one batched Mie call: compile time
  145 s to 9 s for 216 spheres) and from the block-diagonal `T C` (warm time 18.3 s to
  6.5 s at N = 6480; the LU of treams-rs and XLA are on par).
- `cluster.field` is still 2.4x slower than treams-rs (was 6x): XLA:CPU parallelises the
  elementwise table code poorly (1 to 8 cores: about 1.5x), while treams-rs evaluates
  points on its thread pool. On the GPU it is 8.6x faster than treams-rs (section above).
- Small calls (below about 2 ms, `translate` k=1, `sphere` k=1) vary by about 30 %
  between runs; `cluster.xs n=8 k=1` and `translate lmax=4` stay at parity.
- A `lax.cond` that skipped the `j_n` recurrence in Hankel tables for real wave numbers
  was tried and dropped: it blocked XLA fusion (a 32-wave-number cluster spectrum got 20 ms
  slower) and added compile time to every Mie call.
