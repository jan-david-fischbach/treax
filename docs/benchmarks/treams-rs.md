# treax and treams-rs

[treams-rs](https://github.com/yaugenst/treams-rs) (0.2.0; 0.1.1 before #155) is a Rust
port of treams with analytic gradients. This page compares it with treax. The first
section is the current state of `main`; the sections after it record how it got there
(#155, #148, #151, #149).

## Current main (`b5a2b4b`, #155)

**Setup.** Intel(R) Xeon(R) Gold 6248R CPU @ 3.00GHz, both libraries pinned to CPUs 0-7
(`taskset`, `TREAMS_RS_NUM_THREADS=8`); treax on the CPU and on one NVIDIA
A100-PCIE-40GB; JAX 0.11.2, treams-rs 0.2.0 (rerun), 2026-10-07. One fresh process per
(case, library); warm time = median of at least 1 s (3 calls for the qBIC maps).
treams-rs is CPU only. Speedup = treams-rs time / treax time.

Setup: the work before the first call of the jitted program, now recorded by the
harness. For the lattice cases it is mostly `treax.lattice.estimate_nshells` (the
other cases: about 0.2 s of imports, not shown). On the GPU it includes about 7-9 s of
CUDA start-up, because it is the first JAX call of the process.

First call: trace + compile + first run in a fresh process (treams-rs: its first call),
without / with a persistent compilation cache filled by an earlier process
(`--jax-cache`). The GPU first call of the cases without setup includes the CUDA
start-up.

Agreement: CPU, largest difference to the treams-rs result relative to its largest
value; GPU, the same against treax on the CPU. Both from untimed runs on the same inputs.

```bash
uv run --with treams-rs python benchmarks/compare_treams_rs.py --jax-cache --cpus 0-7 \
    --out cpu.json
CUDA_VISIBLE_DEVICES=0 uv run python benchmarks/compare_treams_rs.py --platform cuda \
    --jax-cache --reuse cpu.json --out gpu.json
```

| case | params | treams-rs | treax CPU | speedup CPU | treax GPU | speedup GPU | treams-rs first | treax setup CPU / GPU | treax CPU first (cold / cached) | treax GPU first (cold / cached) | agreement CPU | agreement GPU |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| special.spherical_jn | n=10000 lmax=10 | 19.6 ms | 17.2 ms | 1.14x | 1.39 ms | 14.1x | 22.1 ms | — | 386 ms / 195 ms | 8.87 s / 7.59 s | 4e-15 | 4e-16 |
| special.spherical_jn | n=1000000 lmax=10 | 1.97 s | 508 ms | 3.89x | 13.3 ms | 149x | 1.99 s | — | 846 ms / 670 ms | 6.92 s / 7.66 s | 5e-15 | 6e-16 |
| sw.translate_matrix | k=1 lmax=4 | 0.276 ms | 0.319 ms | 0.87x | 1.78 ms | 0.156x | 0.719 ms | — | 601 ms / 301 ms | 8.01 s / 8.65 s | 4e-15 | 5e-16 |
| sw.translate_matrix | k=1 lmax=10 | 8.3 ms | 1.78 ms | 4.66x | 2.23 ms | 3.72x | 9.32 ms | — | 1.21 s / 739 ms | 7.06 s / 8.52 s | 2e-14 | 1e-15 |
| sw.translate_matrix | k=64 lmax=10 | 545 ms | 76.6 ms | 7.12x | 4.93 ms | 111x | 549 ms | — | 1.38 s / 814 ms | 6.66 s / 7.85 s | 2e-14 | 1e-15 |
| sphere.spectrum | k=1 lmax=10 | 1.81 ms | 0.989 ms | 1.83x | 1.63 ms | 1.11x | 2.95 ms | — | 669 ms / 304 ms | 1.03 s / 332 ms | 2e-15 | 1e-15 |
| sphere.spectrum | k=100 lmax=10 | 109 ms | 42.6 ms | 2.56x | 2.25 ms | 48.4x | 132 ms | — | 823 ms / 351 ms | 1.1 s / 327 ms | 5e-15 | 1e-15 |
| cluster.xs | n=8 lmax=3 k=1 | 8.4 ms | 14.5 ms | 0.58x | 3.88 ms | 2.17x | 111 ms | — | 2 s / 908 ms | 2.53 s / 845 ms | 2e-15 | 2e-15 |
| cluster.xs | n=64 lmax=3 k=1 | 738 ms | 385 ms | 1.92x | 464 ms | 1.59x | 873 ms | — | 2.73 s / 1.35 s | 3.69 s / 1.5 s | 1e-14 | 1e-14 |
| cluster.xs | n=8 lmax=3 k=32 | 263 ms | 148 ms | 1.78x | 9.2 ms | 28.6x | 378 ms | — | 2.17 s / 1.04 s | 2.28 s / 840 ms | 1e-09 | 2e-10 |
| cluster.xs | n=64 lmax=3 k=16 | 12 s | 5.16 s | 2.33x | 1.62 s | 7.4x | 12.7 s | — | 7.85 s / 6.11 s | 5.91 s / 2.62 s | 8e-10 | 4e-10 |
| cluster.xs | n=216 lmax=3 k=1 | 13.5 s | 6.55 s | 2.07x | 1.74 s | 7.79x | 13.7 s | — | 9.61 s / 7.82 s | 9.3 s / 2.88 s | 2e-14 | 3e-14 |
| cluster.field | npts=101 lmax=3 | 30.1 ms | 83 ms | 0.36x | 3.49 ms | 8.62x | 73.5 ms | — | 2.68 s / 1.12 s | 3.75 s / 997 ms | 3e-14 | 3e-14 |
| array.spectrum | k=1 lmax=3 | 3.82 ms | 3.05 ms | 1.25x | 5.68 ms | 0.672x | 29.1 ms | 2.22 s / 9.77 s | 5.84 s / 1.9 s | 10.3 s / 1.91 s | 4e-17 | 5e-16 |
| array.spectrum | k=20 lmax=3 | 96.5 ms | 41.9 ms | 2.30x | 5.83 ms | 16.6x | 128 ms | 2.4 s / 11.2 s | 6.73 s / 2.03 s | 10.6 s / 1.86 s | 3e-15 | 2e-15 |
| cluster.grad | n=8 lmax=2 k=1 | 367 ms | 6.4 ms | 57.27x | 3.68 ms | 99.7x | 2.97 s | — | 3.24 s / 1.54 s | 5.99 s / 1.43 s | 9e-15 | 5e-15 |
| cluster.grad | n=8 lmax=2 k=16 | 6.43 s | 66 ms | 97.41x | 4.79 ms | 1340x | 8.55 s | — | 3.33 s / 1.64 s | 5.65 s / 1.43 s | 4e-09 | 1e-09 |
| qbic.asymmetry_map | kind=asymmetry nwl=200 n=20 lmax=3 | 36.1 s | 22.6 s | 1.59x | 380 ms | 94.8x | 35.9 s | 1.53 s / 5.48 s | 33.1 s / 24.7 s | 22.3 s / 2.77 s | 1e-13 | 2e-14 |
| qbic.angle_map | kind=angle nwl=200 n=20 lmax=3 | 41.9 s | 22.6 s | 1.85x | 381 ms | 110x | 42 s | 1.54 s / 9.88 s | 33.3 s / 24.9 s | 22.1 s / 2.75 s | 6e-13 | 9e-14 |

Summary:

- **CPU, warm:** treax is faster than treams-rs in 16 of 19 cases: 1.6-1.9x on the qBIC
  maps, about 2x on large clusters and 57-97x on gradients.
  - Slower: `translate` at lmax 4 (0.87x), the single-frequency 8-sphere solve (0.58x)
    and the field map (0.36x). Small calls (below about 15 ms) vary by 30-50 % between runs for
    both libraries; the 8-sphere solve measured 9.3 ms (0.97x) in a run an hour earlier.
- **GPU (A100):** 7-150x on batched work, 0.38 s for a 4000-configuration qBIC map,
  about 1300x on the gradient. Single small calls stay latency bound (`translate` at
  lmax 4: 0.16x, one array wave number: 0.67x).
- **Setup and first call:** the setup of the lattice cases dropped from 24-31 s to
  1.5-2.4 s on the CPU (table below). treams-rs is still ahead on the first call
  except for runs that take seconds anyway.
- **Agreement** is unchanged: 16 cases agree to <= 6e-13, the three multi-wavelength
  cases with +z incidence to 1e-9 (#152).
- **treams-rs 0.2.0** runs within the run-to-run variation of 0.1.1 on these cases.

### What #155 changed

Lattice cases, same machine. Setup "before" is `main` at `9931268` measured on
2026-10-07 (`estimate_nshells` evaluated the model eagerly). The first calls "before"
are from the `f55a8eb` table below; `main` up to `9931268` changed them by at most
10 % (re-check below).

| case | params | setup CPU before / after | CPU first cold before / after | GPU first cold before / after | GPU first cached before / after |
|---|---|---|---|---|---|
| array.spectrum | k=1 lmax=3 | 24.2 s / 2.22 s | 7.49 s / 5.84 s | 14.7 s / 10.3 s | 1.91 s / 1.91 s |
| array.spectrum | k=20 lmax=3 | 26.8 s / 2.4 s | 9.23 s / 6.73 s | 15.2 s / 10.6 s | 1.82 s / 1.86 s |
| qbic.asymmetry_map | kind=asymmetry nwl=200 n=20 lmax=3 | 30.3 s / 1.53 s | 36.4 s / 33.1 s | 54.8 s / 22.3 s | 4.13 s / 2.77 s |
| qbic.angle_map | kind=angle nwl=200 n=20 lmax=3 | 31 s / 1.54 s | 36.1 s / 33.3 s | 54.9 s / 22.1 s | 4.08 s / 2.75 s |

- `estimate_nshells` traces the model once and computes only the inputs of the
  shell-count pre-passes, instead of evaluating the model op by op: 15-20x less setup.
- Compilation of the lattice programs: fusion barriers between the regions of the
  complex error function, one `erfc` call for all even Kambe seeds and the in-plane
  special case computed once. The qBIC GPU compilation goes from about 50 s to about
  20 s; the CPU first calls of the qBIC maps are dominated by the run itself (22 s).
- The qBIC warm GPU time (494 ms before) was already about 380 ms on `main` before
  #155 (#145 and #146 had changed the program); #155 leaves it unchanged within 3 %.

## Before #155 (`f55a8eb`, treams-rs 0.1.1)

**Setup.** Intel(R) Xeon(R) Gold 6248R CPU @ 3.00GHz, both libraries pinned to CPUs 0-7 (`taskset`,
`TREAMS_RS_NUM_THREADS=8`); treax on the CPU and on one NVIDIA A100-PCIE-40GB; JAX
0.11.2, 2026-10-06. One fresh process per (case, library); warm time = median of at
least 1 s (3 calls for the qBIC maps). treams-rs times are those measured for #148
(qBIC: #151); treams-rs is CPU only. Speedup = treams-rs time / treax time.

First call: trace + compile + first run in a fresh process (treams-rs: its first call),
without / with a persistent compilation cache filled by an earlier process (`--jax-cache`).
The GPU first call includes about 8 s of CUDA start-up.

Agreement: largest difference to the treams-rs result relative to its largest value,
from an untimed run of both libraries on the same inputs (NaN-aware harness, see the
note below).

```bash
uv run --with treams-rs python benchmarks/compare_treams_rs.py --jax-cache --cpus 0-7 \
    --out cpu.json
CUDA_VISIBLE_DEVICES=0 uv run python benchmarks/compare_treams_rs.py --platform cuda \
    --jax-cache --reuse cpu.json --out gpu.json
```

| case | params | treams-rs | treax CPU | speedup CPU | treax GPU | speedup GPU | treams-rs first | treax CPU first (cold / cached) | treax GPU first (cold / cached) | agreement CPU | agreement GPU |
|---|---|---|---|---|---|---|---|---|---|---|---|
| special.spherical_jn | n=10000 lmax=10 | 19.6 ms | 17.3 ms | 1.13x | 1.46 ms | 13.4x | 20.9 ms | 409 ms / 192 ms | 8.54 s / 8.31 s | 4e-15 | 4e-15 |
| special.spherical_jn | n=1000000 lmax=10 | 1.99 s | 505 ms | 3.95x | 13.3 ms | 150x | 2.01 s | 897 ms / 691 ms | 8.81 s / 8.33 s | 5e-15 | 5e-15 |
| sw.translate_matrix | k=1 lmax=4 | 0.278 ms | 0.224 ms | 1.24x | 1.86 ms | 0.15x | 2.07 ms | 585 ms / 306 ms | 8.91 s / 8.4 s | 4e-15 | 3e-15 |
| sw.translate_matrix | k=1 lmax=10 | 8.37 ms | 1.66 ms | 5.05x | 2.46 ms | 3.41x | 11.7 ms | 1.24 s / 724 ms | 9.52 s / 8.85 s | 2e-14 | 2e-14 |
| sw.translate_matrix | k=64 lmax=10 | 563 ms | 77.1 ms | 7.30x | 5.06 ms | 111x | 564 ms | 1.38 s / 804 ms | 9.54 s / 8.85 s | 2e-14 | 2e-14 |
| sphere.spectrum | k=1 lmax=10 | 1.8 ms | 1.18 ms | 1.52x | 1.62 ms | 1.11x | 3 ms | 637 ms / 259 ms | 990 ms / 302 ms | 2e-15 | 2e-15 |
| sphere.spectrum | k=100 lmax=10 | 110 ms | 42.2 ms | 2.62x | 2.05 ms | 53.8x | 115 ms | 730 ms / 309 ms | 980 ms / 284 ms | 5e-15 | 5e-15 |
| cluster.xs | n=8 lmax=3 k=1 | 8.55 ms | 9.93 ms | 0.86x | 3.78 ms | 2.26x | 98.8 ms | 1.86 s / 858 ms | 2.45 s / 800 ms | 2e-15 | 2e-16 |
| cluster.xs | n=64 lmax=3 k=1 | 748 ms | 392 ms | 1.91x | 532 ms | 1.41x | 874 ms | 2.6 s / 1.3 s | 3.82 s / 1.45 s | 1e-14 | 4e-15 |
| cluster.xs | n=8 lmax=3 k=32 | 283 ms | 150 ms | 1.89x | 9.2 ms | 30.8x | 393 ms | 2.11 s / 992 ms | 2.32 s / 827 ms | 1e-09 | 1e-09 |
| cluster.xs | n=64 lmax=3 k=16 | 11.9 s | 5.07 s | 2.35x | 1.68 s | 7.10x | 12.1 s | 7.56 s / 6.14 s | 5.94 s / 2.67 s | 8e-10 | 8e-10 |
| cluster.xs | n=216 lmax=3 k=1 | 13.5 s | 6.46 s | 2.08x | 1.98 s | 6.82x | 13.6 s | 9.39 s / 7.59 s | 9.47 s / 3.07 s | 2e-14 | 3e-14 |
| cluster.field | npts=101 lmax=3 | 32.2 ms | 81.9 ms | 0.39x | 4.56 ms | 7.05x | 110 ms | 2.62 s / 1.1 s | 3.75 s / 1.02 s | 3e-14 | 3e-14 |
| array.spectrum | k=1 lmax=3 | 6.17 ms | 2.89 ms | 2.13x | 6.78 ms | 0.91x | 60.8 ms | 7.49 s / 1.82 s | 14.7 s / 1.91 s | 3e-17 | 3e-16 |
| array.spectrum | k=20 lmax=3 | 104 ms | 39.9 ms | 2.61x | 5.75 ms | 18.1x | 179 ms | 9.23 s / 1.88 s | 15.2 s / 1.82 s | 3e-15 | 2e-15 |
| cluster.grad | n=8 lmax=2 k=1 | 364 ms | 5.63 ms | 64.7x | 3.49 ms | 104x | 2.82 s | 3.08 s / 1.47 s | 5.64 s / 1.39 s | 9e-15 | 8e-15 |
| cluster.grad | n=8 lmax=2 k=16 | 6.29 s | 77.5 ms | 81.2x | 4.95 ms | 1272x | 8.38 s | 3.28 s / 1.66 s | 5.23 s / 1.39 s | 4e-09 | 3e-09 |
| qbic.asymmetry_map | kind=asymmetry nwl=200 n=20 lmax=3 | 36.7 s | 22.1 s | 1.66x | 494 ms | 74.3x | 35.9 s | 36.4 s / 25.1 s | 54.8 s / 4.13 s | 1e-13 | 1e-13 |
| qbic.angle_map | kind=angle nwl=200 n=20 lmax=3 | 42.8 s | 22.2 s | 1.93x | 496 ms | 86.3x | 42.8 s | 36.1 s / 25.1 s | 54.9 s / 4.08 s | 6e-13 | 6e-13 |

Summary:

- **CPU, warm:** treax is faster than treams-rs in 17 of 19 cases. It is 1.7-1.9x
  faster on the qBIC maps, 2-2.3x on large clusters and 60-80x on gradients.
  - Close to parity: the single-frequency 8-sphere solve, 0.86x.
  - Slower: the field map, 0.39x. XLA:CPU spreads the table code over cores poorly.
- **GPU (A100):** 7-150x on batched work, 0.5 s for a 4000-configuration qBIC map,
  and about 1300x on the gradient. Single small calls are slower than treams-rs:
  `translate` at lmax 4 runs at 0.15x and one array wave number at 0.91x.
- **First call:** treams-rs is ahead except for runs that take seconds anyway
  (5 of 19 cold, 7 of 19 with the cache). The persistent
  compilation cache cuts treax's first call 1.2-4.9x on the CPU and up to 13x on the
  GPU (qBIC maps: 55 s to 4 s).
- **Agreement:** 16 cases agree to <= 6e-13.
  - The three multi-wavelength cases with +z incidence (`cluster.xs` k=32 and k=16,
    `cluster.grad` k=16) agree to 0.8-3.6e-9.
  - Cause: near the axis, `pw.to_sw` takes `sqrt(1 - cos^2)` of a cosine that XLA
    rounds by 1 ulp, so the angular functions lose half their digits (#152).

**Correction to the earlier tables below.** The rows that showed "0e+00" agreement
for these three cases were NaN in treax. Two bugs combined:
- `pw.to_sw` returned NaN for axis-aligned plane waves at some wavelengths (#147,
  fixed in #149).
- The harness's `max(0.0, nan)` hid the NaN as 0. `_rel_diff` now reports NaN.

The times in those rows are unaffected.

### Re-check after #145 and #146 (`2bcec80`)

The complex-frequency port (#145) and the static-order gathers (#146) were merged after
the run above. treax on the CPU (same 8 cores, same harness, treams-rs not rerun), main
at `c449043` against `2bcec80`:

| case | params | warm before | warm after | ratio | first call before | first call after | ratio |
|---|---|---|---|---|---|---|---|
| special.spherical_jn | n=10000 lmax=10 | 17 ms | 16.8 ms | 0.99x | 381 ms | 392 ms | 1.03x |
| special.spherical_jn | n=1000000 lmax=10 | 494 ms | 492 ms | 1.00x | 784 ms | 768 ms | 0.98x |
| sw.translate_matrix | k=1 lmax=4 | 0.196 ms | 0.291 ms | 1.48x | 469 ms | 459 ms | 0.98x |
| sw.translate_matrix | k=1 lmax=10 | 1.7 ms | 1.9 ms | 1.11x | 859 ms | 876 ms | 1.02x |
| sw.translate_matrix | k=64 lmax=10 | 78.4 ms | 76.7 ms | 0.98x | 1 s | 1.01 s | 1.00x |
| sphere.spectrum | k=1 lmax=10 | 1.11 ms | 1.1 ms | 0.99x | 591 ms | 670 ms | 1.13x |
| sphere.spectrum | k=100 lmax=10 | 41.2 ms | 42 ms | 1.02x | 700 ms | 754 ms | 1.08x |
| cluster.xs | n=8 lmax=3 k=1 | 9.25 ms | 9.42 ms | 1.02x | 2.03 s | 2.09 s | 1.03x |
| cluster.xs | n=64 lmax=3 k=1 | 395 ms | 378 ms | 0.96x | 2.5 s | 2.52 s | 1.01x |
| cluster.xs | n=8 lmax=3 k=32 | 158 ms | 148 ms | 0.94x | 2.02 s | 2.09 s | 1.04x |
| cluster.xs | n=64 lmax=3 k=16 | 5.15 s | 5.05 s | 0.98x | 7.57 s | 7.59 s | 1.00x |
| cluster.xs | n=216 lmax=3 k=1 | 6.45 s | 6.55 s | 1.02x | 9.2 s | 9.38 s | 1.02x |
| cluster.field | npts=101 lmax=3 | 92.8 ms | 86.5 ms | 0.93x | 2.42 s | 2.56 s | 1.06x |
| array.spectrum | k=1 lmax=3 | 2.88 ms | 2.91 ms | 1.01x | 7 s | 7.25 s | 1.04x |
| array.spectrum | k=20 lmax=3 | 41.9 ms | 45.2 ms | 1.08x | 8.15 s | 8.81 s | 1.08x |
| cluster.grad | n=8 lmax=2 k=1 | 6.52 ms | 5.95 ms | 0.91x | 2.9 s | 2.93 s | 1.01x |
| cluster.grad | n=8 lmax=2 k=16 | 76.1 ms | 80.5 ms | 1.06x | 3.12 s | 3.18 s | 1.02x |
| qbic.asymmetry_map | kind=asymmetry nwl=200 n=20 lmax=3 | 21.9 s | 21.8 s | 0.99x | 35.8 s | 35.4 s | 0.99x |
| qbic.angle_map | kind=angle nwl=200 n=20 lmax=3 | 22.1 s | 21.9 s | 0.99x | 35.3 s | 35.8 s | 1.02x |

- **Warm times are unchanged.** The two flagged small `translate_matrix` calls (1.11x,
  1.48x) are noise: three alternating rounds of 200 calls each give medians of
  0.20-0.31 ms (lmax 4) and 1.6-2.6 ms (lmax 10) for both trees, and equal best times.
- **First calls** of `sphere.spectrum` and `array.spectrum` are slightly but
  consistently longer: +3-8 % (0.02-0.05 s) and +1-7 % (0.1-0.6 s) over three rounds.
  This is within the 10 % threshold. It comes from what the two PRs add: the branch-cut
  configuration is part of the compilation cache key, and the static gathers emit more
  code for small tables.
- **Merge fix:** `TMatrix.spheres` now takes complex `k0`, as `TMatrix.sphere` does
  since #145.

## History: treax before and after #148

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
| cluster.xs | n=8 lmax=3 k=32 | 283 ms | 154 ms | 152 ms | 3.47 s | 2.04 s | 1.89x | 1.87x | NaN (see correction) |
| cluster.xs | n=64 lmax=3 k=16 | 11.9 s | 9.83 s | 5.18 s | 27.6 s | 7.51 s | 1.34x | 2.30x | NaN (see correction) |
| cluster.xs | n=216 lmax=3 k=1 | 13.5 s | 18.3 s | 6.49 s | 145 s | 9.33 s | 0.76x | 2.08x | 2e-14 |
| cluster.field | npts=101 lmax=3 | 32.2 ms | 203 ms | 78.6 ms | 3.06 s | 2.35 s | 0.16x | 0.41x | 3e-14 |
| array.spectrum | k=1 lmax=3 | 6.17 ms | — | 3.77 ms | — | 8.79 s | failed | 1.64x | 3e-17 |
| array.spectrum | k=20 lmax=3 | 104 ms | — | 53.3 ms | — | 10.9 s | failed | 1.95x | 3e-15 |
| cluster.grad | n=8 lmax=2 k=1 | 364 ms | 9.49 ms | 5.87 ms | 5.59 s | 3.05 s | 40.26x | 62.04x | 9e-15 |
| cluster.grad | n=8 lmax=2 k=16 | 6.29 s | 84.7 ms | 67 ms | 6.52 s | 3.11 s | 77.51x | 93.97x | NaN (see correction) |

Cases: `special.spherical_jn` orders 0..lmax at n complex points; `sw.translate_matrix`
the full (K, N, N) matrix; `sphere.spectrum` orientation-averaged cross sections of a
silicon-like sphere (r = 100 nm); `cluster.xs` n spheres on a cubic grid, full
interaction solve and plane-wave cross sections for k wave numbers; `cluster.field` the
4-sphere cluster of treams' example, scattered field at 8620 grid points;
`array.spectrum` treams' `array_spheres` example (square array on a slab, oblique
incidence); `cluster.grad` the gradient of the band-averaged extinction with respect to
8 radii and 24 coordinates (treams-rs through its JAX adapter, one record per wave
number).

### treax on the GPU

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
| cluster.xs | n=8 lmax=3 k=32 | 283 ms | 152 ms | 9.2 ms | 2.22 s | 1.87x | 30.76x | NaN (see correction) |
| cluster.xs | n=64 lmax=3 k=16 | 11.9 s | 5.18 s | 1.68 s | 5.76 s | 2.30x | 7.09x | NaN (see correction) |
| cluster.xs | n=216 lmax=3 k=1 | 13.5 s | 6.49 s | 1.96 s | 9.19 s | 2.08x | 6.89x | 3e-14 |
| cluster.field | npts=101 lmax=3 | 32.2 ms | 78.6 ms | 3.74 ms | 3.77 s | 0.41x | 8.59x | 4e-14 |
| array.spectrum | k=1 lmax=3 | 6.17 ms | 3.77 ms | 7.96 ms | 19.3 s | 1.64x | 0.77x | 3e-16 |
| array.spectrum | k=20 lmax=3 | 104 ms | 53.3 ms | 9.11 ms | 16.9 s | 1.95x | 11.43x | 1e-15 |
| cluster.grad | n=8 lmax=2 k=1 | 364 ms | 5.87 ms | 3.55 ms | 5.93 s | 62.04x | 102.60x | 6e-15 |
| cluster.grad | n=8 lmax=2 k=16 | 6.29 s | 67 ms | 4.75 ms | 5.05 s | 93.97x | 1326.34x | NaN (see correction) |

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

### First call and the persistent compilation cache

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

### qBIC metasurface maps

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

### Notes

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
