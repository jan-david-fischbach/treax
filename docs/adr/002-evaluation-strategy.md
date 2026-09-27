# ADR-002: Evaluation strategy for order-dependent special functions

- Status: accepted
- Issue: #14
- Date: 2026-09-27

## Context
treams evaluates Bessel/Hankel functions with scipy (AMOS), per element and per order
(`treams/special/_bessel.pyx:34`: `spherical_hankel1(n, z) = sqrt(pi/(2z)) *
hankel1(n + 1/2, z)`). `jax.scipy.special` has no complex-argument Bessel/Hankel
functions, complex erfc or complex exp1. Per-element `while_loop`s diverge between
lanes on GPU. treax needs these functions on CPU and GPU, under `jit`, `vmap` and
autodiff, for batches of shape `(K, N)` and all orders up to `lmax` (typically 5 to 50).

Spike E1.1 prototyped `spherical_hankel1` (complex z) and integer-order `hankel1` with
four strategies (`benchmarks/spikes/e1_1_eval/`) and measured accuracy against mpmath
(40 digits) and treams, compile time and run time on CPU (12 cores) and a GTX 1080
(FP64 at 1/32 of FP32). Numbers: [`docs/benchmarks/e1.1.md`](../benchmarks/e1.1.md).

## Options
(a) **Per-element loop** (`fori_loop` with a dynamic trip count, i.e. a `while_loop`,
    plus `vmap`). Same arithmetic as (b), so the same accuracy, but computing a table
    costs O(lmax²) per argument instead of O(lmax), and the dynamic trip count
    serialises lanes on GPU. 1.5–100x slower than (b) on CPU, 1.1–40x on GPU.
    Rejected.

(b) **Order tables**: all orders `0..nmax` from one fixed-length `lax.scan`
    recurrence, then gather. Pure JAX: runs on CPU and GPU, differentiable, fuses
    with the surrounding code, compiles in 0.07–0.4 s (CPU) / 0.1–0.8 s (GPU). Fastest
    option at every measured point but one tiny GPU point: up to 1.3e8 evals/s on CPU
    (9–160x treams), 7e8 on the GTX 1080. Accuracy against mpmath: h_n
    (spherical, upward recurrence) max relative error 5e-15 for |z| in [1e-3, 1e3],
    n ≤ 50, better than AMOS (3.5e-13). j_n needs the downward (Miller) direction:
    upward j_n loses everything for |z| << n (relative error up to 1e243), while a
    static-start Miller ratio recurrence (start order 2 nmax + 30, used for
    |z| ≤ nmax, upward otherwise) gives 5e-15 to 9e-14. Cylindrical H_m is limited by
    the seeds H_0, H_1, not by the recurrence (spike seeds: 4e-12 vs mpmath, 6e-10
    vs treams; see Decision).

(c) **`jax.pure_callback` into scipy**: bit-compatible with treams, but CPU only (on
    GPU it round-trips through the host), no autodiff, no fusion, and 7–135x slower
    than (b) on CPU (≈ treams).
    Kept as a test oracle and debugging fallback only.

(d) **XLA FFI custom call into scipy's header-only `xsf`**: the xsf headers are not in
    the scipy wheel; they must be vendored from github.com/scipy/xsf (a git
    submodule or a pinned tarball). A minimal CPU handler (`xsf_ffi/xsf_hankel.cc`,
    30 lines) compiles with g++ 10 in 4 s and matches treams exactly (it is the same
    AMOS code). But: (1) xsf's complex Bessel/Hankel path (`xsf/amos`, `bessel.h`)
    is host-only (`std::complex`, no `XSF_HOST_DEVICE`), so nvcc cannot compile it
    for the GPU (checked with nvcc 11.2 and the CUDA 12.9 CCCL headers); a GPU
    kernel would mean porting AMOS to device code. (2) It is scalar AMOS code,
    0–40 % faster than (c), i.e. ≈ treams and 5–120x slower than (b). (3) It needs
    its own autodiff rules
    and turns treax from a pure-Python wheel into per-platform compiled wheels
    (C++ toolchain in CI, manylinux/macOS/Windows builds, jaxlib FFI ABI
    compatibility). Rejected.

## Decision
treax uses **order tables (b)** for all order-dependent special functions:
`f_table(nmax, z) -> (*z.shape, nmax + 1)` by a fixed-length recurrence (`lax.scan`)
in the numerically stable direction, and scalar treams-style wrappers `f(n, z)` that
gather from a table with a static `nmax`. No per-element loops, no callbacks and no
compiled extensions in library code. `pure_callback` to scipy/treams is allowed in
tests and benchmarks only.

Stable directions:
- y_n, h_n (spherical) and Y_m, H_m (cylindrical): upward from closed forms/seeds.
- j_n, J_m: downward ratio recurrence (Miller) with a static start order
  (2 nmax + 30 in the spike) for |z| ≤ nmax, upward for |z| > nmax, selected with
  `jnp.where`; normalised with j_0 or j_1, whichever is larger in magnitude.
- The seeds must be accurate on their own. Cylindrical H_0, H_1 need a proper
  complex-plane algorithm (the spike's power series for |z| < 14 plus Hankel
  asymptotics otherwise loses up to 4 digits near |z| = 14; relative error 4e-12
  against mpmath, 6e-10 against treams at |Im z| ≈ 3).

## Consequences
- ARCHITECTURE.md §3 is confirmed; its "pending" note is dropped.
- #22 [2.5] spherical Bessel: implement exactly the spike's scheme (upward h/y,
  Miller j with static start, `jnp.where` on |z| vs nmax). Prototype code can be
  reused from `benchmarks/spikes/e1_1_eval/strategies.py`.
- #23 [2.6] cylindrical Bessel: the order recurrence is fine; the work is in the
  seeds (J_0, J_1, Y_0, Y_1 for complex z incl. large |Im z|). Target 1e-13 relative
  against mpmath; scale by e^{-i z} (H1) to avoid overflow.
- #21 [2.4] incgamma, #27 [2.10] intkambe: order tables by fixed-length recurrence in
  the stable direction per region, same pattern.
- #28 [2.11]: `custom_jvp` on the table functions (derivative tables from the
  neighbouring orders), not autodiff through the scan.
- No C++/CUDA build in the package; treax stays a pure-Python wheel.

## Amendment (#22 [2.5], 2026-09-27)
Validating the spherical Bessel tables against mpmath for complex `z` changed two
details of the stable directions (the decision, order tables, is unchanged):

- **The region rule for j_n must include `Im z`.** "Upward for |z| > nmax" loses
  about `nmax^2 |Im z| / |z|^2` natural-log units of accuracy, because `j_n` is
  minimal along the imaginary direction: at `nmax = 60`, `z = 90 + 38i` the relative
  error is 4e-3, at `z = 300i` 3e-7. treax uses upward only where
  `|z| > nmax` **and** `nmax^2 |Im z| <= 3 |z|^2`, and Miller elsewhere with the static
  start order **`3 nmax + 30`** (`2 nmax + 30` is too short for the larger Miller
  region: 3e-13 at `|z| = 150`). Max relative error against mpmath for
  `nmax in {1, 3, 10, 20, 40, 60}`, `|z| <= 1e3`: <= 9.2e-15 (near zeros of `j_n`
  <= 1e-14 of `|h1| + |h2|`).
- **Only the decaying Hankel function may be recurred upward.** For `Im z > 0` the
  growing one (`h2 ~ e^{-iz}`, likewise `y_n`) behaves like `j_n` and its upward
  recurrence is unstable (1e16 relative error at `z = 13 + 41i`). treax recurs
  `h_s` (`h1` for `Im z >= 0`, `h2` otherwise) upward and derives
  `h_b = 2 j - h_s` and `y = -i sign(Im z) (h_s - j)`, which do not cancel. The
  same holds for the cylindrical `H_m` (#23).

The shared machinery (upward scan, Miller ratios with a static start order,
normalisation) is in `treax.special._recurrence`. Performance on CPU (i7-8700):
1e7-2e7 table entries/s, 7-37x treams (`docs/benchmarks/2.5.md`); lower than the
spike's 1e8 because every element runs both the Miller and the upward scans and the
Hankel functions also need `j_n`.
