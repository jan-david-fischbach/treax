# ADR-002: Evaluation strategy for order-dependent special functions

- Status: draft (owned by spike E1.1)
- Date: 2026-09-26

## Context
treams evaluates Bessel/Hankel functions via scipy (AMOS) per element and per order.
`jax.scipy.special` lacks complex-argument Bessel/Hankel functions, complex erfc and complex
exp1. Per-element `while_loop`s diverge between lanes on GPU.

## Options to benchmark
(a) Per-element evaluation with `fori_loop`/`while_loop` plus `vmap`.
(b) **Order tables**: compute all orders `0..nmax` in one fixed-length recurrence and
    gather (the current favourite).
(c) `jax.pure_callback` into scipy: CPU only, no GPU, no autodiff. Fallback and baseline.
(d) XLA FFI custom call to scipy's header-only C++ `xsf` library (CPU, possibly CUDA).

Measure: accuracy against mpmath and treams, compile time, and run time for
`K ∈ {1, 64, 1024}`, `N ∈ {1e2, 1e4, 1e6}` arguments and `lmax ∈ {5, 20, 50}`, on CPU and GPU.
Test functions: `spherical_hankel1` and integer-order `hankel1`.

## Decision
TBD by E1.1. Record the numbers in `docs/benchmarks/e1.1.md`.
