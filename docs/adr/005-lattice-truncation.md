# ADR-005: Static truncation of lattice sums

- Status: draft (owned by spike E1.4)
- Date: 2026-09-26

## Context
treams' Ewald sums loop over cube shells `[-i, i]^d` until the sum changes by < 1e-10
(absolute) over two shells, with at most 200/20/10 shells in 1d/2d/3d
(`lattice/_esum.pyx`, for example L534-554). Truncation is silent. JAX needs static shapes.

## Options
(a) Fixed maximal cube plus mask: simple, but costs up to 21^3 = 9261 points in 3d per
    (k, l, m, r).
(b) Host-side pre-pass estimating the required N from eta, k and the lattice, then jit with
    a static N (retraces when N changes).
(c) Shell-blocked `while_loop` over precomputed shells (dynamic trip count, no autodiff
    through the reverse loop).

Measure the accuracy against treams and the memory/time for 1d, 2d and 3d with
`lmax = 10` and `K = 100`.

## Decision
TBD by E1.4.
