# ADR-005: Static truncation of lattice sums

- Status: accepted
- Issue: #17
- Date: 2026-09-27

## Context
treams' Ewald sums loop over cube shells `max_i |n_i| = s` and stop when the sum changed
by < 1e-10 (absolute) over the last two shells, with at most 200/20/10 shells in
1d/2d/3d (`lattice/_esum.pyx`, for example L534-554, `range(start, 20)`); points are
enumerated by `cubeedge_next` (`_misc.pyx:56-78`). Truncation is silent. The largest
cubes are therefore `[-199, 199]` (399 points), `[-19, 19]^2` (1521) and `[-9, 9]^3`
(6859; the draft of this ADR said 21^3, which is wrong). JAX needs static shapes, and
treax needs reverse-mode gradients with respect to `k` and `kpar` (ADR-004).

Spike E1.4 prototyped `realsumcw2d` and `recsumcw2d` for all `l in [-10, 10]` and a
`K` axis at once (`benchmarks/spikes/e1_4_lattice/`), with treams' `intkambe` and
`incgamma` via `jax.pure_callback` (plus analytic `custom_jvp`). Full numbers:
[`docs/benchmarks/e1.4.md`](../benchmarks/e1.4.md). Summary (CPU, K = 100, lmax = 10):

| | (a) cube N=19 | (b) pre-pass | (c) while_loop |
|---|---|---|---|
| accuracy vs treams (max err / max_l \|S\|, k in [0.3, 30]) | <= 1.6e-14 | <= 1.6e-14 | <= 1.7e-14 |
| `recsumcw2d`, k in [0.3, 3]: time / compiled memory | 45 ms / 52 MiB | 9.3 ms / 7.7 MiB (N=7) | 31 ms / 5.3 MiB |
| `recsumcw2d`, k in [0.3, 30] | 58 ms / 52 MiB | 57 ms / 42 MiB (N=17) | 100 ms / 5.3 MiB |
| `realsumcw2d` (surrogate intkambe), k in [0.3, 30] | 36 ms / 52 MiB | 7.0 ms / 7.7 MiB (N=7) | 21 ms / 5.3 MiB |
| reverse mode w.r.t. k, kpar | yes (FD agreement 1e-6 to 1e-10) | yes (same) | **no** (`ValueError`) |
| 3d spherical, surrogate summand, M = 121 | 1.37 GB, 0.55 s | 146 MB, 49 ms (N=4); 981 MB, 0.37 s (N=8) | 389 MB, 0.76 s (all 10 shells) |

treams itself takes 0.32-0.46 s (rec) and 27-34 s (real) for the same K = 100 x 21
values.

## Options
(a) **Fixed maximal cube plus mask.** Simple and differentiable, but it always pays for
    treams' worst case: 1521 points in 2d, 6859 in 3d. Compiled memory scales as
    `K * P * M * 16 B`: 52 MiB for 2d cylindrical, 1.37 GB for 3d spherical at
    lmax = 10 (measured with a surrogate summand), ~5 GB for the `2 lmax = 20` sums
    that translation coefficients need (estimate: x 441/121). Rejected as the default,
    kept as the fallback when k is not concrete.
(b) **Host pre-pass, then a static N.** A cheap log-bound of the largest summand on
    each shell (Gaussian decay `exp(-(k rho eta)^2/2)` in real space,
    `exp(-(beta^2-1)/(2 eta^2))` in reciprocal space, both with the `|l|` power
    prefactor) picks the first shell N after which every shell is below
    `1e-10 * 1e-3`, plus one, maximised over K and capped at treams' limit. The
    pre-pass costs < 1 ms on the host and needs no special functions. Measured N: 7
    for k up to 3 and for all real-space sums; 17 for the reciprocal sum when k reaches
    30 (eta is clamped at `0.125 sqrt(2 pi)` for `k sqrt(A) > 8`, so the reciprocal sum
    needs `|G| ~ 2.4 k`). The kernel is then a plain masked sum: differentiable,
    vmappable, as accurate as (a). Cost: one retrace per distinct N, and N is set by
    the largest k in the batch.
(c) **Shell-blocked `while_loop`** with treams' stopping rule. Smallest memory
    (one shell of `8 s` points at a time), but reverse mode fails
    (`Reverse-mode differentiation does not work for lax.while_loop`), the batched
    stopping rule waits for the slowest (k, l), and the padded shells make it slower
    than (b) for the same work (100 ms vs 57 ms). Forward mode (jvp) would work.
    Rejected.

## Decision
**(b): host pre-pass that picks a static shell count, then a masked sum over the static
cube `[-N, N]^d`.**

1. `treax.lattice` computes the point set on the host from `nshells` (static,
   hashable). Public functions take an optional static `nshells`; if it is `None`, a
   host pre-pass (`lattice.choose_nshells(k, kpar, a, r, eta, lmax, tol=1e-10)`) picks
   it from concrete `k`. If `k` is a tracer (inside the user's `jit`/`grad` over k),
   the pre-pass cannot run: use treams' maximum (option (a)) and document that users
   should pass `nshells` (or call the pre-pass outside `jit`) for speed.
2. N is rounded up to a small bucket set (`{2, 3, 4, 6, 8, 12, 16, max}`) so the number
   of distinct compilations stays small; it is capped at treams' limits
   (199/19/9). Near the cap, treax is at least as accurate as treams (it sums
   whole shells for every (k, l) instead of stopping early per element).
3. For 3d and for the `2 lmax` sums of the translation coefficients, the static sum is
   evaluated in shell blocks with `lax.scan` over a **static** number of blocks
   (reverse-mode safe, `jax.checkpoint` on the block body) so memory is
   `O(K * block * M)` instead of `O(K * P * M)`; 1d and 2d cylindrical sums use a single
   block. Large K is chunked with `lax.map(batch_size=...)` as in ARCHITECTURE §1.
4. `eta = 0` reproduces treams' automatic choice (`_esum.pyx:41-56`); it is computed
   from `k` in JAX (differentiable) and also used by the pre-pass on the host.
5. Differences to treams are documented, not bugs: treams stops per (k, l) at an
   absolute 1e-10, which for `|S| ~ 1e11-1e17` (lmax = 10, small k) is below float
   resolution, so its effective truncation is "until the sum stops changing". Tests
   compare with rel 1e-12 against `max_l |S|` per k (the spike saw <= 2e-14).

## Consequences
- ARCHITECTURE.md §6 is updated to this decision.
- #38/#39/#40/#41 (E4 lattice sums): implement the pre-pass in one helper, the shell
  point sets as cached host NumPy keyed by (dim, nshells), and a shared masked-sum /
  shell-block-scan kernel; the per-dimension summands plug into it. Tests need a
  "large k" case (reciprocal N near the cap) and a traced-k case (fallback to (a)).
- The spike's special functions are callbacks; E2 (#14, ADR-002: pure-JAX order tables
  with static `lmax`) replaces them. This does not change the decision: `N` only sets the
  number of lattice points, and the table kernels are evaluated on the static `(K, P, M)`
  grid like the callbacks. The spike's
  `custom_jvp` rules are reusable: `dI_n/dx = -x I_{n+2}`,
  `dI_n/deta = -eta^n exp(-x^2 eta^2/2 + 1/(2 eta^2))`, `dGamma(0,z)/dz = -e^{-z}/z`.
- treams' 3d cap of 9 shells is likely too small for the reciprocal sum at large
  `k * a` (the 2d reciprocal sum needed 16 shells at k a = 30). Not verified in 3d;
  the treams-compatible cap stays, and a follow-up should check it.
