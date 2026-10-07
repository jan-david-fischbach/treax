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
| 3d spherical, surrogate summand, M = 121 (real summand: see below) | 1.37 GB, 0.55 s | 146 MB, 49 ms (N=4); 981 MB, 0.37 s (N=8) | 389 MB, 0.76 s (all 10 shells) |

treams itself takes 0.32-0.46 s (rec) and 27-34 s (real) for the same K = 100 x 21
values.

A follow-up run (`esum_nd.py`, `accuracy_nd.py`, `edge.py`, `cost3d.py`) added treams'
`realsumcw1d`/`recsumcw1d` and `realsumsw3d`/`recsumsw3d` with the real summands, the
ADR's own kernel (s) (static cube in blocks, `lax.scan` + `jax.checkpoint`) and the
bucket rounding (b'):

| | (a) cube | (b) pre-pass | (b') bucketed | (c) while_loop | (s) scan |
|---|---|---|---|---|---|
| 1d cw accuracy vs treams, k in [0.3, 30] (real / rec) | 0 / <= 3.0e-13 | 0 / <= 3.0e-13 | 0 / <= 3.0e-13 | 3.9e-16 / <= 2.4e-13 | 0 / <= 2.5e-13 |
| 3d sw accuracy vs treams, k in [0.3, 10] | <= 3.8e-15 | <= 4.1e-15 | <= 3.8e-15 | <= 5.7e-15 | <= 1.1e-14 |
| Wood anomaly (beta = 1), rec 1d/2d/3d | <= 7.0e-15 | <= 7.2e-15 | - | <= 6.9e-15 | - |
| 3d `recsumsw3d`, real summand, K = 100, k in [0.3, 10]: time / compiled memory | 2.6 s / 1.62 GB (N = 9) | as (b') (N = 7) | 1.85 s / 1.16 GB (N = 8) | 5.0 s / 470 MB | 1.79 s / 75 MB (N = 8, 16 blocks) |
| 3d rec, reverse mode, K = 8: time / compiled memory | 6.7 s / 8.0 GB (N = 8) | same | same | fails | 7.3 s / 1.07 GB (8 blocks) |

(1d rec errors of 1e-13 are the same for the 199-shell cube, so they come from the
evaluation of the `_reccw1d` n-sum, not from truncation.) Two findings change details
of the decision below: treams' 3d cap of 9 shells is too small for the reciprocal sum
from k a ~ 25 (at k a = 30 treams is off by 7.5e-7 relative; 16 shells are needed), and
the original bucket set, which stopped at 16, jumps to 199 in 1d. Details:
[`docs/benchmarks/e1.4.md`](../benchmarks/e1.4.md#1d-and-3d-with-the-real-summands).

## Options
(a) **Fixed maximal cube plus mask.** Simple and differentiable, but it always pays for
    treams' worst case: 1521 points in 2d, 6859 in 3d. Compiled memory scales as
    `K * P * M * 16 B`: 52 MiB for 2d cylindrical, 1.37 GB for 3d spherical at
    lmax = 10 (surrogate summand; 1.62 GB with the real `recsumsw3d` summand), ~5 GB
    for the `2 lmax = 20` sums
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
2. N is rounded up to a small bucket set (`{2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96,
   128, cap}`; the spike's first set stopped at 16, which in 1d jumps to 199) so the
   number of distinct compilations stays small: measured 3-5 per sum over 200 random k
   batches, at most 1.73x the points of the unrounded N and no loss of accuracy. treams'
   limits (199/19/9) are the fallback of (a), but the pre-pass is **not** capped at them:
   in 3d the reciprocal sum needs 16 shells at k a = 30, where treams' 9 shells give a
   relative error of 7.5e-7. The pre-pass may go up to a hard limit (proposal: 199/39/24
   shells) and treax is then more accurate than treams. The maintainer accepted this
   deviation on #17; it is entry D12 in `docs/treams_discrepancies.md`, and its test is
   added with the 3d reciprocal sum in #40 (and #39). Near the treams cap, treax is at least as accurate as
   treams (it sums whole shells for every (k, l) instead of stopping early per element).
3. For 3d and for the `2 lmax` sums of the translation coefficients, the static sum is
   evaluated in shell blocks with `lax.scan` over a **static** number of blocks
   (reverse-mode safe, `jax.checkpoint` on the block body) so memory is
   `O(K * block * M)` instead of `O(K * P * M)`; 1d and 2d cylindrical sums use a single
   block. Large K is chunked with `lax.map(batch_size=...)` as in ARCHITECTURE §1.
   Prototyped in the spike (blocks of equal size of the shell-sorted cube, the last one
   padded and masked): same result as the unblocked cube (<= 1.1e-14 vs treams),
   same run time, compiled memory divided by the number of blocks (3d rec, K = 100:
   1164 MB -> 75 MB with 16 blocks), and reverse mode works (gradient equal to the
   cube's to 4e-15, 1.4e-10 vs finite differences) at 1/8 of the cube's gradient
   memory. Blocks matter even more for gradients than for the forward pass: the
   unblocked 3d gradient needs 8 GB at K = 8. The 2d spherical sums should also use
   blocks.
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
- treams' 3d cap of 9 shells is too small for the reciprocal sum at large `k * a`
  (verified: 7.5e-7 relative error at k a = 30, exact to 1e-15 up to k a = 20). treax
  lets the pre-pass exceed it (decision 2); tests against treams at large k a in 3d
  must use k a <= 20 or compare with a treax reference with more shells.
- Deferred to E4 (not measured in the spike; they use the same point sets and kernels,
  so they are not expected to change the decision): treams' `_shift` variants of the
  1d sums (off-axis shift), the 2d spherical sums (`{real,rec}sumsw2d`) with the real
  summand, and the real-space 3d timing with the real `intkambe` (the spike used a
  pure-JAX stand-in; the treams callback costs about 4 us per value, and E2's tables
  replace both). They are tracked as comments on #39 [4.3], #40 [4.4] and #43 [4.7].
- `lmax > 10` was not benchmarked. The maintainer decided on #17 that this is not
  needed yet; it is to be considered at the end of treax development (tracked on
  #65 [7.4]). Memory grows with the number of modes `M = (lmax + 1)^2`, which the
  shell-block scan (decision 3) bounds.

## Addendum (#131): traced lattice inputs and user shell counts

Decided 2026-10-02 (#131). The fallback to treams' cap for traced inputs is correct, but
it made gradients with respect to the lattice and `kpar`, and `vmap` over `kpar`, slow
and memory hungry. The original wording ("if `k` is traced") also became wider: `kpar`,
the lattice vectors, the origins and cylindrical `kz` may now be traced as well.

1. **Traced inputs.** The lattice dimension comes from the shape of `a`; `kpar`, `a` and
   the shifts are dynamic arguments of the jitted sum cores (they already were at layer
   1). The kernels and operators no longer convert them on the host:
   `sw.translate_periodic`, `cw.translate_periodic`, `expandlattice`,
   `latticeinteraction`, `TMatrixC.from_array`, `SMatrices.from_array`, `plane_wave`
   (partial basis) and `Lattice(lattice)` with an unchanged alignment.
2. **User shell counts.** `nshells` is `(n_real, n_rec)` (or one count for both) in the
   `lsum*_table` sums, the `*_periodic` kernels, `expandlattice`, `latticeinteraction`
   and `TMatrixC.from_array`. A given count is used as is, also for concrete inputs.
3. **Representative-example estimate.** `treax.lattice.estimate_nshells(fn, *args)`
   records the pre-pass of every lattice sum that `fn` reaches. The sums are skipped:
   they return zeros of the right shape from `jax.eval_shape`. It returns the maximum
   per part, already bucketed. `fn` is traced once under `jit` with its array
   arguments abstract. Its result is dropped and the program returns the pre-pass
   inputs of the sums instead, so XLA keeps only their computation; the pre-passes
   then run on the host. Sums inside `vmap` or loops, whose inputs cannot leave
   that trace, send them to the host with `io_callback` instead. Host callbacks need
   a CPU device, which `JAX_PLATFORMS=cuda` does not create; without one, such sums
   take treams' cap, as before. Functions that need concrete values fall back to the
   eager run. Running `fn` eagerly (the first version) dispatched the whole model op
   by op: 15-30 s on the CPU and about 30 s on the GPU for the qBIC and array
   benchmarks, against 1-2 s traced. Recording
   wraps the whole user computation instead of re-deriving the sum arguments
   (`l_out + l_in`, origin differences, `k_rho` per `kz`, variant). This keeps it exact
   for every path, including future ones. The user picks the extremes of the
   parameter range and may add a margin; treax does not check the counts under `jit`.
4. **Cylindrical `kz`.** Concrete 1-d `kz` keep the host grouping by
   `(kz, pol, origins)`, so concrete performance is unchanged. Traced or K-dependent `kz`
   evaluate one sum per source mode and destination origin and mask the pairs with
   unequal `kz` (`jnp.where`). This costs more sums (about `2 mmax + 1` times for one
   origin), but `kz` and `kpar` can then be differentiated.
5. **Gradients.** The spherical summand now uses `theta = arctan2(rho_xy, z)` and
   `phi = 0` on the z axis. `arccos(z / rho)` and `arctan2(0, 0)` gave `inf * 0 = NaN`
   for points on the axis, for example the origin of a 2d lattice with an out-of-plane
   shift, once the lattice is differentiated. Tests:
   `tests/unit/test_lattice_traced.py` (finite differences, `vmap` against loops, one
   compilation per sweep, traced against concrete within `RTOL_LATTICE`).
