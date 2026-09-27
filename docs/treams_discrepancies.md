# treams quirks, bugs and deliberate deviations

The entries below were found while surveying treams 0.4.7 for the port. Each entry
records what treams does, the decision for treax (**reproduce** or **deviate**), and the
test that pins the behaviour. The decisions are owned by issue [#68](https://github.com/jan-david-fischbach/treax/issues/68) [7.7]. Kernel issues add
entries when they find new cases.

| id | where (treams) | treams behaviour | treax decision | status |
|---|---|---|---|---|
| D1 | `special/_waves.pyx:234-262` `vsw_N`, `vsw_rN` at l = 0 | `vsw_N(0,0,...)` returns 0, but `vsw_rN(0,0,...)` returns NaN (it evaluates `spherical_jn(-1, x)`). Verified. | deviate: return 0 for both (no l = 0 vector wave) | open |
| D2 | `cw.pyx:230` `_crotate` | condition `(pol == qol) and (pol == 0 or qol == 1)` looks suspicious but is redundant (pol == qol ∈ {0, 1}), so it is harmless | reproduce (no issue) | reviewed |
| D3 | `special/_integrals.pyx:18` `incgamma` | real dtype with negative z and half-integer n gives NaN (real sqrt); complex input gives the value. Verified: `incgamma(0.5, -2.0)` → nan | reproduce (real in → real out, NaN), document | open |
| D4 | `special/_integrals.pyx:55-95` `_intkambe_m1/_m3` | the series is truncated at a fixed 21 terms (TODO in the source); accuracy drops for small η | deviate: choose the term count from the static parameter range and validate against mpmath | open |
| D5 | `special/_waves.pyx:457-565` `tl_vsw_*` | l = 0 or λ = 0 raises `ZeroDivisionError`. Verified | deviate: return 0 (l = 0 is never part of a basis) | open |
| D6 | everywhere | invalid input (non-(half-)integer incgamma order, negative j in wigner3j, l < 0 in wignersmalld) **raises `ValueError`**. Verified | deviate for traced input: kernels cannot raise under jit, so return NaN (users may wrap with `checkify`). Reproduce for static input (orders, indices): raise `ValueError` at trace time. See ADR-004 | decided (ADR-004) |
| D7 | `lattice/_esum.pyx:41-56` `_check_eta` | the automatic η uses `|vol|^(2/3)` in 3d (dimensionally L²) and clamps `|res| < 0.125` | reproduce exactly (numbers must match), document | open |
| D8 | `lattice/_esum.pyx` shell loops | returns a silently truncated sum if not converged after 200/20/10 shells (1d/2d/3d), using an absolute tolerance of 1e-10 | deviate: static truncation per ADR-005, plus an optional convergence diagnostic output | open |
| D9 | `special` `sph_harm` | uses `scipy.special.sph_harm`, which is deprecated after scipy 1.15; treams pins `scipy<1.17` | the oracle extra pins `scipy<1.17`; treax does not depend on scipy at runtime | reviewed |
| D10 | `special/_wignerd.pyx:132` | θ is negated internally to follow the Wikipedia/Varshalovich convention | reproduce the convention | open |
| D11 | `util.py:298-321` `AnnotationSequence.match`, used by `@`/`solve` on `PhysicsArray` (`_core.py:1198`) | conflicting annotations (basis, poltype, modetype ...) on contracted axes only emit an `AnnotationWarning`, and the computation goes on | deviate: conflicting **static** metadata raises `ValueError` at trace time; `None` matches anything; dynamic data (`k0`, positions) is not compared (ADR-003). Test: `tests/unit/test_core_types.py::TestPhysicsArray::test_matmul_metadata_check`, `test_solve_metadata_check` | open |
| D12 | `lattice/_esum.pyx` shell loops (`range(start, 200/20/10)`), with D8 | the loops stop at 199/19/9 shells in 1d/2d/3d. In 3d this cap is too small for the reciprocal sum from k·a ≈ 25: at k·a = 30 treams is off by 7.5e-7 relative (exact to 1e-15 up to k·a = 20), and 16 shells are needed. Verified in spike E1.4 (`docs/benchmarks/e1.4.md`, "treams' 3d cap of 9 shells at large k a") | deviate: the host pre-pass of ADR-005 may pick more shells than treams' caps, up to a hard limit (proposed 199/39/24 shells in 1d/2d/3d), so treax can be more accurate than treams at large k·a. treams' caps stay the fallback when k is traced. Oracle tests in 3d use k·a <= 20 or a treax reference with more shells. Accepted by the maintainer on #17. Test: to be added in #40 [4.4] (3d reciprocal sum at k·a = 30 vs a treax reference with more shells) and #39 [4.3] | decided (ADR-005) |
