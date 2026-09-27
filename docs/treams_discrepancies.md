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
| D12 | scipy `erfc`/`wofz` (complex), called in `special/_integrals.pyx:49, 101-137` | (a) forms `exp(-z²)` from `(y-x)(x+y)` and `-2xy` in plain floating point, so it loses up to 7e-11 relative for large `\|z\|` near the diagonals `\|x\| ≈ \|y\|` (for example `erfc(707.1-707.1j)`); (b) signs of zero parts on the axes are not always consistent with the symmetries (`erfc(2+0j)` has `+0j`); (c) at `z = ±i∞` it returns the limit `1 ∓ i∞`, and `erfc(i·nan) = 1+nan·j` | deviate: (a) treax uses error-free products and is accurate to 1e-15 against mpmath there; (b) `Im erfc(x±0j) = ∓0` (`erfc(conj z) = conj erfc(z)`), `Im w(±0+iy) = ±0`; (c) non-finite input off the real axis gives `1+0j` or NaN (no limits). Tests: `tests/unit/test_special_erf.py::TestOracle::test_more_accurate_than_scipy_on_diagonal`, `TestEdges::test_signed_zeros`, `TestEdges::test_special_values` | open |
