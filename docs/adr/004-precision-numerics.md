# ADR-004: Precision, tolerances, edge semantics

- Status: accepted
- Issue: #16 [1.3]
- Date: 2026-09-27

## Context

treax must match treams numerically, but it evaluates the functions with different
algorithms (JAX recurrences instead of AMOS/Cephes via scipy), so bitwise agreement is
not possible. Tests need a fixed, justified tolerance per module. JAX adds two
constraints that treams does not have: kernels cannot raise on traced values under
`jit`, and `jnp.where` does not stop NaN gradients from the branch that is not taken.

Survey of treams' own test tolerances (treams `main` at 1f5d0d6, 2026-08-24):

| treams test file | comparison | tolerance |
|---|---|---|
| `tests/unit/test_{special,sw,cw,pw,tmatrix,tmatrixc,operators,core}.py` | `isclose(a, b)` (symmetric: `\|a-b\| <= rel * max(\|a\|,\|b\|)`) | rel 1e-9 |
| `tests/unit/test_special.py` incgamma | spot values | rel `EPSSQ = 4e-14` |
| `tests/unit/test_special.py` incgamma regression | `ndarrays_regression` | rtol 1e-10, atol 1e-7 |
| `tests/unit/test_special.py` intkambe | spot values | rel 1e-5 (21-term series, D4) |
| `tests/unit/test_lattice_module.py` | `isclose` | rel 1e-6 |
| `tests/unit/test_coeffs.py` | `abs(a - b) < EPSSQ` | abs 4e-14 |
| `tests/integration/test_compare_direct_sum.py` | Ewald vs direct sum | rel 1e-9, abs `EPSSQ` or `EPS = 2e-7` |

## Options

Tolerances:

1. A single global tolerance. This is simple, but either too loose for elementary
   functions or too tight for lattice sums.
2. **Per-module tolerances, capped by treams' own tolerances.** The tests use a
   tolerance that matches the difficulty of each module.

Invalid input (treams raises `ValueError`, D6):

1. **Return NaN from kernels** (as scipy ufuncs do for out-of-domain arguments).
   This works under `jit`, `vmap` and `grad`.
2. `jax.experimental.checkify` inside every kernel. This changes the signature
   (it returns an error value) and adds overhead to every call.
3. **Eager validation at the API level.** Static inputs (orders, `lmax`, mode indices,
   3j arguments) are host values, even under `jit`, so they can be checked with an
   ordinary Python `raise` at trace time.

## Decision

### Precision

* `import treax` enables `jax_enable_x64`. float64/complex128 is the reference.
* Dtypes are derived from the inputs (`jnp.result_type`), never hard-coded, so that
  float32/complex64 can be added later. float32 is out of scope for v1 and untested.
* Branch cuts and the handling of `±0j` follow treams. Every deviation goes in
  `docs/treams_discrepancies.md` with a test.

### Tolerances (`treax.testing`)

| constant | value | use |
|---|---|---|
| `RTOL_TIGHT` | 1e-12 | closed forms and short recurrences (`special` default) |
| `RTOL_DEFAULT` | 1e-9 | treams' own `isclose` default. Used for order recurrences, waves, translation coefficients and layers 2–3 |
| `RTOL_LATTICE` | 1e-6 | lattice sums (treams `test_lattice_module.py`) |
| `ATOL_ZERO` | 4e-14 | floor for entries that vanish (treams `EPSSQ`) |
| `ATOL_DIRECT_SUM` | 2e-7 | Ewald vs direct sum only (treams `EPS`) |

`treax.testing.TOLERANCES` maps each module to its **loosest allowed** `Tol(rtol, atol)`.
`tol("special.bessel")` returns the entry, and falls back to the parent package:

```python
assert_allclose_c(actual, expected, **tol("special.bessel"))
```

Rules:

* Use the tightest tolerance that passes. The module entry is a ceiling, not a target.
* Loosening beyond the module entry needs a comment in the test and an entry in
  `docs/treams_discrepancies.md` (for example intkambe, where treams itself is only
  accurate to 1e-5, D4). In that case compare against mpmath at the module tolerance
  and against treams at the looser one.
* `assert_allclose_c` uses NumPy's asymmetric definition `|a - d| <= atol + rtol * |d|`
  with the treams or mpmath value as `d`. NaN and inf positions must coincide.
* New modules add their entry to `TOLERANCES` in the PR that creates them.

### NaN/inf semantics and invalid input

* **Dynamic (traced) invalid input → NaN**, never an exception. Genuine poles return
  `inf` or complex `inf` like treams. Where treams returns a finite limit (for example
  0 for `|m| > l`), treax returns the same limit.
* **Static invalid input → `ValueError` at trace time.** Integer orders, `lmax`, mode
  index arrays, Wigner 3j arguments and lattice dimensions are host values (ARCHITECTURE
  §2). Kernels and API classes check them with plain Python and raise the same
  `ValueError` as treams. This happens even inside `jit`, because it runs during tracing.
  Layer-3 constructors (bases, `Material`, `TMatrix`) validate all their static fields
  eagerly.
* **No built-in `checkify`.** Users who want runtime errors for NaN-producing dynamic
  inputs wrap the call themselves:
  `checkify.checkify(f, errors=checkify.float_checks)`, or they set
  `jax.config.update("jax_debug_nans", True)`. This is documented in the user guide
  (#66). Kernels must therefore not produce NaN on valid input, even in masked
  branches. The double-where pattern below ensures this.

### Gradient safety

* Singular or undefined branches use the **double-where** pattern through
  `treax.special.safe_where(cond, f, x, fallback, safe_x=1.0)`: `f` is evaluated at
  `where(cond, x, safe_x)`, so its derivative at masked entries is finite and the
  gradient there is the gradient of `fallback` (0 for a constant).
  `treax.special.safe_div(a, b, fallback=0.0)` is the special case for `b == 0`.
* A plain `jnp.where(cond, f(x), fallback)` over a function that is singular on the
  masked set is a bug. It returns NaN gradients (see the test in
  `tests/unit/test_special_misc.py`).
* Gradients at genuine poles are allowed to be inf or NaN. Gradients at points that are
  only masked for implementation reasons (removable singularities, `x = 0` in
  `sin(x)/x`, the origin in coordinate transforms) must be finite and correct. The
  kernel tests check finite gradients with `treax.testing` (#11).
* Special functions get `jax.custom_jvp` rules from analytic derivatives (#28). These
  rules must also use `safe_where` at their own singular points.

## Consequences

* Kernel issues use `tol("<module>")` instead of hand-picked numbers. #11 builds
  `check_transformations` on top of this.
* #18 [2.1] no longer needs to add `safe_where`/`safe_div`. It keeps `ipow`,
  `factorial_ratio_sqrt` and `csqrt`.
* #68 [7.7] records D6 as decided: NaN for dynamic input, `ValueError` for static input.
* ARCHITECTURE.md §4 points here.
