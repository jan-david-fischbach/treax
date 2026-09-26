# ADR-004: Precision, tolerances, edge semantics

- Status: draft (owned by E1.3)
- Date: 2026-09-26

## Draft decisions
* x64 is enabled on import. complex128 is the reference.
* Tolerances: see `treax.testing` (`RTOL_TIGHT = 1e-12`, `RTOL_DEFAULT = 1e-9`,
  `RTOL_LATTICE = 1e-6`, `ATOL_ZERO = 4e-14`).
* NaN and inf semantics follow treams where treams is well defined (for example
  `|m| > l` → 0, as in treams).
* treams **raises** `ValueError` for invalid input (for example a non-integer incgamma
  order, or negative j). treax kernels cannot raise under jit, so they return NaN.
  API-level classes validate static inputs eagerly. `checkify` may be offered as a
  debug mode (docs/treams_discrepancies.md, D6).
* Singular points use the double-where pattern. Gradients at masked points are 0, not NaN.
* float32/complex64 support is out of scope for v1 but must not be precluded (dtypes are
  derived from the inputs, never hard-coded).
