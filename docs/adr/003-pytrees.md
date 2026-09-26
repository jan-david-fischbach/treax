# ADR-003: PyTree data structures

- Status: draft (owned by spike E1.2)
- Date: 2026-09-26

## Context
treams' high-level layer builds on `AnnotatedArray`/`PhysicsArray`, a numpy subclass with
per-axis annotation dicts and `__array_ufunc__` propagation (`util.py:484`,
`_core.py:1198`). JAX arrays cannot be subclassed, and jit needs a clear split between
static and dynamic data.

## Direction (user decision)
equinox (`eqx.Module`, `eqx.field(static=True)`) for the data types; chex for testing.

## Questions for the spike
* How to represent a PhysicsArray: a wrapper Module holding `data: Array (K, ...)` plus
  per-axis static basis metadata, and which operations it supports (`@`, `inv`, `solve`,
  indexing by modes).
* Static mode indices must be hashable (tuples or NumPy arrays wrapped in a hashable
  container). Measure the retrace cost when bases change.
* Positions are dynamic (they are differentiable), but they are part of a treams basis.
  Where do they live?

## Decision
TBD by E1.2.
