# ADR-003: PyTree data structures

- Status: accepted
- Issue: #15
- Date: 2026-09-27

## Context
treams' high-level layer builds on `AnnotatedArray`/`PhysicsArray`, a NumPy subclass
with per-axis annotation dicts and `__array_ufunc__` propagation (`util.py:484`,
`_core.py:1198`). Conflicting annotations only warn (`util.py:298`). A basis holds both
the integer mode table and the float positions of its origins, and basis equality
compares both (`_core.py:185`). JAX arrays cannot be subclassed, and `jit` needs a
clear split between static data (hashed into the cache key, fixes shapes) and dynamic
data (traced, differentiable). The user chose equinox for the data types and chex for
testing.

Measurements (`docs/benchmarks/e1.2.md`, script `benchmarks/spikes/e1_2_pytrees/`):

* No retrace for new `k0` values, new positions, or a basis rebuilt with the same
  modes. A retrace happens for new modes, a new `K` or a new dtype.
* A retrace of a toy cluster interaction solve costs 0.2 to 0.27 s (trace + lower +
  compile), nearly independent of N from 12 to 480 modes. The cached call costs
  0.5 ms (N=12) to 0.5 s (N=480, K=16).
* Tuples of ints cost O(N) to hash or compare (1 to 3 ms at N=10^5). A hashable wrapper
  around a read-only NumPy array hashes in 1.5 µs and compares an equal copy in 120 µs
  at N=10^5.
* jit dispatch at a cache hit: 14 µs when the same basis object is passed again (both
  options, any N). With an equal but new object: 1.1 ms (tuples) vs 0.15 ms (wrapper)
  at N=10^5. `eqx.filter_jit` adds about 40 µs per call over `jax.jit`.
* Reverse-mode gradients w.r.t. positions and `k0` match finite differences.

## Options

**Static mode indices**
1. Tuples of Python ints. Simple, and no custom class. Hash and `==` are O(N) and
   slow (1 to 3 ms at 10^5 modes). Indexing needs a conversion back to NumPy every time.
2. **`HashableArray`**: a read-only copy of a NumPy array with its hash cached at
   construction, and `==` with an identity fast path, then `np.array_equal`. O(1) hash,
   and NumPy is available directly for static index computations.
3. NumPy arrays directly as static fields. Not hashable, so it is not possible.

**Where positions live**
1. **In the basis, as a dynamic field** (`SphericalWaveBasis(modes: static,
   positions: Array)`). Keeps treams' API (`basis.positions`,
   `SphericalWaveBasis.default(lmax, nmax, positions)`), and a basis is a small PyTree.
   Its cost: positions are not compared in metadata checks (they may be tracers), and a
   matrix annotated with the same basis on two axes holds two position leaves. A
   cotangent w.r.t. the whole array PyTree is then split between them. Gradients
   w.r.t. positions passed as a function argument are unaffected.
2. A static-only basis, with positions as a separate field of the owning object
   (TMatrix, PhysicsArray). One leaf per object and a purely static basis, but it
   breaks treams' API and every operator has to pass positions alongside the basis.
   Trace behaviour is identical (measurement E).

**PhysicsArray**
1. Port `__array_ufunc__`/`__array_function__` propagation onto a wrapper. Large,
   implicit, and hard to make trace-safe.
2. **An explicit wrapper Module** with a small set of operations (`@`, `inv`, `T`,
   `solve`, `+ - *`, and indexing by modes) that check and propagate metadata
   explicitly.

**jit entry point**
1. `eqx.filter_jit`: also accepts non-array leaves, but costs about 40 µs per call.
2. **`jax.jit`**: works directly, because every dynamic field holds an array (or
   `None`).

## Decision
* Layer-3 types are `equinox.Module`s. Everything that fixes shapes or index structure
  is `eqx.field(static=True)`: integer mode tables, `poltype`, `modetype`, and
  later the truncation orders and lattice point sets. Continuous quantities are
  dynamic leaves: `k0 (K,)`, positions, material parameters, and matrix data
  `(K, *shape)`.
* Mode tables are `HashableArray` (option 2, in `treax.core._types`): an `(N, 4)`
  int table with columns `pidx, l, m, pol` for spherical waves. Accessors `basis.l` etc. return host
  NumPy views, so all index arithmetic stays on the host.
* **Positions live in the basis as a dynamic field** (option 1). A basis is compatible
  with another if the *modes* are equal. Positions are data and are not checked, just
  as `k0` is not checked.
* `PhysicsArray` is an explicit wrapper Module: `data (K, *shape)`, `k0 (K,) | None`,
  and per-axis `basis` (a tuple of bases or `None`; a PyTree), `poltype` and `modetype`
  (static tuples). Annotations cover the axes after `K`. `@`, `solve`, `+`, `-` and `*`
  merge the static annotations of the contracted (or aligned) axes. `None` is a
  wildcard, and a conflict **raises `ValueError` at trace time**, where treams only
  warns. `inv` and `T` swap the annotations. Indexing takes one sub-basis per axis and
  gathers with static indices computed on the host, so it works under `jit`.
* `TMatrix` subclasses `PhysicsArray` with `modetype = ("singular", "regular")`.
  Results of operations are plain `PhysicsArray`s, as `relax` does in treams.
* Transformations use plain `jax.jit`/`jax.grad`/`jax.vmap` on the Modules. Changing a
  field uses `eqx.tree_at`, and `eqx.filter_*` is not needed.
* Skeleton: `src/treax/core/_types.py`. Tests: `tests/unit/test_core_types.py`. The
  bases live in `core/_bases.py` (#53) and `HashableArray` in `core/_util.py`.

## Consequences
* A new basis (new modes) costs one retrace (about 0.2 s plus compile growth for real
  kernels). Workflows must keep the basis fixed while they iterate over k0, positions
  or materials. Sweeps over `lmax` recompile once per value.
* Callers that rebuild equal bases on every call pay an `np.array_equal` per call (not
  a retrace). Hot loops should reuse the basis object.
* Operators (#55) compute static index structures (pidx block masks, `l, m`
  selections, Wigner tables) from `basis.modes` on the host, and dynamic quantities from
  `basis.positions`. Operators that need positions of two bases (translate, expand)
  take them from both bases. They never compare them.
* Metadata errors surface at trace time as Python exceptions, which is stricter than
  treams. Differences are recorded in `docs/treams_discrepancies.md` by #54.
* Other bases (cylindrical, plane wave, #53) follow the same pattern: a `HashableArray`
  table of the integer indices (`m`, `pol`, `pidx`, diffraction orders). Continuous
  per-mode labels (cylindrical `kz`, plane-wave `kx, ky, kz`) are dynamic fields
  of shape `(N,)` or `(K, N)`.
* The code in `_types.py` is split by #53 (`core/_bases.py`), #54
  (`core/_physicsarray.py`) and #57 (`core/_tmatrix.py`).
