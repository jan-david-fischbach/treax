# treax architecture

treax ports treams (Cython ufuncs over scipy/AMOS) to JAX. This document fixes the
conventions every issue must follow. Decisions and their rationale are in `docs/adr/`.

## Layers

| Layer | Package | Content | Epic |
|---|---|---|---|
| 0 special | `treax.special` | erfc/Faddeeva, exp1, incgamma, Bessel/Hankel (spherical, cylindrical), Legendre, sph_harm, pi/tau, Wigner 3j/d, Kambe integral, coordinates | E2 |
| 1 waves | `treax.special` | vector spherical harmonics, VSW/VCW/VPW, translation coefficients | E3 |
| 1 lattice | `treax.lattice` | Ewald lattice sums (1d/2d/3d, spherical/cylindrical, shifted), direct sums, geometry | E4 |
| 2 kernels | `treax.sw`, `treax.cw`, `treax.pw`, `treax.coeffs` | translation/rotation/expansion matrices, periodic kernels, Mie, Fresnel | E5 |
| 3 API | `treax.core` (re-exported from `treax`) | Material, Lattice, bases, PhysicsArray replacement, operators, TMatrix, TMatrixC, SMatrix | E6 |

Dependencies point strictly downwards. Lower layers never import higher ones.

## Conventions

### 1. The wavenumber is the leading batch axis `K` (ADR-001, decided)

* Kernels in layers 1–2 take `k` as an array of shape `(K,)` (or anything that broadcasts)
  and return arrays with a **leading** `K` axis: for example `translate(...) -> (K, N_out, N_in)`.
* Layer 0 functions are elementwise and broadcast over all leading axes, so `K` needs no
  special handling there.
* Layer 3 objects store `k0` with shape `(K,)`. Materials store ε, μ, κ with shape `(K,)` or as
  scalars (dispersion). Matrices are `(K, N, N)`. `jnp.linalg.solve` and `@` batch over `K`
  natively.
* Large `K` is processed in chunks with `treax.map_k(f, k0, ..., batch_size=...)` (a Python
  loop eagerly, `jax.lax.map` under `jit`) to bound memory; see docs/performance.md.

### 2. Static structure, dynamic data

| Static (host NumPy, hashable, fixes shapes) | Dynamic (JAX arrays, differentiable) |
|---|---|
| mode indices `l, m, pol, pidx, kz-index` | `k0`, `k`, `kpar` |
| `lmax`, `mmax`, truncation orders | positions, radii |
| Wigner-3j / Gaunt coefficient tensors | ε, μ, κ |
| lattice point sets `[-N, N]^d`, lattice vectors if not differentiated | angles |

Static quantities are computed once on the host (cache keyed by `lmax` etc.) and closed over
or passed as `equinox.field(static=True)`. They must never be JAX tracers.

### 3. Order tables (ADR-002, decided)

Functions whose cost depends on an integer order (Bessel, Legendre, incgamma, intkambe,
Wigner-d) are implemented as tables. `f_table(nmax, z)` returns `(*z.shape, nmax + 1)` by a
fixed-length recurrence (`lax.scan` or an unrolled loop). Higher layers gather the entries
they need with static index arrays. Scalar treams-compatible wrappers (`f(n, z)`) gather
from the table.

### 4. Precision and numerics (ADR-004, accepted)

* `import treax` enables `jax_enable_x64`. The reference dtypes are float64 and complex128.
* Branch cuts and the handling of `±0j` follow treams exactly. Any deviation is recorded in
  `docs/treams_discrepancies.md`.
* Invalid input: traced values give NaN, static values (orders, `lmax`, indices) raise
  `ValueError` at trace time, like treams. Test tolerances per module: `treax.testing.tol`.
* No data-dependent Python control flow. Special cases use `treax.special.safe_where` (the
  "double where" pattern), so gradients stay finite.
* Special functions get `jax.custom_jvp` rules from their analytic derivatives (E2.11).

### 5. PyTrees (ADR-003, decided)

* Layer 3 types are `equinox.Module`s and are used with plain `jax.jit`/`grad`/`vmap`
  (not `eqx.filter_jit`). Fields are changed with `eqx.tree_at`.
* Integer mode tables are static fields of type `HashableArray` (read-only NumPy with
  a cached hash). `poltype` and `modetype` are static strings. `k0 (K,)`, positions,
  material parameters and matrix data `(K, ...)` are dynamic leaves.
* Positions live in the basis as a dynamic field. Two bases are compatible when their
  modes are equal. Positions and `k0` are never compared.
* The `PhysicsArray` replacement is an explicit wrapper (`data`, `k0`, per-axis
  `basis`/`poltype`/`modetype`) with `@`, `inv`, `T`, `solve`, `+ - *` and indexing by
  sub-basis. Conflicting static annotations on contracted axes raise `ValueError` at
  trace time. There is no `__array_ufunc__` propagation.
* A new basis costs one retrace (about 0.2 s plus compile, `docs/benchmarks/e1.2.md`),
  so keep the basis fixed inside loops over continuous parameters.
* chex is used in tests: `chex.variants` for jit/no-jit, `chex.assert_shape` and
  `chex.assert_trees_all_close`.

### 6. Lattice sums (ADR-005)

* The adaptive shell loops of treams (stop when two consecutive shells change the sum by
  < 1e-10; at most 200/20/10 shells in 1d/2d/3d) are replaced by a masked sum over a
  **static** cube `[-N, N]^d`, evaluated for all `(l, m)` and all `K` at once.
* `N` is a static, hashable argument (`nshells`). If it is not given, a cheap host
  pre-pass (Gaussian-decay bound per shell, no special functions) picks it from concrete
  `k`, rounded up to a small bucket set. It may exceed treams' limits (199/19/9 shells;
  treams' 3d cap is too small at k a > ~25) up to a hard limit. If the inputs are
  traced, the fallback is treams' maximal cube, unless the caller passes
  `nshells = (n_real, n_rec)`, e.g. from `treax.lattice.estimate_nshells` on a
  representative example (ADR-005 addendum, #131).
* 3d sums and the `2 lmax` sums of translation coefficients run over shell blocks with a
  `lax.scan` over a static number of blocks (reverse-mode safe) to bound memory. No
  `lax.while_loop`: it breaks reverse-mode gradients.
* `eta = 0` reproduces treams' automatic choice (`_esum.pyx:41-56`).

## Testing strategy

1. **Golden data** from treams (`scripts/gen_golden.py` → `tests/golden/*.npz`): always
   runs in CI.
2. **Live oracle** (`@pytest.mark.oracle`): run against the installed treams, with random
   and edge inputs.
3. **mpmath** high-precision references (`treax.testing.mp_reference`, cached in
   `tests/golden/mp_*.npz`) for special functions in regions where treams or scipy are
   themselves inaccurate, plus hypothesis strategies for the delicate regions
   (`treax.testing.strategies`).
4. **Transformation variants** (`treax.testing.check_transformations`): jit/no-jit,
   `vmap` equals broadcasting, the leading `K` axis equals a loop over `k`, and `grad` is
   finite (optionally with `check_grads`).

Golden files stay below 1 MB each; `scripts/gen_golden.py --check` detects drift
against the installed treams. Details: CONTRIBUTING.md, "Writing a kernel test".
5. **Benchmarks** (`benchmarks/`): every kernel issue adds a case, including a treams
   baseline.
