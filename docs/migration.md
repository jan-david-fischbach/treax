# Migrating from treams

treax keeps treams' names and semantics where it can. The differences come from JAX
(arrays are immutable, programs are traced and compiled) and from the wave number
batch axis. Each deviation is recorded with its reason and test in the
[discrepancy log](treams_discrepancies.md) (entries `Dnn`).

## Wave numbers are an axis

| treams | treax |
|---|---|
| `TMatrix.sphere(lmax, k0, ...)` for one `k0`, loops for a spectrum | `k0` scalar or `(K,)`: one `TMatrix` with data `(K, N, N)` |
| `tm.xs_ext_avg` is a float | a `(K,)` array |
| `tms = [TMatrix(...) for k0 in k0s]`, `io.load_hdf5` returns an object array | one K-batched `TMatrix`; `treax.io.load_hdf5` flattens parameter axes into `K` (D40) |
| `Material(eps)` with a scalar | `eps` scalar or `(K,)` (dispersion); only tuples/lists are unpacked into `(eps, mu, kappa)` (D30) |
| `material.ks(k0)` shape `(2,)` | `(K, 2)` |
| tangential wave vector `kpar` per object | also one per wave number: `(K, 2)` arrays or tuples of `(K,)` components |

A single wave number is `K = 1`; results keep the axis (`tm.xs_ext_avg[0]`).

## Arrays and annotations

`PhysicsArray` is an explicit wrapper (`data`, `k0`, per-axis `bases`, `poltypes`,
`modetypes`, `materials`, `lattices`, `kpars`) instead of a NumPy subclass (D33):

- Supported operations: `@`, `treax.solve`, `+ - * /`, `-x`, `conj()`, `inv`, `T`,
  indexing by sub-bases, slices, index arrays or masks. Use `.data` for anything else.
- Reading `p.basis`, `p.material`, ... gives one value if all axes agree, else the
  per-axis tuple, like treams.
- Conflicting annotations on contracted axes **raise** `ValueError` (treams only warns).
  Positions are never compared.
- Plain operands of `@` have no `K` axis.
- Results of operators (`tm.rotate(...)`, `tm.translate(...)`, `tm.expand(...)`) are
  `PhysicsArray`s; `interaction.solve()`, `latticeinteraction.solve()` and indexing a
  T-matrix with a sub-basis return T-matrices (D37).
- JAX arrays do not compare with lists (`arr == [1, 2]` raises): use `np.asarray`.

## Bases

The integer labels (`pidx`, `l`, `m`, `pol`) are static and fix the shapes; continuous
labels (cylindrical `kz`, plane wave components) and positions are dynamic data
(ADR-003, D32). Consequences:

- Bases are *compatible* when their static tables match; `==`, `in` and set
  operations compare values and need concrete inputs.
- Keep a basis fixed in loops: a new basis (new modes) means a new compilation.
- `default`/`ebcm` without positions create `nmax` origins.

## jit and grad

- Wrap computations in `jax.jit`; differentiate with `jax.grad`/`jax.value_and_grad`.
- Comparisons and set operations of `Material`, `Lattice`, `WaveVector` and bases decide
  on values and raise under `jit` ("needs concrete values").
- Lattice expansions work with traced `k0`, `kpar`, lattice vectors, positions and
  cylindrical `kz`. The lattice sums pick their truncation on the host from concrete
  inputs (ADR-005); under `jit` pass `nshells` from
  `treax.lattice.estimate_nshells` on a representative example (see the
  [performance guide](performance.md)), else treams' fixed, larger cap is used. The
  diffraction orders of `diffr_orders` need a concrete lattice or explicit
  `orders`/`nkz`.
- Loops over `k0` in Python are slow in treax (eager dispatch). Batch instead, see the
  [performance guide](performance.md).

## Fixed treams bugs

treax fixes, among others: Wigner 3j accuracy for large `j` (D22), incomplete gamma
recursion stability (D18), `tau_fun` outside its range (D19), `byunitvector` for the
`zx` alignment (D31), rotations of plane wave bases with a lattice (D34), expanding
partial plane waves in cylindrical waves (D36), `GField`/`FField` with a polarization
(D38), the tmat.h5 round trip of chirality and position indices (D40). The full list,
including deliberate reproductions of treams conventions, is in the
[discrepancy log](treams_discrepancies.md).

## Side by side

=== "treams"

    ```python
    import numpy as np
    import treams

    k0s = 2 * np.pi / np.linspace(400, 800, 100)
    xs = []
    for k0 in k0s:
        tm = treams.TMatrix.sphere(3, k0, 80, [treams.Material(12.25), treams.Material()])
        xs.append(tm.xs_ext_avg)
    ```

=== "treax"

    ```python
    import jax.numpy as jnp
    import treax

    k0s = 2 * jnp.pi / jnp.linspace(400, 800, 100)
    tm = treax.TMatrix.sphere(3, k0s, 80, [treax.Material(12.25), treax.Material()])
    xs = tm.xs_ext_avg  # (100,)
    ```
