# Performance guide

Measurements: Intel i7-8700 (6 cores), NVIDIA GTX 1080 (8 GB, FP64 at 1/32 of FP32),
jax 0.11.2. Kernel benchmarks: [e4.7](benchmarks/e4.7.md) (lattice sums),
[e5.8](benchmarks/e5.8.md) (wave kernels); end-to-end: [e7.2](benchmarks/e7.2.md)
(the treams examples and three larger problems).

## Recommended practice

1. **Batch over wave numbers.** Pass all `k0` (and dispersive materials `(K,)`, and a
   per-wave-number `kpar`) at once instead of looping: one `(K, N, N)` T-matrix, one
   lattice sum call for all wave numbers, batched solves. A treams-style loop over
   `k0` in treax pays JAX's dispatch overhead per call and is slower than treams; the
   batched form is 3-190x faster on CPU ([e7.2](benchmarks/e7.2.md)).
2. **Put the computation inside `jax.jit`.** Eager treax code dispatches many small
   operations. Inside one `jit` the whole pipeline (T-matrices, solves, cross sections,
   fields) is one program, including the lattice expansions. Under `jit` the lattice
   sums cannot choose their truncation from the values, so pass `nshells` (item 7).
3. **Enable the persistent compilation cache** so that later runs skip compilation:

   ```python
   jax.config.update("jax_compilation_cache_dir", "~/.cache/treax-jax")
   jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
   ```

   The first call of a program in a fresh process still traces and lowers it (about
   1-8 s for the examples).
4. **Keep the basis fixed** inside loops over continuous parameters (ADR-003): a new
   basis (new modes) retraces, new `k0`, positions or materials do not.
5. **Evaluate fields on whole grids** (`efield(grid)` with `grid (..., 3)`), and for
   periodic arrangements expand the lattice once into a local basis at all points
   (see `examples/_common.py:lattice_field`) instead of point by point.
6. **Bound memory with `treax.map_k`**: `treax.map_k(f, k0, *args, batch_size=B)`
   evaluates a K-batched `f` in chunks of `B` wave numbers (a Python loop eagerly, a
   `lax.map` under `jit`; differentiable) and concatenates the results.
7. **Fix the lattice sum truncation for traced sweeps and optimisations.** With
   concrete inputs a host pre-pass picks the number of lattice shells per call
   (ADR-005). With traced `k0`, `kpar`, lattice vectors, positions or cylindrical `kz`
   (inside `jit`, `grad`, `vmap`) it falls back to treams' fixed cap (199/19/9 shells
   in 1d/2d/3d), which costs compile time and memory. Instead, estimate the counts once
   on a representative example and pass them as `nshells=(n_real, n_rec)` to
   `latticeinteraction`, `expandlattice`, `TMatrixC.from_array` (or the
   `*_periodic` kernels):

   ```python
   def solve(pitch, kx, nshells=None):
       lattice = treax.Lattice.square(pitch)
       return tm.latticeinteraction.solve(lattice, jnp.stack([kx, 0.0]), nshells=nshells)


   # extremes of the sweep, outside jit: one small program computes only the inputs
   # of the shell-count pre-passes (the sums and the rest of the model are skipped)
   nshells = treax.lattice.estimate_nshells(
       lambda: [solve(p, kx) for p in (450.0, 550.0) for kx in (0.0, 0.004)]
   )
   grad = jax.jit(jax.grad(lambda p, kx: loss(solve(p, kx, nshells)), (0, 1)))
   ```

   The counts must cover the whole range: evaluate the largest `k0` and `|kpar|`, the
   extreme lattices and the largest distances between the origins, and add a margin
   if in doubt. All calls with the same `nshells` share one compiled program. For a
   traced lattice, also keep the diffraction orders fixed:
   `PlaneWaveBasisByComp.diffr_orders(kpar, lattice, orders=...)` (or
   `CylindricalWaveBasis.diffr_orders(..., nkz=...)`).

8. **Build clusters with `TMatrix.spheres`.** A Python loop of `TMatrix.sphere` calls
   inside `jit` compiles the Mie recurrences once per sphere (about 0.2 s each);
   `TMatrix.spheres(lmax, k0, radii, materials)` computes all spheres of the same
   materials in one batch and compiles once:

   ```python
   spheres = treax.TMatrix.spheres(3, k0, radii, [treax.Material(12.25), 1])
   tm = treax.TMatrix.cluster(spheres, positions).interaction.solve()
   ```

9. **Field maps from coefficients.** `coefficients.efield(grid)` (spherical waves)
   never forms the field matrix; `efield.eval(grid)` does, so use it only when the
   matrix itself is needed (for example for several coefficient vectors).

A comparison with treams-rs (Rust, CPU) is in [treams-rs](benchmarks/treams-rs.md).

## Memory model

Complex128 = 16 bytes. For `K` wave numbers and `N` modes:

| object | size |
|---|---|
| T-matrix, coupling, S-matrix block | `16 K N^2` |
| `interaction.solve` (coupling, `1 - T C`, LU workspace, result) | about `4 x 16 K N^2` |
| translation tables between `P` origins (`expand` of spherical waves) | `16 K P^2 (lmax + 1)^4` |
| field matrix `efield(grid)` | `16 K n_points 3 N` |
| lattice sums | blocks of 1024 lattice points with `jax.checkpoint` (ADR-005): `16 K n_shifts 1024 (pmax + 1)^2` per block |

Measured GPU peak memory (`device.memory_stats()["peak_bytes_in_use"]`):

| example | size | peak |
|---|---|---|
| `large_cluster_spectrum`, chunks of 25 | N = 1024, K = 100 | 1.8 GiB |
| `grid` (field map: 700 points, lattice expansion) | | 1.3 GiB |
| `crystal` (3d lattice sums) | K = 200 | 0.47 GiB |
| `metasurface_map`, chunks of 500 | K = 2000 | 0.47 GiB |
| `band_structure` | K = 200 | 0.27 GiB |
| `inverse_design` (value and gradient) | N = 128, K = 16 | 37 MiB |

Chunk size vs time and memory, `large_cluster_spectrum` (N = 1024, K = 100) on the GPU:

| batch_size | time [s] | peak [GiB] |
|---|---|---|
| 5 | 8.6 | 0.38 |
| 10 | 9.6 | 0.70 |
| 20 | 7.9 | 1.41 |
| 25 | 8.4 | 1.76 |
| 50 | 7.9 | 3.52 |

The time hardly depends on the chunk size once a chunk fills the device, so choose the
largest batch that fits comfortably: about `free_memory / (4 x 16 N^2)` wave numbers
for interaction solves. By default JAX preallocates 75 % of the GPU memory; set
`XLA_PYTHON_CLIENT_PREALLOCATE=false` to measure the real use or to share the GPU.

## Where the time goes

`large_cluster_spectrum`, 25 wave numbers, N = 1024 (jitted):

| step | CPU [s] | GPU [s] |
|---|---|---|
| coupling `expand(basis, ("regular", "singular"))` | 0.52 | 0.05 |
| batched solve `(25, 1024, 1024)` | 1.74 | 1.40 |
| whole cross-section program | 3.74 | 2.10 |

Large interaction solves are bound by FP64 throughput; on consumer GPUs with slow FP64
(like the GTX 1080) the GPU gains less there than for the table-based kernels
(translation matrices 8-33x faster than the CPU, [e5.8](benchmarks/e5.8.md)). Small
problems (one wave number, few modes) are latency bound on the GPU and faster on the
CPU.

Lattice sums: the host pre-pass picks the number of shells for the tolerance from the
concrete inputs (ADR-005) and is shared by all wave numbers of one call (the maximum is
taken), so batching wave numbers of similar size costs little; mixing very different
`k0` in one call makes all of them use the largest shell count.

## Profiling

```python
with jax.profiler.trace("/tmp/treax-trace"):
    out = f(k0s)
    jax.block_until_ready(out)
```

and open the trace in TensorBoard or Perfetto. For a quick split between tracing,
compilation and execution, time the first and the second call of a jitted function,
or use `f.lower(...).compile()`.
