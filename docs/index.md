# treax

**treax** is a [JAX](https://github.com/jax-ml/jax) port of
[treams](https://github.com/tfp-photonics/treams), the T-matrix based package for
electromagnetic scattering by spheres, cylinders, clusters, lattices and layered
structures.

- **Spectra in one call.** The vacuum wave number is a leading batch axis: one
  `TMatrix` holds a whole spectrum (`k0.shape == (K,)`, data `(K, N, N)`), with
  dispersive materials, batched solves and lattice sums for all wave numbers at once.
- **CPU and GPU.** Special functions, vector waves, translation matrices and lattice
  sums are vectorised XLA programs.
- **Gradients.** Everything is differentiable with `jax.grad` w.r.t. wave numbers,
  positions, radii and material parameters (inverse design, sensitivity analysis).
- **treams-compatible.** The API follows treams; every kernel is tested against treams
  (float64/complex128, typically 1e-12 relative agreement). Deliberate deviations are
  listed in the [discrepancy log](treams_discrepancies.md).

```python
import jax.numpy as jnp
import treax

k0 = 2 * jnp.pi / jnp.linspace(400, 800, 200)  # 200 wavelengths in nm
tm = treax.TMatrix.sphere(4, k0, 75, [treax.Material(16 + 0.5j), treax.Material()])
print(tm.xs_ext_avg.shape)  # (200,): the extinction spectrum in one call
```

On the treams examples treax is 3-190x faster on a CPU once compiled, more on a GPU, and
up to thousands of times faster for gradient-based design
([benchmarks](benchmarks/e7.2.md)).

## Installation

```bash
pip install treax            # CPU
pip install "treax[cuda]"    # NVIDIA GPU (CUDA 12)
pip install "treax[io]"      # tmat.h5 files (h5py)
```

treax enables 64-bit floats in JAX on import (`jax_enable_x64`).

## Where to go next

- [Getting started](getting-started.md): T-matrices, clusters, fields, gradients.
- [Migrating from treams](migration.md): what is different and why.
- [Examples](examples.md): the treams examples and three larger problems.
- [Performance guide](performance.md): batching, jit, memory, GPU.
- [API reference](api/core.md).
