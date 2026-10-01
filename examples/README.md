# treax examples

treax versions of the 14 scripts in treams' `docs/examples/`, plus three larger
problems. Each script has a `compute(...)` function returning the key outputs (cross
sections, transmission, near fields, ...) and plots them when run directly
(`uv run python examples/sphere.py`, needs matplotlib). The scripts are written the
treax way: spectra are one K-batched (jitted) computation, near fields one evaluation
on the whole grid, periodic field maps one lattice expansion for all points. The
persistent compilation cache (`~/.cache/treax-jax`, or `TREAX_JAX_CACHE_DIR`) makes
repeated runs start fast.

| script | treams original |
|---|---|
| `sphere.py`, `cluster.py`, `chain.py`, `grid.py`, `crystal.py`, `slab.py`, `array_spheres.py`, `band_structure.py` | same names |
| `cylinder_tmatrixc.py`, `cluster_tmatrixc.py`, `chain_tmatrixc.py`, `grating_tmatrixc.py`, `crystal_tmatrixc.py`, `array_spheres_tmatrixc.py` | same names |
| `large_cluster_spectrum.py` | new: 64 spheres, 100 wavelengths, batched multiple scattering |
| `inverse_design.py` | new: gradient-based optimization with `jax.grad` |
| `metasurface_map.py` | new: 100 wavelengths x 20 angles in one K axis |

Parity with treams is tested in `tests/examples/` (reduced sizes, oracle tests);
timings (CPU and GPU, against treams) are in `docs/benchmarks/e7.2.md`.
