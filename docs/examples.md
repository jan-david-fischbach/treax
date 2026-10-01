# Examples

The scripts are in [`examples/`](https://github.com/jan-david-fischbach/treax/tree/main/examples).
Each has a `compute(...)` function returning its key outputs and plots them when run
(`python examples/sphere.py`, needs matplotlib). All outputs are tested against treams
(`tests/examples/`). Timings on CPU and GPU: [e7.2](benchmarks/e7.2.md).

## The treams examples

| script | content |
|---|---|
| `sphere.py` | Mie cross sections of a sphere over a spectrum, near-field intensity |
| `cluster.py` | four-sphere cluster: cross sections, global T-matrix, rotation, fields |
| `chain.py`, `grid.py` | 1d and 2d periodic arrangements of sphere pairs: near field |
| `crystal.py` | 3d photonic crystal: smallest singular value of `1 - T C` |
| `slab.py` | chiral slab at oblique incidence: transmission and reflection |
| `array_spheres.py` | sphere array above a slab: transmission and reflection |
| `band_structure.py` | Bloch modes of a periodic stack of slabs and sphere arrays |
| `cylinder_tmatrixc.py` | infinite cylinder: cross widths, near field |
| `cluster_tmatrixc.py`, `chain_tmatrixc.py`, `grating_tmatrixc.py` | cylindrical T-matrices of chains, clusters and gratings |
| `crystal_tmatrixc.py` | 2d photonic crystal of cylinders |
| `array_spheres_tmatrixc.py` | the sphere array via chains of cylindrical T-matrices |

## Larger problems

| script | content | treams → treax (CPU) |
|---|---|---|
| `large_cluster_spectrum.py` | 64 spheres, 100 wavelengths, batched multiple scattering | 505 s → 16 s |
| `inverse_design.py` | optimize 8 sphere positions/radii with exact gradients | 172 s → 0.09 s per gradient |
| `metasurface_map.py` | metasurface transmission, 100 wavelengths × 20 angles in one K axis | 98 s → 6.8 s |
