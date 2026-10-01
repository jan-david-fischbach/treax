# treax examples

treax versions of the 14 scripts in treams' `docs/examples/`. Each script has a
`compute(...)` function returning the key outputs (cross sections, transmission,
near fields, ...) and plots them when run directly (`uv run python examples/sphere.py`,
needs matplotlib). Spectrum examples also have `compute_batched(...)`, which evaluates
all wave numbers in one K-batched call.

| script | treams original | K-batched |
|---|---|---|
| `sphere.py` | sphere.py | yes |
| `cluster.py` | cluster.py | (single k0) |
| `chain.py`, `grid.py` | chain.py, grid.py | (single k0) |
| `crystal.py` | crystal.py | yes |
| `slab.py` | slab.py | yes (the basis carries a K axis) |
| `array_spheres.py` | array_spheres.py | no: kpar depends on k0 (#131) |
| `band_structure.py` | band_structure.py | yes |
| `cylinder_tmatrixc.py` | cylinder_tmatrixc.py | yes |
| `crystal_tmatrixc.py` | crystal_tmatrixc.py | yes |
| `chain_tmatrixc.py`, `cluster_tmatrixc.py`, `grating_tmatrixc.py` | same names | (single k0) |
| `array_spheres_tmatrixc.py` | array_spheres_tmatrixc.py | no: kpar depends on k0 (#131) |

Parity with treams is tested in `tests/examples/` (reduced sizes, oracle tests);
timings are in `docs/benchmarks/e7.2.md`.
