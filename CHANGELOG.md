# Changelog

## Unreleased

- **Branch cut convention** (follows treaaams): `BRANCH_CUT_SQRT_KZ` and
  `misc.angled_sqrt(x, bc_angle)` now put the cut along `arg = angle`, like the other
  cuts (before: `arg = -angle`); the treaaams preset is `-pi / 2` (before `pi / 2`,
  the same cut). `special.angled_cpow` and `special.angled_sqrt` keep the branch with
  the positive real axis for positive angles too (before, e.g.
  `angled_sqrt(4, 0.3) = -2`). Results with the default and preset cuts are unchanged.
- **Complex frequencies** (port of
  [treaaams](https://github.com/jan-david-fischbach/treaaams)): complex `k0` and `kz`
  in `TMatrix.sphere`, `TMatrixC.cylinder` and `SMatrices.interface`; configurable branch
  cuts in `treax.config` (`BRANCH_CUT_SQRT_KZ`, `BRANCH_CUT_INCGAMMA`, `BRANCH_CUT_CPOW`,
  `BRANCH_CUT_SQRT_MIE_N`, `BRANCH_CUT_SQRT_MIE_Z`, the regularization of the reduced
  incomplete gamma function) with treams' defaults and `config.complex_frequency()`
  for treaaams' values; `special.angled_cpow`, `special.angled_sqrt`,
  `misc.angled_sqrt`, `special.unshifted_incgamma(_table)`; an optional `direction`
  for `cw.periodic_to_pw` and `sw.periodic_to_pw`. Deviations from treaaams: D43-D45.
  Known limitation: the shifted lattice sums (`*_shift`) are not continued below the
  real axis (neither in treaaams).
- `TMatrix.spheres(lmax, k0, radii, materials)`: the T-matrices of many spheres from
  one batched Mie call. Inside `jit` the Mie recurrences compile once instead of once
  per sphere (64 spheres: 17 s to 1.5 s compile time).
- Field maps of spherical-wave coefficients (`coefficients.efield(r)` and the other
  fields) contract the coefficients with the radial and angular tables per origin
  instead of forming the `(K, P, 3, N)` field matrix (3x faster for a 4-sphere,
  8620-point map).
- `T.interaction()` / `.solve()` and the lattice interaction use the block-diagonal
  T-matrix of a cluster for `T C` (checked on the values; dense otherwise).
- Vector spherical waves compute one radial table (the derivative from the same
  table), one Legendre recurrence for `pi` and `tau`, and `exp(i m phi)` by
  multiplication.
- Fix: a concrete `Lattice` used inside `jax.jit` (for example a periodic array with a
  fixed lattice in a jitted spectrum) no longer fails in the volume check.
- `benchmarks/compare_treams_rs.py`: benchmark against treams-rs, with agreement
  checks (docs/benchmarks/treams-rs.md).

## 0.1.0 (2026-10-02)

First release: treams ported to JAX.

- **Layer 0/1** (`treax.special`): special functions (Bessel/Hankel, Legendre, spherical
  harmonics, Wigner 3j/d, incomplete gamma, Faddeeva/erfc, Kambe integrals), vector
  spherical/cylindrical/plane waves and translation coefficients, as order tables with
  custom JVPs.
- **Lattice sums** (`treax.lattice`): Ewald sums for 1d/2d/3d lattices of spherical and
  cylindrical waves (shifted variants), direct sums, geometry; host-side truncation
  (ADR-005), batched over wave numbers and tangential wave vectors. Traced `kpar`,
  lattice vectors, positions and cylindrical `kz` (gradients and `vmap` over the
  lattice and the angle of incidence) with user shell counts
  `nshells=(n_real, n_rec)` from `treax.lattice.estimate_nshells`.
- **Kernels** (`treax.sw`, `cw`, `pw`, `coeffs`): translation, rotation, expansion and
  periodic kernels, Mie coefficients of (multilayer, chiral) spheres and cylinders,
  Fresnel coefficients.
- **High-level API** (`treax`): `Material`, `Lattice`, `WaveVector`, the wave bases,
  `PhysicsArray`, operators (rotate, translate, changepoltype, permute, expand,
  expandlattice, fields), `TMatrix`, `TMatrixC`, `SMatrix`/`SMatrices`, illuminations,
  `treax.io` (tmat.h5), `treax.map_k` (chunking over wave numbers).
- Everything takes the vacuum wave number as a leading batch axis `K`, works under
  `jax.jit` and `jax.grad`, and runs on CPU and GPU.
- Validation against treams (oracle tests, golden data, treams' unit and integration
  tests, the 14 treams examples); deviations in `docs/treams_discrepancies.md`.
