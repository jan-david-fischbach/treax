# Porting map: treams → treax

Paths are relative to `treams/src/treams`. Status: ⬜ todo · 🟡 partial · ✅ done.
Update the status column in the PR that closes the issue.

## special (layer 0/1)

| treams | treax | issue | status |
|---|---|---|---|
| `special/_misc.pyx` minusonepow, ipow, fused math | `special/_misc.py` | [#18](https://github.com/jan-david-fischbach/treax/issues/18) [2.1] | ✅ (minusonepow, ipow, factorial_ratio_sqrt, csqrt, safe_where, safe_div; fused sin/cos/exp/pow/abs are `jnp.*`) |
| `special/_coord.pyx`, `_gufuncs.pyx:485-1091` (car2sph …, vcar2sph …) | `special/_coord.py` | [#29](https://github.com/jan-david-fischbach/treax/issues/29) [2.12] | ✅ (all 8 point and 8 vector transforms) |
| scipy `erfc` (complex), used in `_integrals.pyx:49, 101-137` | `special/_erf.py` (erfc, wofz) | [#19](https://github.com/jan-david-fischbach/treax/issues/19) [2.2] | ✅ |
| scipy `exp1` (complex) | `special/_expint.py` | [#20](https://github.com/jan-david-fischbach/treax/issues/20) [2.3] | ✅ (exp1) |
| `special/_integrals.pyx:18` incgamma | `special/_integrals.py` | [#21](https://github.com/jan-david-fischbach/treax/issues/21) [2.4] | ✅ (incgamma, incgamma_table, custom_jvp) |
| `special/_bessel.pyx:34-56` spherical_hankel1/2(_d); scipy spherical_jn/yn | `special/_bessel_sph.py` (+ shared `special/_recurrence.py`) | [#22](https://github.com/jan-david-fischbach/treax/issues/22) [2.5] | ✅ (values, derivatives, tables, custom_jvp) |
| `special/_bessel.pyx:13-62` hankel1_d …; scipy jv/yv/hankel1/2 | `special/_bessel_cyl.py` (+ shared `special/_recurrence.py`) | [#23](https://github.com/jan-david-fischbach/treax/issues/23) [2.6] | ✅ (values, derivatives, tables, custom_jvp) |
| `special/_waves.pyx:30-155` clpmv, csph_harm, lpmv, sph_harm, pi_fun, tau_fun | `special/_legendre.py` | [#24](https://github.com/jan-david-fischbach/treax/issues/24) [2.7] | ✅ (lpmv, sph_harm, pi_fun, tau_fun, `*_table` and normalised variants; D19, D20) |
| `special/_wigner3j.pyx` | `special/_wigner3j.py` | [#25](https://github.com/jan-david-fischbach/treax/issues/25) [2.8] | ✅ (wigner3j, wigner3j_j3, dense `wigner3j_table`, COO `wigner3j_sparse`; host NumPy, D22) |
| `special/_wignerd.pyx` | `special/_wignerd.py` | [#26](https://github.com/jan-david-fischbach/treax/issues/26) [2.9] | ✅ (wignersmalld, wignerd, `*_table`, real and complex θ; D26) |
| `special/_integrals.pyx:55-254` intkambe | `special/_integrals.py` | [#27](https://github.com/jan-david-fischbach/treax/issues/27) [2.10] | ✅ (intkambe, intkambe_table, custom_jvp; D4, D23-D25) |
| `special/_waves.pyx:158-197` vsh_X/Y/Z | `special/_waves.py` | [#30](https://github.com/jan-david-fischbach/treax/issues/30) [3.1] | ✅ (vsh_X/Y/Z and `*_table`; D27) |
| `special/_waves.pyx:438-565` tl_vsw_* | `special/_translation.py` | [#34](https://github.com/jan-david-fischbach/treax/issues/34) [3.5] | ✅ (tl_vsw_A/B/rA/rB, `*_table` (static C tensor, scan over p); D5) |
| `special/_ufuncs.pyx`, `_gufuncs.pyx`, `cython_special.pyx` | not needed (the NumPy ufunc plumbing is replaced by broadcasting and vmap) | – | – |

## lattice (layer 1)

| treams | treax | issue | status |
|---|---|---|---|
| `lattice/_misc.pyx`, `lattice/__init__.py:129-222` | `lattice/_geometry.py` | [#37](https://github.com/jan-david-fischbach/treax/issues/37) [4.1] | ✅ (area, volume, reciprocal in JAX; cube, cubeedge, diffr_orders_circle on the host) |
| `lattice/_esum.pyx:41-56, 135-176` (_check_eta, zero2d/3d) | `lattice/_ewald.py` | [#38](https://github.com/jan-david-fischbach/treax/issues/38) [4.2] | ✅ (`ewald_eta`, `zero2d`, `zero3d`) |
| `lattice/_esum.pyx:385-900` realsum* | `lattice/_real.py` | [#39](https://github.com/jan-david-fischbach/treax/issues/39) [4.3] | ✅ (`realsum*_table`, all eight variants; pre-pass + shell-block scan of ADR-005) |
| `lattice/_esum.pyx:59-380, 926-1468` recsum*, shift sums | `lattice/_reciprocal.py` | [#40](https://github.com/jan-david-fischbach/treax/issues/40) [4.4] | ✅ (`recsum{sw3d,sw2d,cw2d,sw1d,cw1d}_table` and `recsum{sw2d,sw1d,cw1d}_shift_table`; `_redincgamma` incl. Wood anomaly, `_redintkambe` with imaginary-eta Kambe integrals, #104) |
| `lattice/_gufuncs.pyx:1042-1845`, dispatchers | `lattice/__init__.py` | [#41](https://github.com/jan-david-fischbach/treax/issues/41) [4.5] | ✅ (`lsum*_table`, treams-signature `lsum*`/`realsum*`/`recsum*` for all 8 variants, dispatchers `lsumsw`/`lsumcw`/... incl. `_table`) |
| `lattice/_dsum.pyx` | `lattice/_direct.py` | [#42](https://github.com/jan-david-fischbach/treax/issues/42) [4.6] | ✅ (`dsum*_table`, treams-signature `dsum*`, `dsumsw`/`dsumcw`; D29) |

## kernels (layer 2)

| treams | treax | issue | status |
|---|---|---|---|
| `sw.pyx` translate, rotate | `sw.py` | [#44](https://github.com/jan-david-fischbach/treax/issues/44) [5.1] | ✅ (`translate`, `rotate`, `translate_matrix`, `rotate_matrix`) |
| `sw.pyx` translate_periodic, periodic_to_pw/cw | `sw.py` | [#45](https://github.com/jan-david-fischbach/treax/issues/45) [5.2] | ✅ |
| `cw.pyx` | `cw.py` | [#46](https://github.com/jan-david-fischbach/treax/issues/46) [5.3] | ✅ |
| `pw.pyx` | `pw.py` | [#47](https://github.com/jan-david-fischbach/treax/issues/47) [5.4] | ✅ |
| `coeffs.pyx` mie | `coeffs.py` | [#48](https://github.com/jan-david-fischbach/treax/issues/48) [5.5] | ✅ (`mie`, `mie_table`) |
| `coeffs.pyx` mie_cyl | `coeffs.py` | [#49](https://github.com/jan-david-fischbach/treax/issues/49) [5.6] | ✅ (`mie_cyl`, `mie_cyl_table`) |
| `coeffs.pyx` fresnel | `coeffs.py` | [#50](https://github.com/jan-david-fischbach/treax/issues/50) [5.7] | ✅ |
| `config.pyx` | `_config.py` | – | ✅ |

## API (layer 3)

| treams | treax | issue | status |
|---|---|---|---|
| `_material.py`, `_lattice.py`, `misc.py` | `core/_material.py`, `core/_lattice.py`, `misc.py` | [#52](https://github.com/jan-david-fischbach/treax/issues/52) [6.1] | ✅ (Material, Lattice, WaveVector; misc: refractive_index, wave_vec_z. Comparisons and set operations need concrete values) |
| `_core.py:40-1128` bases | `core/_bases.py` | [#53](https://github.com/jan-david-fischbach/treax/issues/53) [6.2] | ✅ (Spherical, Cylindrical, PlaneWaveBasisByUnitVector/ByComp: default, ebcm, diffr_orders, kvecs, bycomp/byunitvector, permute, set operations; integer labels static, kz/q/k components dynamic `(N,)` or `(K, N)`) |
| `util.py`, `_core.py:1129-1322` PhysicsArray | `core/_physicsarray.py` | [#54](https://github.com/jan-david-fischbach/treax/issues/54) [6.3] | ✅ (per-axis basis/poltype/modetype/material/lattice/kpar, shared `k0 (K,)`; `@` with treams' pass-through rule, `solve`, `+ - * /`, `inv`, `T`, `conj`, outer indexing by sub-basis/indices; `changepoltype` is an operator, #55) |
| `_operators.py:72-1300` | `core/_operators.py` | [#55](https://github.com/jan-david-fischbach/treax/issues/55) [6.4] | ✅ (Operator framework, rotate, translate, changepoltype, permute, expand, expandlattice; traced `kpar`, lattice, positions and cylindrical `kz` with `nshells` from `treax.lattice.estimate_nshells`, #131) |
| `_operators.py:1301-2159` fields | `core/_fields.py` | [#56](https://github.com/jan-david-fischbach/treax/issues/56) [6.5] | ✅ (efield, hfield, dfield, bfield, gfield, ffield and their operators for all bases; output `(K, *points, 3, N)`) |
| `_tmatrix.py` TMatrix, illumination helpers | `core/_tmatrix.py` | [#57](https://github.com/jan-david-fischbach/treax/issues/57) [6.6] | ✅ (sphere with dispersive `(K,)` materials, cluster, interaction/latticeinteraction solves, xs_ext_avg, xs_sca_avg, cd, chi, db, xs, valid_points; plane_wave, plane_wave_angle, spherical_wave, cylindrical_wave) |
| `_tmatrix.py` TMatrixC | `core/_tmatrix.py` | [#58](https://github.com/jan-david-fischbach/treax/issues/58) [6.7] | ✅ (cylinder with dispersive `(K,)` materials, cluster, interaction solves, from_array, xw_ext_avg, xw_sca_avg, xw, krhos, valid_points; shares the base with TMatrix) |
| `_smatrix.py` | `core/_smatrix.py` | [#59](https://github.com/jan-david-fischbach/treax/issues/59) [6.8] | ✅ (SMatrix, SMatrices as a PyTree: interface, propagation, slab, stack, from_array, batched Redheffer add, double, illuminate, tr, cd, periodic, bands_kz; chirality_density, poynting_avg_z) |
| `io.py` | `io.py` | [#60](https://github.com/jan-david-fischbach/treax/issues/60) [6.9] | ✅ (save_hdf5/load_hdf5 with one K-batched TMatrix, round trip with treams files; `mesh_spheres` (gmsh) not ported) |
| `ebcm.py` | — | [#61](https://github.com/jan-david-fischbach/treax/issues/61) [6.10] | won't do (deferred, out of scope for E6) |

## examples

| treams | treax | issue | status |
|---|---|---|---|
| `docs/examples/*.py` (14 scripts) | `examples/*.py` | [#63](https://github.com/jan-david-fischbach/treax/issues/63) [7.2] | ✅ (parity tests in `tests/examples/`, K-batched variants, timings in docs/benchmarks/e7.2.md) |
