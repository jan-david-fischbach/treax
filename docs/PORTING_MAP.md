# Porting map: treams → treax

Paths are relative to `treams/src/treams`. Status: ⬜ todo · 🟡 partial · ✅ done.
Update the status column in the PR that closes the issue.

## special (layer 0/1)

| treams | treax | issue | status |
|---|---|---|---|
| `special/_misc.pyx` minusonepow, ipow, fused math | `special/_misc.py` | 2.1 | 🟡 (minusonepow) |
| `special/_coord.pyx`, `_gufuncs.pyx:485-1091` (car2sph …, vcar2sph …) | `special/_coord.py` | 2.12 | 🟡 (car2sph, sph2car) |
| scipy `erfc` (complex), used in `_integrals.pyx` | `special/_erf.py` | 2.2 | ⬜ |
| scipy `exp1` (complex) | `special/_expint.py` | 2.3 | ⬜ |
| `special/_integrals.pyx:18` incgamma | `special/_integrals.py` | 2.4 | ⬜ |
| `special/_bessel.pyx:34-56` spherical_hankel1/2(_d); scipy spherical_jn/yn | `special/_bessel_sph.py` | 2.5 | ⬜ |
| `special/_bessel.pyx:13-62` hankel1_d …; scipy jv/yv/hankel1/2 | `special/_bessel_cyl.py` | 2.6 | ⬜ |
| `special/_waves.pyx:30-155` clpmv, csph_harm, lpmv, sph_harm, pi_fun, tau_fun | `special/_legendre.py` | 2.7 | ⬜ |
| `special/_wigner3j.pyx` | `special/_wigner3j.py` | 2.8 | ⬜ |
| `special/_wignerd.pyx` | `special/_wignerd.py` | 2.9 | ⬜ |
| `special/_integrals.pyx:55-254` intkambe | `special/_integrals.py` | 2.10 | ⬜ |
| `special/_waves.pyx:158-197` vsh_X/Y/Z | `special/_waves.py` | 3.1 | ⬜ |
| `special/_waves.pyx:200-293` vsw_* | `special/_waves.py` | 3.2 | ⬜ |
| `special/_waves.pyx:296-390` vcw_* | `special/_waves.py` | 3.3 | ⬜ |
| `special/_waves.pyx:587-650` vpw_* | `special/_waves.py` | 3.4 | ⬜ |
| `special/_waves.pyx:438-565` tl_vsw_* | `special/_translation.py` | 3.5 | ⬜ |
| `special/_waves.pyx:567-585` tl_vcw* | `special/_translation.py` | 3.6 | ⬜ |
| `special/_ufuncs.pyx`, `_gufuncs.pyx`, `cython_special.pyx` | not needed (the NumPy ufunc plumbing is replaced by broadcasting and vmap) | – | – |

## lattice (layer 1)

| treams | treax | issue | status |
|---|---|---|---|
| `lattice/_misc.pyx`, `lattice/__init__.py:129-222` | `lattice/_geometry.py` | 4.1 | ⬜ |
| `lattice/_esum.pyx:41-56, 135-176` (_check_eta, zero2d/3d) | `lattice/_ewald.py` | 4.2 | ⬜ |
| `lattice/_esum.pyx:385-900` realsum* | `lattice/_real.py` | 4.3 | ⬜ |
| `lattice/_esum.pyx:59-380, 926-1468` recsum*, shift sums | `lattice/_reciprocal.py` | 4.4 | ⬜ |
| `lattice/_gufuncs.pyx:1042-1845`, dispatchers | `lattice/__init__.py` | 4.5 | ⬜ |
| `lattice/_dsum.pyx` | `lattice/_direct.py` | 4.6 | ⬜ |

## kernels (layer 2)

| treams | treax | issue | status |
|---|---|---|---|
| `sw.pyx` translate, rotate | `sw.py` | 5.1 | ⬜ |
| `sw.pyx` translate_periodic, periodic_to_pw/cw | `sw.py` | 5.2 | ⬜ |
| `cw.pyx` | `cw.py` | 5.3 | ⬜ |
| `pw.pyx` | `pw.py` | 5.4 | ⬜ |
| `coeffs.pyx` mie | `coeffs.py` | 5.5 | ⬜ |
| `coeffs.pyx` mie_cyl | `coeffs.py` | 5.6 | ⬜ |
| `coeffs.pyx` fresnel | `coeffs.py` | 5.7 | ⬜ |
| `config.pyx` | `_config.py` | – | ✅ |

## API (layer 3)

| treams | treax | issue | status |
|---|---|---|---|
| `_material.py`, `_lattice.py`, `misc.py` | `core/_material.py`, `core/_lattice.py`, `core/_misc.py` | 6.1 | ⬜ |
| `_core.py:40-1128` bases | `core/_bases.py` | 6.2 | ⬜ |
| `util.py`, `_core.py:1129-1322` PhysicsArray | `core/_physicsarray.py` | 6.3 | ⬜ |
| `_operators.py:72-1300` | `core/_operators.py` | 6.4 | ⬜ |
| `_operators.py:1301-2159` fields | `core/_fields.py` | 6.5 | ⬜ |
| `_tmatrix.py` TMatrix, illumination helpers | `core/_tmatrix.py` | 6.6 | ⬜ |
| `_tmatrix.py` TMatrixC | `core/_tmatrix.py` | 6.7 | ⬜ |
| `_smatrix.py` | `core/_smatrix.py` | 6.8 | ⬜ |
| `io.py` | `io.py` | 6.9 | ⬜ |
| `ebcm.py` | `ebcm.py` | 6.10 | ⬜ |
