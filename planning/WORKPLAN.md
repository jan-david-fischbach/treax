# treax workplan

> Generated from `planning/workplan.yaml` by `scripts/render_workplan.py`.
> Do not edit by hand. GitHub issues hold the live state; this file is the plan.

Legend: ✅ done · 🟢 ready (all blockers done) · ⏳ blocked

## Dependency graph

```mermaid
flowchart LR
  subgraph E0["E0 Infrastructure"]
    i0_1["0.1 Repository scaffold (pyproject/uv, ruf"]
    i0_2["0.2 lint + CPU tests (py3.11-3.13), manual"]
    i0_3["0.3 oracle fixtures, golden data, mpmath r"]
    i0_4["0.4 compile vs run time, treams baseline, "]
    i0_5["0.5 Agent/contributor docs, issue & PR tem"]
  end
  subgraph E1["E1 Architecture spikes & ADRs"]
    i1_1["1.1 evaluation strategy for order-dependen"]
    i1_2["1.2 PyTree design with equinox, static vs "]
    i1_3["1.3 precision, tolerance policy, NaN/inf s"]
    i1_4["1.4 static truncation strategy for Ewald l"]
  end
  subgraph E2["E2 Layer 0"]
    i2_1["2.1 misc helpers (minusonepow, log-factori"]
    i2_2["2.2 complex erfc / Faddeeva w(z)"]
    i2_3["2.3 complex exponential integral E1(z) (ex"]
    i2_4["2.4 incomplete gamma Γ(n, z) for integer/h"]
    i2_5["2.5 spherical Bessel/Hankel j_n, y_n, h_n^"]
    i2_6["2.6 cylindrical Bessel/Hankel J_m, Y_m, H_"]
    i2_7["2.7 associated Legendre P_l^m (real & comp"]
    i2_8["2.8 Wigner 3j symbols (host tables + JAX e"]
    i2_9["2.9 Wigner small-d and D matrices (tables;"]
    i2_10["2.10 Kambe integral intkambe(n, z, η) as or"]
    i2_11["2.11 custom_jvp rules and gradient tests fo"]
    i2_12["2.12 coordinate and vector-basis transforms"]
  end
  subgraph E3["E3 Layer 1"]
    i3_1["3.1 vector spherical harmonics vsh_X, vsh_"]
    i3_2["3.2 vector spherical waves vsw_M/N/rM/rN/A"]
    i3_3["3.3 vector cylindrical waves vcw_M/N/rM/rN"]
    i3_4["3.4 vector plane waves vpw_M/N/A"]
    i3_5["3.5 spherical translation coefficients tl_"]
    i3_6["3.6 cylindrical translation coefficients t"]
    i3_7["3.7 VSW field evaluation and translation m"]
  end
  subgraph E4["E4 Layer 1"]
    i4_1["4.1 geometry helpers (area, volume, recipr"]
    i4_2["4.2 Ewald splitting parameter η selection "]
    i4_3["4.3 real-space sums (sw3d, sw2d, sw1d, cw2"]
    i4_4["4.4 reciprocal-space sums incl. _redincgam"]
    i4_5["4.5 lsum assembly and dispatchers lsumsw/l"]
    i4_6["4.6 direct sums dsum* (test oracle for Ewa"]
    i4_7["4.7 validation vs treams across parameter "]
  end
  subgraph E5["E5 Layer 2"]
    i5_1["5.1 translate and rotate matrices (helicit"]
    i5_2["5.2 translate_periodic, periodic_to_pw, pe"]
    i5_3["5.3 translate, rotate, to_sw, periodic_to_"]
    i5_4["5.4 translate, to_sw, to_cw, permute_xyz"]
    i5_5["5.5 Mie coefficients for multilayer sphere"]
    i5_6["5.6 Mie coefficients for multilayer cylind"]
    i5_7["5.7 Fresnel coefficients for (chiral) inte"]
    i5_8["5.8 kernel-level performance report (sw/cw"]
  end
  subgraph E6["E6 Layer 3"]
    i6_1["6.1 Material, Lattice, WaveVector as K-awa"]
    i6_2["6.2 wave bases (SphericalWaveBasis, Cylind"]
    i6_3["6.3 PhysicsArray replacement (per-axis bas"]
    i6_4["6.4 operators rotate, translate, expand, e"]
    i6_5["6.5 field operators efield, hfield, dfield"]
    i6_6["6.6 TMatrix (sphere, cluster, interaction "]
    i6_7["6.7 TMatrixC (cylinder, cluster, cross wid"]
    i6_8["6.8 SMatrix/SMatrices (interface, slab, st"]
    i6_9["6.9 io — tmat.h5 load/save to/from K-batch"]
    i6_10["6.10 EBCM Q-matrix with fixed Gauss–Legendr"]
  end
  subgraph E7["E7 Validation, performance, docs & release"]
    i7_1["7.1 port treams integration tests (Ewald v"]
    i7_2["7.2 parity of the 14 treams docs/examples "]
    i7_3["7.3 end-to-end gradient checks (cross sect"]
    i7_4["7.4 GPU tuning, K chunking, memory limits"]
    i7_5["7.5 user documentation and treams → treax "]
    i7_6["7.6 packaging, versioning, PyPI"]
    i7_7["7.7 treams discrepancy log — decide & docu"]
  end
  i0_3 --> i1_1
  i0_4 --> i1_1
  i0_3 --> i1_2
  i1_1 --> i1_4
  i0_3 --> i2_2
  i0_3 --> i2_3
  i2_2 --> i2_4
  i2_3 --> i2_4
  i1_1 --> i2_4
  i1_1 --> i2_5
  i1_1 --> i2_6
  i2_1 --> i2_7
  i2_1 --> i2_8
  i2_7 --> i2_9
  i2_2 --> i2_10
  i2_4 --> i2_10
  i2_2 --> i2_11
  i2_3 --> i2_11
  i2_4 --> i2_11
  i2_5 --> i2_11
  i2_6 --> i2_11
  i2_10 --> i2_11
  i2_1 --> i2_12
  i2_7 --> i3_1
  i2_5 --> i3_2
  i3_1 --> i3_2
  i2_12 --> i3_2
  i2_6 --> i3_3
  i2_12 --> i3_3
  i2_1 --> i3_4
  i2_5 --> i3_5
  i2_7 --> i3_5
  i2_8 --> i3_5
  i2_6 --> i3_6
  i3_2 --> i3_7
  i3_5 --> i3_7
  i2_4 --> i4_2
  i2_10 --> i4_3
  i2_7 --> i4_3
  i4_1 --> i4_3
  i1_4 --> i4_3
  i2_4 --> i4_4
  i2_10 --> i4_4
  i4_1 --> i4_4
  i1_4 --> i4_4
  i4_2 --> i4_5
  i4_3 --> i4_5
  i4_4 --> i4_5
  i2_5 --> i4_6
  i2_6 --> i4_6
  i4_1 --> i4_6
  i4_5 --> i4_7
  i4_6 --> i4_7
  i3_5 --> i5_1
  i2_9 --> i5_1
  i4_5 --> i5_2
  i2_8 --> i5_2
  i2_7 --> i5_2
  i3_6 --> i5_3
  i4_5 --> i5_3
  i2_7 --> i5_3
  i2_7 --> i5_4
  i2_5 --> i5_5
  i2_6 --> i5_6
  i2_1 --> i5_7
  i5_1 --> i5_8
  i5_2 --> i5_8
  i5_3 --> i5_8
  i5_4 --> i5_8
  i5_5 --> i5_8
  i5_6 --> i5_8
  i5_7 --> i5_8
  i1_2 --> i6_1
  i4_1 --> i6_1
  i1_2 --> i6_2
  i1_2 --> i6_3
  i6_2 --> i6_3
  i6_3 --> i6_4
  i5_1 --> i6_4
  i5_2 --> i6_4
  i5_3 --> i6_4
  i5_4 --> i6_4
  i5_5 --> i6_4
  i5_6 --> i6_4
  i5_7 --> i6_4
  i5_8 --> i6_4
  i6_4 --> i6_5
  i3_2 --> i6_5
  i3_3 --> i6_5
  i3_4 --> i6_5
  i6_4 --> i6_6
  i5_5 --> i6_6
  i6_4 --> i6_7
  i5_6 --> i6_7
  i6_4 --> i6_8
  i5_7 --> i6_8
  i6_6 --> i6_9
  i3_2 --> i6_10
  i4_7 --> i7_1
  i6_1 --> i7_2
  i6_2 --> i7_2
  i6_3 --> i7_2
  i6_4 --> i7_2
  i6_5 --> i7_2
  i6_6 --> i7_2
  i6_7 --> i7_2
  i6_8 --> i7_2
  i6_9 --> i7_2
  i6_10 --> i7_2
  i6_6 --> i7_3
  i2_11 --> i7_3
  i5_8 --> i7_4
  i6_1 --> i7_5
  i6_2 --> i7_5
  i6_3 --> i7_5
  i6_4 --> i7_5
  i6_5 --> i7_5
  i6_6 --> i7_5
  i6_7 --> i7_5
  i6_8 --> i7_5
  i6_9 --> i7_5
  i6_10 --> i7_5
  i7_2 --> i7_6
  classDef done fill:#c2e0c6,stroke:#0e8a16
  classDef ready fill:#fff5b1,stroke:#b08800
  class i0_1,i0_5 done
  class i0_2,i0_3,i0_4,i1_3,i2_1,i4_1,i7_7 ready
```

## E0: Infrastructure: repo, CI, test & benchmark harness 

Milestone: M0 Infrastructure & decisions

Everything needed so that kernel issues can be implemented, validated against
treams and benchmarked in a uniform way. See docs/ARCHITECTURE.md ("Testing strategy").

| id | issue | status | blocked by | labels |
|---|---|---|---|---|
| 0.1  | Repository scaffold (pyproject/uv, ruff, pre-commit, x64, package layout) | ✅ | – | `type:infra` `priority:P0` `size:S` |
| 0.2  | CI: lint + CPU tests (py3.11-3.13), manual GPU/bench workflow, auto-unblock action | 🟢 | – | `type:infra` `priority:P0` `size:S` `agent-ready` |
| 0.3  | Test harness: oracle fixtures, golden data, mpmath references, transformation checks | 🟢 | – | `type:test` `priority:P0` `size:M` `agent-ready` |
| 0.4  | Benchmark harness: compile vs run time, treams baseline, reports | 🟢 | – | `type:bench` `priority:P0` `size:S` `agent-ready` |
| 0.5  | Agent/contributor docs, issue & PR templates, ADR process | ✅ | – | `type:docs` `priority:P1` `size:S` |

## E1: Architecture spikes & ADRs 

Milestone: M0 Infrastructure & decisions

Decisions that the rest of the port depends on, each backed by measurements and
recorded as an ADR in docs/adr/. The spikes produce throwaway prototypes in
`benchmarks/spikes/`. Only the decision and the benchmark tables are kept.

| id | issue | status | blocked by | labels |
|---|---|---|---|---|
| 1.1  | Spike: evaluation strategy for order-dependent special functions (ADR-002) | ⏳ | 0.3, 0.4 | `type:spike` `priority:P0` `size:L` `agent-ready` |
| 1.2  | Spike: PyTree design with equinox, static vs dynamic fields, PhysicsArray replacement (ADR-003) | ⏳ | 0.3 | `type:spike` `priority:P0` `size:M` `agent-ready` |
| 1.3  | ADR-004: precision, tolerance policy, NaN/inf semantics, gradient safety | 🟢 | – | `type:docs` `priority:P1` `size:S` `agent-ready` |
| 1.4  | Spike: static truncation strategy for Ewald lattice sums (ADR-005) | ⏳ | 1.1 | `type:spike` `priority:P0` `size:M` `agent-ready` |

## E2: Layer 0: special functions in pure JAX 

Milestone: M1 Special functions

Port of `treams.special` elementary functions: complex erfc/Faddeeva, exp1,
incgamma, spherical and cylindrical Bessel/Hankel, Legendre, sph_harm, pi/tau,
Wigner 3j/d, Kambe integral, coordinates. Order-dependent functions are order
tables (ADR-002). All are elementwise over leading axes (so they batch over K
for free), jit-able, and differentiable in the continuous arguments.

| id | issue | status | blocked by | labels |
|---|---|---|---|---|
| 2.1  | special: misc helpers (minusonepow, log-factorial ratios, safe where/div) | 🟢 | – | `type:feature` `layer:0-special` `priority:P0` `size:S` `agent-ready` |
| 2.2  | special: complex erfc / Faddeeva w(z) | ⏳ | 0.3 | `type:feature` `layer:0-special` `priority:P0` `size:M` `agent-ready` |
| 2.3  | special: complex exponential integral E1(z) (exp1) | ⏳ | 0.3 | `type:feature` `layer:0-special` `priority:P0` `size:M` `agent-ready` |
| 2.4  | special: incomplete gamma Γ(n, z) for integer/half-integer n as order table | ⏳ | 2.2, 2.3, 1.1 | `type:feature` `layer:0-special` `priority:P0` `size:M` `agent-ready` |
| 2.5  | special: spherical Bessel/Hankel j_n, y_n, h_n^(1,2) and derivatives (order tables) | ⏳ | 1.1 | `type:feature` `layer:0-special` `priority:P0` `size:L` `agent-ready` |
| 2.6  | special: cylindrical Bessel/Hankel J_m, Y_m, H_m^(1,2) integer order, complex z, derivatives | ⏳ | 1.1 | `type:feature` `layer:0-special` `priority:P0` `size:L` `agent-ready` |
| 2.7  | special: associated Legendre P_l^m (real & complex x), sph_harm, pi_fun, tau_fun | ⏳ | 2.1 | `type:feature` `layer:0-special` `priority:P0` `size:M` `agent-ready` |
| 2.8  | special: Wigner 3j symbols (host tables + JAX evaluation) | ⏳ | 2.1 | `type:feature` `layer:0-special` `priority:P1` `size:M` `agent-ready` |
| 2.9  | special: Wigner small-d and D matrices (tables; complex θ follow-up) | ⏳ | 2.7 | `type:feature` `layer:0-special` `priority:P1` `size:M` `agent-ready` |
| 2.10  | special: Kambe integral intkambe(n, z, η) as order table | ⏳ | 2.2, 2.4 | `type:feature` `layer:0-special` `priority:P0` `size:M` `agent-ready` |
| 2.11  | special: custom_jvp rules and gradient tests for Bessel, erfc, exp1, incgamma, intkambe | ⏳ | 2.2, 2.3, 2.4, 2.5, 2.6, 2.10 | `type:feature` `layer:0-special` `priority:P1` `size:M` `agent-ready` |
| 2.12  | special: coordinate and vector-basis transforms | ⏳ | 2.1 | `type:feature` `layer:0-special` `priority:P1` `size:S` `agent-ready` |

## E3: Layer 1: vector waves & translation coefficients 

Milestone: M2 Waves & lattice sums

VSH, vector spherical/cylindrical/plane waves and the addition-theorem coefficients
(`treams/special/_waves.pyx`). Translation coefficients split into a static
coefficient tensor (3j symbols, host) and a dynamic radial/angular part.

| id | issue | status | blocked by | labels |
|---|---|---|---|---|
| 3.1  | waves: vector spherical harmonics vsh_X, vsh_Y, vsh_Z | ⏳ | 2.7 | `type:feature` `layer:1-waves` `priority:P0` `size:S` `agent-ready` |
| 3.2  | waves: vector spherical waves vsw_M/N/rM/rN/A/rA with K batch | ⏳ | 2.5, 3.1, 2.12 | `type:feature` `layer:1-waves` `priority:P0` `size:M` `agent-ready` |
| 3.3  | waves: vector cylindrical waves vcw_M/N/rM/rN/A/rA | ⏳ | 2.6, 2.12 | `type:feature` `layer:1-waves` `priority:P1` `size:S` `agent-ready` |
| 3.4  | waves: vector plane waves vpw_M/N/A | ⏳ | 2.1 | `type:feature` `layer:1-waves` `priority:P1` `size:S` `agent-ready` |
| 3.5  | waves: spherical translation coefficients tl_vsw_A/B/rA/rB (static 3j tensor × dynamic radial table) | ⏳ | 2.5, 2.7, 2.8 | `type:feature` `layer:1-waves` `priority:P0` `size:L` `agent-ready` |
| 3.6  | waves: cylindrical translation coefficients tl_vcw, tl_vcw_r | ⏳ | 2.6 | `type:feature` `layer:1-waves` `priority:P1` `size:S` `agent-ready` |
| 3.7  | bench: VSW field evaluation and translation matrices vs treams (CPU/GPU) | ⏳ | 3.2, 3.5 | `type:bench` `layer:1-waves` `priority:P1` `size:S` `agent-ready` |

## E4: Layer 1: Ewald lattice sums 

Milestone: M2 Waves & lattice sums

Port of `treams.lattice` (`lattice/_esum.pyx`, `_dsum.pyx`, `_misc.pyx`).
Static truncation per ADR-005. All (l, m) and the K axis in one vectorised pass.

| id | issue | status | blocked by | labels |
|---|---|---|---|---|
| 4.1  | lattice: geometry helpers (area, volume, reciprocal, cube, cubeedge, diffr_orders_circle) | 🟢 | – | `type:feature` `layer:1-lattice` `priority:P0` `size:S` `agent-ready` |
| 4.2  | lattice: Ewald splitting parameter η selection and zero terms (zero2d, zero3d) | ⏳ | 2.4 | `type:feature` `layer:1-lattice` `priority:P0` `size:S` `agent-ready` |
| 4.3  | lattice: real-space sums (sw3d, sw2d, sw1d, cw2d, cw1d + shifted variants) | ⏳ | 2.10, 2.7, 4.1, 1.4 | `type:feature` `layer:1-lattice` `priority:P0` `size:L` `agent-ready` |
| 4.4  | lattice: reciprocal-space sums incl. _redincgamma, Wood-anomaly regularisation, shift sums | ⏳ | 2.4, 2.10, 4.1, 1.4 | `type:feature` `layer:1-lattice` `priority:P0` `size:L` `agent-ready` |
| 4.5  | lattice: lsum assembly and dispatchers lsumsw/lsumcw, treams-compatible signatures | ⏳ | 4.2, 4.3, 4.4 | `type:feature` `layer:1-lattice` `priority:P0` `size:M` `agent-ready` |
| 4.6  | lattice: direct sums dsum* (test oracle for Ewald sums) | ⏳ | 2.5, 2.6, 4.1 | `type:test` `layer:1-lattice` `priority:P1` `size:S` `agent-ready` |
| 4.7  | lattice: validation vs treams across parameter grids + benchmarks | ⏳ | 4.5, 4.6 | `type:test` `layer:1-lattice` `priority:P0` `size:M` `agent-ready` |

## E5: Layer 2: wave kernels (sw, cw, pw, coeffs) 

Milestone: M3 Wave kernels

Matrix-valued kernels used by the operators: translation, rotation and basis
expansion matrices, periodic (lattice) kernels, and Mie/Fresnel coefficients.
Inputs are static mode index arrays plus dynamic `k (K,)`, positions and
materials. Outputs are `(K, N_out, N_in)`.

| id | issue | status | blocked by | labels |
|---|---|---|---|---|
| 5.1  | sw: translate and rotate matrices (helicity & parity), K-batched | ⏳ | 3.5, 2.9 | `type:feature` `layer:2-kernels` `priority:P0` `size:M` `agent-ready` |
| 5.2  | sw: translate_periodic, periodic_to_pw, periodic_to_cw | ⏳ | 4.5, 2.8, 2.7 | `type:feature` `layer:2-kernels` `priority:P0` `size:L` `agent-ready` |
| 5.3  | cw: translate, rotate, to_sw, periodic_to_pw, translate_periodic | ⏳ | 3.6, 4.5, 2.7 | `type:feature` `layer:2-kernels` `priority:P1` `size:M` `agent-ready` |
| 5.4  | pw: translate, to_sw, to_cw, permute_xyz | ⏳ | 2.7 | `type:feature` `layer:2-kernels` `priority:P1` `size:S` `agent-ready` |
| 5.5  | coeffs: Mie coefficients for multilayer spheres (batched transfer matrices) | ⏳ | 2.5 | `type:feature` `layer:2-kernels` `priority:P0` `size:M` `agent-ready` |
| 5.6  | coeffs: Mie coefficients for multilayer cylinders | ⏳ | 2.6 | `type:feature` `layer:2-kernels` `priority:P1` `size:M` `agent-ready` |
| 5.7  | coeffs: Fresnel coefficients for (chiral) interfaces | ⏳ | 2.1 | `type:feature` `layer:2-kernels` `priority:P1` `size:S` `agent-ready` |
| 5.8  | bench: kernel-level performance report (sw/cw/pw/coeffs) vs treams | ⏳ | 5.1, 5.2, 5.3, 5.4, 5.5, 5.6, 5.7 | `type:bench` `layer:2-kernels` `priority:P1` `size:S` `agent-ready` |

## E6: Layer 3: treams-compatible high-level API 

Milestone: M4 High-level API

equinox-based replacements for Material, Lattice, bases, PhysicsArray, operators,
TMatrix, TMatrixC, SMatrix/SMatrices and io, with `k0` of shape `(K,)`.
API names and semantics follow treams unless an ADR says otherwise.

| id | issue | status | blocked by | labels |
|---|---|---|---|---|
| 6.1  | api: Material, Lattice, WaveVector as K-aware equinox Modules | ⏳ | 1.2, 4.1 | `type:feature` `layer:3-api` `priority:P0` `size:M` `agent-ready` |
| 6.2  | api: wave bases (SphericalWaveBasis, CylindricalWaveBasis, PlaneWaveBasisByUnitVector/ByComp) | ⏳ | 1.2 | `type:feature` `layer:3-api` `priority:P0` `size:M` `agent-ready` |
| 6.3  | api: PhysicsArray replacement (per-axis basis/k0/material metadata, matmul semantics) | ⏳ | 1.2, 6.2 | `type:feature` `layer:3-api` `priority:P0` `size:L` `agent-ready` |
| 6.4  | api: operators rotate, translate, expand, expandlattice, changepoltype, permute | ⏳ | 6.3, E5 | `type:feature` `layer:3-api` `priority:P0` `size:L` `agent-ready` |
| 6.5  | api: field operators efield, hfield, dfield, bfield, gfield, ffield | ⏳ | 6.4, 3.2, 3.3, 3.4 | `type:feature` `layer:3-api` `priority:P1` `size:M` `agent-ready` |
| 6.6  | api: TMatrix (sphere, cluster, interaction solve, cross sections), K-batched | ⏳ | 6.4, 5.5 | `type:feature` `layer:3-api` `priority:P0` `size:L` `agent-ready` |
| 6.7  | api: TMatrixC (cylinder, cluster, cross widths) | ⏳ | 6.4, 5.6 | `type:feature` `layer:3-api` `priority:P1` `size:M` `agent-ready` |
| 6.8  | api: SMatrix/SMatrices (interface, slab, stack, star product, periodic, bands_kz) | ⏳ | 6.4, 5.7 | `type:feature` `layer:3-api` `priority:P1` `size:L` `agent-ready` |
| 6.9  | api: io — tmat.h5 load/save to/from K-batched TMatrix | ⏳ | 6.6 | `type:feature` `layer:3-api` `priority:P2` `size:M` `agent-ready` |
| 6.10  | api: EBCM Q-matrix with fixed Gauss–Legendre quadrature | ⏳ | 3.2 | `type:feature` `layer:3-api` `priority:P2` `size:M` `agent-ready` |

## E7: Validation, performance, docs & release 

Milestone: M5 Validation & release

End-to-end parity with treams examples, gradient validation, GPU tuning,
documentation and the first release.

| id | issue | status | blocked by | labels |
|---|---|---|---|---|
| 7.1  | validation: port treams integration tests (Ewald vs direct sums) | ⏳ | 4.7 | `type:test` `priority:P1` `size:M` `agent-ready` |
| 7.2  | validation: parity of the 14 treams docs/examples scripts | ⏳ | E6 | `type:test` `priority:P0` `size:L` `agent-ready` |
| 7.3  | validation: end-to-end gradient checks (cross sections wrt radius, k0, ε, positions) | ⏳ | 6.6, 2.11 | `type:test` `priority:P1` `size:M` `agent-ready` |
| 7.4  | perf: GPU tuning, K chunking, memory limits | ⏳ | 5.8 | `type:bench` `priority:P1` `size:M` `agent-ready` |
| 7.5  | docs: user documentation and treams → treax migration guide | ⏳ | E6 | `type:docs` `priority:P1` `size:M` `agent-ready` |
| 7.6  | release: packaging, versioning, PyPI | ⏳ | 7.2 | `type:infra` `priority:P2` `size:S` |
| 7.7  | docs: treams discrepancy log — decide & document behaviour | 🟢 | – | `type:docs` `priority:P2` `size:S` `agent-ready` |

