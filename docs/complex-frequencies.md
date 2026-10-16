# Complex frequencies

T-matrices at complex frequencies give the resonances (quasi-normal modes) of a
structure as poles in the lower half of the complex `k0` plane. For that, every square
root, power and incomplete gamma function on the way must be continued analytically
from the real axis instead of taking its principal branch.
[treaaams](https://github.com/jan-david-fischbach/treaaams) is the derivative of treams
that does this with a set of source patches; treax ports that changeset behind
`treax.config`.

```python
import treax

treax.config.complex_frequency()  # treaaams' branch cuts; False restores treams'
k0 = 0.0127 - 3e-3j  # complex vacuum wave number
cyl = treax.TMatrixC.cylinder([0], 2, k0, 55.0, [16 + 0.2j, 3.0])
tm = treax.TMatrixC.cluster([cyl] * 3, positions).interaction.solve()
```

The defaults reproduce treams exactly. The settings are read when a function is traced;
set them before the first call of your own jitted programs (treax's jitted kernels take
them as static arguments).

| setting | default (treams) | `complex_frequency()` (treaaams) | used in |
|---|---|---|---|
| `BRANCH_CUT_SQRT_KZ` | `None` (root with `Im >= 0`) | `-pi / 2` | `misc.wave_vec_z`, `Material.kzs`/`krhos` |
| `BRANCH_CUT_INCGAMMA` | `pi` | `pi / 2` | `special.incgamma` (half-integer orders), Ewald sums |
| `BRANCH_CUT_CPOW` | `-pi` | `-pi / 2` | `(-z)^n` in the reduced incomplete gamma function |
| `BRANCH_CUT_SQRT_MIE_N` | `-pi` | `-pi` | refractive index (spheres), `k_rho` (cylinders) |
| `BRANCH_CUT_SQRT_MIE_Z` | `-pi` | `-pi` | impedance (spheres) |
| `SINGULARITY_REDINCGAMMA` | `1e-7` | | regularized value at `z = 0` |
| `SINGULARITY_THRESH_REDINCGAMMA` | `1e-12` | | threshold of `|z|^2` for it |

All angles follow treaaams' convention: an angle `phi` puts the cut along `arg = phi` of
the argument, on the branch that contains the positive real axis (`arg` in
`(phi - 2 pi, phi]` for `phi >= 0`, in `(phi, phi + 2 pi]` otherwise), so `+-pi` are
the principal branches.

## treaaams patches in treax

| treaaams patch | treax |
|---|---|
| `010` single BLAS thread | not needed (XLA) |
| `011` `angled_cpow`, `angled_sqrt` | `special.angled_cpow`, `special.angled_sqrt` |
| `012` branch cut configuration | `treax.config` (`_config.py`), with the same setters |
| `013`/`014` incomplete gamma with a rotated cut, `unshifted_incgamma` | `special.incgamma(_table)`, `special.unshifted_incgamma(_table)` (D43) |
| `015` configurable Ewald singularity and `cpow` cut | `lattice/_reciprocal.py` `_redincgamma` |
| `020`-`022`, `023-allow-complex-k0-tmat` complex `k0`, `kz` | `TMatrix.sphere`, `TMatrixC.cylinder`; also `SMatrices.interface`, which treaaams still rejects (D42) |
| `023-allow-choice-bc-sqrt-kz` | `misc.angled_sqrt`, `misc.wave_vec_z` (D44) |
| `030` no `ky` flip (cylindrical waves to plane waves) | `cw.periodic_to_pw(direction=...)` (D45) |
| `031` no `k_rho` flip in the cylindrical fields | already so in treax (`_fields.py`) |
| `040`/`041` direction instead of the `kz` flip (spherical waves to plane waves) | `sw.periodic_to_pw(direction=...)` (D45) |
| `050` configurable Mie cuts, complex size parameters | `coeffs.mie(_table)`, `coeffs.mie_cyl(_table)` |
| `090` message for more positions than T-matrices | `TMatrix(C).cluster` |

## Validation

`tests/unit/test_complex_frequency.py` compares with treaaams (live, marker
`treaaams`, installed with the `oracle` extra) and checks the analytic continuation:
Cauchy-Riemann for cluster T-matrices of cylinders and spheres in both half planes,
continuity across the real axis for clusters, sphere arrays and the lattice sums, and
unchanged values on the real axis.

**Known limitation.** The shifted lattice sums (`lsumsw2d_shift`, `lsumsw1d_shift`,
`lsumcw1d_shift`; periodic arrays evaluated out of their plane or line) use Kambe
integrals that are not yet continued below the real axis; they jump across it (treaaams
too, and it returns NaN for some of them). The tests mark this as an expected failure.
