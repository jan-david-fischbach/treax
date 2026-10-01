# Lattice sums (`treax.lattice`)

Ewald lattice sums for 1d, 2d and 3d lattices of spherical and cylindrical waves, the
direct sums used to test them, and lattice geometry (port of `treams.lattice`; the
truncation is explained in [ADR-005](../adr/005-lattice-truncation.md)).

## Lattice sums

The functions are generated for the variants `sw3d`, `sw2d`, `sw2d_shift`, `sw1d`,
`sw1d_shift`, `cw2d`, `cw1d`, `cw1d_shift` (spherical/cylindrical waves; `_shift`:
shift vectors out of the lattice plane/line):

| function | content |
|---|---|
| `lsum{variant}(l, [m,] k, kpar, a, r, eta)` | treams' signature: the Ewald sum for the given orders |
| `lsum{variant}_table(lmax, k, kpar, a, r, eta=0, *, nshells=None)` | all orders up to `lmax` at once (`(..., lmax + 1, 2 lmax + 1)` for spherical, `(..., 2 lmax + 1)` for cylindrical waves) |
| `realsum{variant}`, `recsum{variant}` (and `_table`) | the real- and reciprocal-space parts |
| `dsum{variant}(l, [m,] k, kpar, a, r, i)` | the direct sum over shell `i`, or over many shells at once for an index array `i` |
| `lsumsw(dim, ...)`, `lsumcw(dim, ...)`, `dsumsw`, `dsumcw` | dispatch on the lattice dimension like treams |

`k` may carry a leading `K` axis (and `kpar` one value per wave number); `nshells`
fixes the truncation, `(n_real, n_rec)` or one count for both. Otherwise a host pre-pass
picks it for the tolerance 1e-10 from concrete inputs, and for traced inputs treams'
fixed cap is used.

## Shell counts for traced computations

::: treax.lattice._lsum.estimate_nshells

## Geometry and Ewald parameter

::: treax.lattice._geometry
    options:
      members: [area, volume, reciprocal, cube, cubeedge, diffr_orders_circle]

::: treax.lattice._ewald
