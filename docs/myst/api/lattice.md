# Lattice sums

Ewald lattice sums for 1d, 2d and 3d lattices of spherical and cylindrical waves,
direct sums used to test them, and lattice geometry. The truncation is described in
[ADR-005](../../adr/005-lattice-truncation.md).

## Lattice sums

The variants are `sw3d`, `sw2d`, `sw2d_shift`, `sw1d`, `sw1d_shift`, `cw2d`, `cw1d`,
and `cw1d_shift`. `_shift` variants accept shifts out of the lattice plane or line.
The API includes:

| Function | Purpose |
|---|---|
| `lsum{variant}(l, [m,] k, kpar, a, r, eta)` | Ewald sum with treams-compatible arguments |
| `lsum{variant}_table(lmax, k, kpar, a, r, eta=0, *, nshells=None)` | All orders through `lmax` |
| `realsum{variant}`, `recsum{variant}` and `_table` variants | Real- and reciprocal-space parts |
| `dsum{variant}(l, [m,] k, kpar, a, r, i)` | Direct sum over one or more shells |
| `lsumsw(dim, ...)`, `lsumcw(dim, ...)`, `dsumsw`, `dsumcw` | Dispatch by lattice dimension |

`k` may carry the leading `K` batch axis, and `kpar` may have one value per wave
number. `nshells` fixes the truncation as `(n_real, n_rec)` or as one shared count.

## Shell counts for traced computations

```{autofunction} treax.lattice._lsum.estimate_nshells
```

## Geometry and Ewald parameter

```{automodule} treax.lattice._geometry
:members: area, volume, reciprocal, cube, cubeedge, diffr_orders_circle
```

```{automodule} treax.lattice._ewald
:members:
```
