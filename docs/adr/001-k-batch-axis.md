# ADR-001: The wavenumber is a leading batch axis `K`

- Status: accepted
- Issue: E0 bootstrap
- Date: 2026-09-26

## Context
In treams every physics object has one real scalar `k0` (`_core.py:1155`,
`_tmatrix.py:87`). Spectra are handled as object arrays of separate TMatrix objects
(`io.py:626`). The Cython ufuncs broadcast over `k` elementwise but share nothing between
wavenumbers. On accelerators throughput comes from batching, and most workflows (spectra,
band structures, dispersive materials, broadband optimisation) need many wavenumbers.

## Decision
* Every kernel from layer 1 upwards accepts `k` of shape `(K,)` (or broadcastable) and
  returns a leading `K` axis.
* Layer 3 objects store `k0: (K,)`, materials `(K,)` or scalars, and matrices `(K, N, N)`.
  A single frequency is `K = 1` and is not squeezed.
* Mode structure (the basis) is shared across `K`. Different bases per k are not supported
  inside one object.
* Memory is controlled by chunking over `K` (`lax.map(..., batch_size=)`).

## Consequences
* The API differs from treams in that `k0` is an array. The compatibility layer (E6)
  accepts scalars and promotes them to `(1,)`.
* Static structure (indices, coefficient tensors, lattice points) is computed once per
  basis and reused for all `K`.
