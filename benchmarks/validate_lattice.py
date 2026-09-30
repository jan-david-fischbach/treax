"""E4 validation (#43 [4.7]): treax lattice sums against treams over parameter grids.

For each lattice dimension (spherical sums: 1d/2d with shift, 3d; cylindrical: 1d with
shift, 2d), wave numbers (real, complex, just off a Wood anomaly), Bloch vectors and
shifts (on the lattice / at the origin, off the lattice), all modes up to ``lmax``:

* ``err``: ``max |treax - treams| / max |treams|`` per wave number (ADR-005 metric);
* ``eta``: treax's own consistency, ``max |S(eta) - S(0.8 eta)| / max |S|`` (the Ewald
  sum does not depend on eta; this needs no reference).

Where ``err`` is large and ``eta`` is small, treams is the one that is off.

Usage: ``JAX_PLATFORMS=cpu uv run --extra dev python benchmarks/validate_lattice.py``
(prints a markdown table; takes a few minutes).
"""

import itertools
import warnings

import numpy as np
import treams.lattice as la

from treax import lattice

warnings.filterwarnings("ignore")
LMAX = 10
A = {
    1: 1.1,
    2: np.array([[1.1, 0.0], [0.35, 0.95]]),
    3: np.array([[1.1, 0.0, 0.0], [0.2, 0.9, 0.0], [0.1, 0.3, 1.2]]),
}
KPAR = {
    1: [0.0, 0.37],
    2: [(0.0, 0.0), (0.21, -0.3)],
    3: [(0.0,) * 3, (0.2, -0.1, 0.3)],
}
# shifts: at the origin (on the lattice) and off the lattice; 1d/2d incl. out of line
R_SW = {1: [(0, 0, 0), (0.2, 0.1, 0.3)], 2: [(0, 0, 0), (0.2, 0.1, 0.3)],
        3: [(0,) * 3, (0.2, -0.3, 0.4)]}  # fmt: skip
R_CW = {1: [(0, 0), (0.2, 0.1)], 2: [(0, 0), (0.2, 0.1)]}


def wave_numbers(dim):
    """Real (small to large), complex, and just below a Wood anomaly."""
    ks = [0.1, 0.8, 2.5, 6.0, 12.0, 2.5 + 0.3j, 0.8 + 0.05j]
    b = lattice.reciprocal(A[dim]) if dim > 1 else np.array([[2 * np.pi / A[1]]])
    g = np.linalg.norm(np.atleast_2d(np.asarray(b))[0])
    return np.array(ks + [g * (1 - 1e-9)])


def modes(family):
    if family == "cw":
        return (np.arange(-LMAX, LMAX + 1),)
    ls, ms = np.meshgrid(np.arange(LMAX + 1), np.arange(-LMAX, LMAX + 1), indexing="ij")
    ok = np.abs(ms) <= ls
    return (ls[ok], ms[ok])


def run(family, dim, kpar, r):
    k = wave_numbers(dim)
    kp = kpar if dim == 1 else np.array(kpar, float)
    rr = np.array(r, float)
    md = modes(family)
    ours = getattr(lattice, f"lsum{family}")(dim, *md, k[:, None], kp, A[dim], rr)
    ref = getattr(la, f"lsum{family}")(dim, *md, k[:, None], kp, A[dim], rr, 0)
    eta = np.asarray(lattice.ewald_eta(0, k, A[dim], dim))[:, None] * 0.8
    ours2 = getattr(lattice, f"lsum{family}")(dim, *md, k[:, None], kp, A[dim], rr, eta)
    ours, ours2 = np.asarray(ours), np.asarray(ours2)
    fin = np.isfinite(ref) & np.isfinite(ours)
    scale = np.nanmax(np.abs(np.where(fin, ref, np.nan)), axis=1)
    err = np.nanmax(np.abs(np.where(fin, ours - ref, 0)), axis=1) / scale
    cons = np.nanmax(np.abs(np.where(fin, ours - ours2, 0)), axis=1) / scale
    return k, err, cons


def main():
    rows = []
    for family, rs in (("sw", R_SW), ("cw", R_CW)):
        for dim in sorted(rs):
            for kpar, r in itertools.product(KPAR[dim], rs[dim]):
                k, err, cons = run(family, dim, kpar, r)
                for kk, e, c in zip(k, err, cons, strict=True):
                    rows.append((family, dim, kpar, r, kk, e, c))
    print("| family | dim | kpar | r | k | err vs treams | eta consistency |")
    print("|---|---|---|---|---|---|---|")
    for family, dim, kpar, r, kk, e, c in rows:
        print(f"| {family} | {dim} | {kpar} | {r} | {kk:.6g} | {e:.1e} | {c:.1e} |")
    errs = np.array([row[5] for row in rows])
    cons = np.array([row[6] for row in rows])
    print(f"\nmax err {errs.max():.1e}, median {np.median(errs):.1e}; "
          f"max eta inconsistency {cons.max():.1e}")  # fmt: skip


if __name__ == "__main__":
    main()
