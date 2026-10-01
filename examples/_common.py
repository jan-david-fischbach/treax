"""Shared helpers of the examples."""

import numpy as np

import treax


def grid_plane(extent_a, extent_b, npts_a, npts_b, plane="xz", c=0.0):
    """Points ``(npts_a, npts_b, 3)`` on an axis plane (``xz``, ``xy`` or ``yz``)."""
    a = np.linspace(-extent_a, extent_a, npts_a)
    b = np.linspace(-extent_b, extent_b, npts_b)
    aa, bb = np.meshgrid(a, b, indexing="ij")
    cc = np.full_like(aa, c)
    comps = {"xz": (aa, cc, bb), "xy": (aa, bb, cc), "yz": (cc, aa, bb)}[plane]
    return np.stack(comps, axis=-1)


def intensity_map(inc, sca, grid, valid):
    """``|E_inc + E_sca|^2 / 2`` at the valid points, NaN elsewhere."""
    out = np.full(grid.shape[:-1], np.nan)
    e = inc.efield(grid[valid]).data[0] + sca.efield(grid[valid]).data[0]
    out[valid] = 0.5 * np.sum(np.abs(e) ** 2, -1)
    return out


def lattice_field(inc, sca, grid, valid, component, basis_at):
    """Field component of a periodic arrangement point by point (treams' recipe).

    At each valid point the scattered field is expanded from the lattice into a basis
    ``basis_at(r)`` around the point and evaluated there.
    """
    vals = []
    for r in grid[valid]:
        field = sca.expandlattice(basis=basis_at(r)).efield(r)
        vals.append(inc.efield(r).data[0][component] + field.data[0][component])
    out = np.full(grid.shape[:-1], np.nan, complex)
    out[valid] = vals
    return out


def sw_at(r):
    """Spherical wave basis of degree 1 around ``r``."""
    return treax.SphericalWaveBasis.default(1, positions=[r])
