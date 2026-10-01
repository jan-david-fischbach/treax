"""Shared helpers of the examples."""

import os

import jax
import numpy as np

import treax

# Reuse compiled programs across runs (the first run of an example compiles them).
jax.config.update(
    "jax_compilation_cache_dir",
    os.environ.get("TREAX_JAX_CACHE_DIR", os.path.expanduser("~/.cache/treax-jax")),
)
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)


def grid_plane(extent_a, extent_b, npts_a, npts_b, plane="xz", c=0.0):
    """Points ``(npts_a, npts_b, 3)`` on an axis plane (``xz``, ``xy`` or ``yz``)."""
    a = np.linspace(-extent_a, extent_a, npts_a)
    b = np.linspace(-extent_b, extent_b, npts_b)
    aa, bb = np.meshgrid(a, b, indexing="ij")
    cc = np.full_like(aa, c)
    comps = {"xz": (aa, cc, bb), "xy": (aa, bb, cc), "yz": (cc, aa, bb)}[plane]
    return np.stack(comps, axis=-1)


def masked(values, valid):
    """Host array of ``values`` with NaN outside ``valid``."""
    out = np.array(values, dtype=np.result_type(np.asarray(values).dtype, float))
    out[~np.asarray(valid)] = np.nan
    return out


def intensity_map(inc, sca, grid, valid):
    """``|E_inc + E_sca|^2 / 2`` at the valid points, NaN elsewhere."""
    out = np.full(grid.shape[:-1], np.nan)
    e = inc.efield(grid[valid]).data[0] + sca.efield(grid[valid]).data[0]
    out[valid] = 0.5 * np.sum(np.abs(e) ** 2, -1)
    return out


def lattice_field(inc, sca, points, local_basis, component):
    """Field component of a periodic arrangement at many points at once.

    treams expands the lattice into a small basis around each point, one point after
    the other. Here the local bases of all points form one basis (one origin per
    point), so the lattice is expanded once; the regular waves of each block are then
    evaluated at their own origin with one ``(3, n)`` matrix.

    Args:
        inc: Incident wave (a 1d :class:`treax.PhysicsArray`).
        sca: Scattered field coefficients with ``lattice``/``kpar`` annotations.
        points: Points ``(P, 3)``.
        local_basis: ``local_basis(positions)`` returns the per-point basis for an
            array of origins (one block of modes per origin).
        component: Cartesian component (0, 1, 2) or ``None`` for all.
    """
    points = np.asarray(points)
    if len(points) == 0:
        return np.zeros((0,) if component is not None else (0, 3), complex)
    big = local_basis(points)
    coef = sca.expandlattice(basis=big).data[0]  # (P * n)
    one = local_basis(np.zeros((1, 3)))
    e0 = treax.efield(np.zeros(3), basis=one, k0=sca.k0, material=sca.material,
                      poltype=sca.poltype).data[0]  # (3, n)  # fmt: skip
    e = np.einsum(
        "in,pn->pi", np.asarray(e0), np.asarray(coef).reshape(len(points), -1)
    )
    e = e + np.asarray(inc.efield(points).data[0])
    return e if component is None else e[:, component]


def sw_local(points):
    """Spherical waves of degree 1 around each point."""
    return treax.SphericalWaveBasis.default(1, len(points), positions=points)


def cw_local(kzs):
    """Cylindrical waves with ``|m| <= 1`` and the given ``kzs`` around each point."""

    def make(points):
        return treax.CylindricalWaveBasis.default(kzs, 1, len(points), positions=points)

    return make
