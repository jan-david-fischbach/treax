"""Direct lattice sums, one shell per call (issue #42 [4.6]).

Port of ``treams/lattice/_dsum.pyx``: the slowly (or not) converging direct sums of
outgoing waves over the lattice points of shell ``i``, the test oracle of the Ewald
sums (summing shells ``0 .. N`` approaches ``lsum*`` for ``Im k > 0``).

As in treams, lattice point ``n`` sits at ``R = n @ a`` (rows of ``a``), the phase is
``exp(+i kpar . R)`` and the wave is evaluated at ``-r - R``; the 1d sums (lattice
along z for ``sw1d``, along x for ``cw1d``) pair the points of a shell at the edge
case ``|r| = |a|/2`` like treams. ``dsum*_table(lmax, k, kpar, a, r, i)`` returns all
modes (layouts as the other lattice tables); ``dsum*(l, [m,] k, kpar, a, r, i)``
have treams' signatures, ``dsumsw``/``dsumcw(dim, ...)`` dispatch on the dimension.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np

from treax.special import hankel1_table, sph_harm_table, spherical_hankel1_table

from . import _lsum
from . import _real as R
from ._geometry import cubeedge

VARIANTS = [
    "sw3d",
    "sw2d",
    "sw2d_shift",
    "sw1d",
    "sw1d_shift",
    "cw2d",
    "cw1d",
    "cw1d_shift",
]


def _safe_polar(c, valid):
    cs = jnp.where(valid[..., None], c, 1.0)
    return jnp.sqrt(jnp.sum(cs * cs, -1)), jnp.arctan2(cs[..., 1], cs[..., 0]), cs


def _f_sw3d(lmax, k, coord, valid):
    """``h_l(k rho) Y_lm(theta, phi)`` at ``coord (..., P, 3)`` -> (..., P, L, M)."""
    rho, phi, cs = _safe_polar(coord, valid)
    theta = jnp.arccos(jnp.clip(cs[..., 2] / rho, -1, 1))
    h = spherical_hankel1_table(lmax, k[..., None] * rho)
    return h[..., None] * sph_harm_table(lmax, phi, theta)


def _f_cw2d(lmax, k, coord, valid):
    """``H_l(k rho) e^{i l phi}`` at ``coord (..., P, 2)`` -> (..., P, 2 lmax + 1)."""
    rho, phi, _ = _safe_polar(coord, valid)
    ls = np.arange(-lmax, lmax + 1)
    return hankel1_table(lmax, k[..., None] * rho) * jnp.exp(1j * ls * phi[..., None])


def _shell_sum(t, valid, phase):
    return R._masked_sum(t, valid, phase)


def _plane(lmax, k, kpar, a, r, i, dim, fn, rdim):
    """Shell ``i`` of a 2d/3d lattice: ``sum_R e^{i kpar . R} fn(-r - R)``."""
    pts = jnp.asarray(cubeedge(dim, i), float) @ a  # (P, dim)
    rv = jnp.pad(pts, ((0, 0), (0, rdim - dim))) if rdim > dim else pts
    coord = -r[..., None, :] - rv
    valid = jnp.any(coord != 0, -1)
    phase = jnp.exp(1j * jnp.sum(kpar[..., None, :] * pts, -1))
    return _shell_sum(fn(lmax, k, coord, valid), valid, phase)


def _line_points(a, r, i):
    """Treams' 1d shell: positions (..., 2), signed shifts (...), weights (2,)."""
    edge = jnp.abs(a * 0.5) == jnp.abs(r)
    aa = jnp.abs(a)
    gen = jnp.broadcast_to(jnp.stack([a * i, -a * i]), r.shape + (2,))
    edg = jnp.broadcast_to(jnp.stack([aa * i, -aa * (i + 1)]), r.shape + (2,))
    pos = jnp.where(edge[..., None], edg, gen)
    rr = jnp.where(edge, jnp.abs(r), r)
    w = jnp.where(edge[..., None], 1.0, jnp.array([1.0, 0.0 if i == 0 else 1.0]))
    return pos, rr, w


def _line(lmax, k, kpar, a, r, i, cyl):
    """``dsumsw1d`` / ``dsumcw1d`` (``_dsum.pyx:88-150``)."""
    pos, rr, w = _line_points(a, r, i)
    ra = rr[..., None] + pos  # (..., 2)
    valid = (ra != 0) & (w != 0)
    x = k[..., None] * jnp.abs(jnp.where(valid, ra, 1.0))
    if cyl:
        ls = np.arange(-lmax, lmax + 1)
        t = hankel1_table(lmax, x)
        norm = 1.0
    else:
        ls = np.arange(lmax + 1)
        t = spherical_hankel1_table(lmax, x)
        norm = np.sqrt((2 * ls + 1) / (4 * np.pi))
    sign = jnp.where(ra[..., None] > 0, (-1.0) ** ls, 1.0)
    phase = w * jnp.exp(1j * kpar[..., None] * pos)
    s = _shell_sum(t * sign * norm, valid, phase)
    zero = (r == 0) & (i == 0)
    return jnp.where(zero[..., None], 0, s)


@functools.partial(jax.jit, static_argnums=(0, 1, 2))
def _run(variant, lmax, i, k, kpar, a, r):
    if variant in ("sw3d", "sw2d_shift"):
        dim = 3 if variant == "sw3d" else 2
        s = _plane(lmax, k, kpar, a, r, i, dim, _f_sw3d, 3)
    elif variant == "sw2d":

        def fn(lmax, k, coord, valid):
            rho, phi, _ = _safe_polar(coord, valid)
            h = spherical_hankel1_table(lmax, k[..., None] * rho)
            return h[..., None] * sph_harm_table(lmax, phi, np.pi / 2)

        s = _plane(lmax, k, kpar, a, r, i, 2, fn, 2)
        ls, ms = R._sw_modes(lmax)
        s = jnp.where((ls + ms) % 2 == 1, 0, s)
    elif variant == "cw2d":
        s = _plane(lmax, k, kpar, a, r, i, 2, _f_cw2d, 2)
    elif variant in ("sw1d", "cw1d"):
        return _line(lmax, k, kpar, a, r, i, variant == "cw1d")
    elif variant == "sw1d_shift":
        # treams: on the axis if r_y = r_z = 0, then the axial shift is r_x (D29)
        onaxis = (r[..., 1] == 0) & (r[..., 2] == 0)
        s1 = _line(lmax, k, kpar, a, r[..., 0], i, cyl=False)
        ms = np.arange(-lmax, lmax + 1)
        s1 = jnp.where(ms == 0, s1[..., None], 0)
        z = jnp.stack([a * i, -a * i])  # lattice along z
        pts = jnp.stack([jnp.zeros(2), jnp.zeros(2), z], -1)
        coord = -r[..., None, :] - pts
        valid = jnp.any(coord != 0, -1) & jnp.array([True, i != 0])
        phase = jnp.exp(1j * kpar[..., None] * z)
        s3 = _shell_sum(_f_sw3d(lmax, k, coord, valid), valid, phase)
        return jnp.where(onaxis[..., None, None], s1, s3)
    else:  # cw1d_shift
        online = r[..., 1] == 0
        s1 = _line(lmax, k, kpar, a, r[..., 0], i, cyl=True)
        x = jnp.stack([a * i, -a * i])
        pts = jnp.stack([x, jnp.zeros(2)], -1)
        coord = -r[..., None, :] - pts
        valid = jnp.any(coord != 0, -1) & jnp.array([True, i != 0])
        phase = jnp.exp(1j * kpar[..., None] * x)
        s2 = _shell_sum(_f_cw2d(lmax, k, coord, valid), valid, phase)
        return jnp.where(online[..., None], s1, s2)
    zero = jnp.all(r == 0, -1) & (i == 0)
    return jnp.where(zero.reshape(zero.shape + (1,) * (s.ndim - zero.ndim)), 0, s)


_DIMS = {
    "sw3d": (3, 3),
    "sw2d": (2, 2),
    "sw2d_shift": (2, 3),
    "cw2d": (2, 2),
    "sw1d_shift": (1, 3),
    "cw1d_shift": (1, 2),
}


def _table(variant):
    def dsum_table(lmax, k, kpar, a, r, i):
        i = int(i)
        if i < 0:
            raise ValueError(f"the shell index must be >= 0, got {i}")
        k = jnp.asarray(k)
        k = k.astype(jnp.result_type(k.dtype, complex))
        if variant in ("sw1d", "cw1d"):
            a = R._lattice(a, 1)
            k, _, kpar, r = R._batch1d(k, k, R._scalar(kpar), R._scalar(r))
        elif variant in ("sw1d_shift", "cw1d_shift"):
            a = R._lattice(a, 1)
            r = R._vec(r, _DIMS[variant][1])
            k, _, kpar, _ = R._batch1d(k, k, R._scalar(kpar), r[..., 0])
            r = jnp.broadcast_to(r, k.shape + r.shape[-1:])
        else:
            dim, rdim = _DIMS[variant]
            a = R._lattice(a, dim)
            k, _, (kpar, r) = R._batch(k, k, R._vec(kpar, dim), R._vec(r, rdim))
        return _run(variant, lmax, i, k, kpar, a, r)

    dsum_table.__name__ = f"dsum{variant}_table"
    dsum_table.__doc__ = f"""Direct sum over shell ``i``, all modes (``dsum{variant}``).

    Port of ``dsum{variant}`` (``treams/lattice/_dsum.pyx``). ``i`` is a static
    shell index; the other arguments and the output layout are as for
    :func:`lsum{variant}_table`. Exactly 0 for ``r = 0``, ``i = 0`` (as treams).
    """
    return dsum_table


TABLES = {f"dsum{v}_table": _table(v) for v in VARIANTS}


def _scalar(variant):
    table = TABLES[f"dsum{variant}_table"]
    layout = _lsum.LAYOUT[variant]

    def run(l, m, k, kpar, a, r, i):  # noqa: E741
        l = _lsum._static(l, "l")  # noqa: E741
        m = _lsum._static(m, "m") if m is not None else np.zeros_like(l)
        lmax = _lsum._lmax_bucket(int(np.max(np.abs(l))) if l.size else 0)
        return _lsum._gather(table(lmax, k, kpar, a, r, i), layout, l, m)

    if layout == "lm":

        def f(l, m, k, kpar, a, r, i):  # noqa: E741
            return run(l, m, k, kpar, a, r, i)

    else:

        def f(l, k, kpar, a, r, i):  # noqa: E741
            return run(l, None, k, kpar, a, r, i)

    f.__name__ = f"dsum{variant}"
    f.__doc__ = f"""treams-compatible ``dsum{variant}``: shell ``i`` for static modes.

    Gathers from :func:`dsum{variant}_table` like :func:`lsum{variant}`.
    """
    return f


SCALAR = {f"dsum{v}": _scalar(v) for v in VARIANTS}


def dsumsw(dim, l, m, k, kpar, a, r, i):  # noqa: E741
    """``treams.lattice.dsumsw``: dispatch on the lattice dimension.

    1 -> ``dsumsw1d_shift``, 2 -> ``dsumsw2d_shift``, 3 -> ``dsumsw3d``.

    Raises:
        ValueError: For another ``dim``.
    """
    if dim not in _lsum.SW_DIM:
        raise ValueError(f"invalid dimension '{dim}'")
    return SCALAR[f"dsum{_lsum.SW_DIM[dim]}"](l, m, k, kpar, a, r, i)


def dsumcw(dim, l, k, kpar, a, r, i):  # noqa: E741
    """``treams.lattice.dsumcw``: dispatch on the lattice dimension.

    1 -> ``dsumcw1d_shift``, 2 -> ``dsumcw2d``.

    Raises:
        ValueError: For another ``dim``.
    """
    if dim not in _lsum.CW_DIM:
        raise ValueError(f"invalid dimension '{dim}'")
    return SCALAR[f"dsum{_lsum.CW_DIM[dim]}"](l, k, kpar, a, r, i)


__all__ = sorted([*TABLES, *SCALAR, "dsumcw", "dsumsw"])
globals().update(TABLES)
globals().update(SCALAR)
