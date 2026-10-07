"""Real-space parts of the Ewald lattice sums (issue #39 [4.3]).

Port of ``realsum{sw3d,sw2d,sw2d_shift,sw1d,sw1d_shift,cw2d,cw1d,cw1d_shift}`` and
their summands ``_realsw``, ``_realsw2d``, ``_realsw1d``, ``_realcw``, ``_realcw1d``
(``treams/lattice/_esum.pyx:385-900``).

Each function evaluates the whole mode table at once (ADR-002): one Kambe order table
per point serves all ``l``. The truncation follows ADR-005: a static cube
``[-N, N]^d`` of lattice points, summed in blocks of whole shells with ``lax.scan``.
``N`` is ``nshells`` if given; otherwise a host pre-pass picks it from concrete inputs
(rounded up to a small set of buckets to limit recompilation), and inside a
transformation over the inputs it falls back to treams' maximum (199, 19, 9 shells in
1d, 2d, 3d). treams instead stops per element once a shell changes the sum by less
than 1e-10.

Batching: ``k`` and ``eta`` broadcast with the leading axes of ``kpar`` and ``r``
(for example a leading ``K`` axis); the lattice ``a`` is a single lattice. Lattice
point ``n`` sits at ``R = -n @ a`` (the rows of ``a`` are the lattice vectors) with
the phase ``exp(-i kpar . R)``; the 1d sums use ``R = a n`` with ``exp(+i kpar R)``,
as treams. Points that coincide with the evaluation point (``R = r``, e.g. the origin
for ``r = 0``) are left out, as treams does for ``r = 0``.
"""

import contextvars
import functools
import math
import threading

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import io_callback
from jax.typing import ArrayLike

from treax import _config
from treax.special import intkambe_table, sph_harm_table

from ._ewald import ewald_eta
from ._geometry import cube

__all__ = [
    "realsumcw1d_shift_table",
    "realsumcw1d_table",
    "realsumcw2d_table",
    "realsumsw1d_shift_table",
    "realsumsw1d_table",
    "realsumsw2d_shift_table",
    "realsumsw2d_table",
    "realsumsw3d_table",
]

#: treams' largest shell index per lattice dimension (``range(start, 200/20/10)``)
MAX_SHELLS = {1: 199, 2: 19, 3: 9}
#: ADR-005 buckets for the shell count, capped at ``MAX_SHELLS``
BUCKETS = (2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128)
#: lattice points per block of the shell-block scan
BLOCK = 1024
#: treams' stopping threshold (absolute change of the sum per shell)
TOL = 1e-10


# ------------------------------------------------------------------ point sets


def _shell_sorted(dim, n):
    pts = cube(dim, n)
    order = np.argsort(np.abs(pts).max(axis=1), kind="stable")
    return pts[order]


def _blocks(dim, n):
    """Cube ``[-n, n]^dim`` sorted by shell, in padded blocks ``(nb, bs, dim)``."""
    pts = _shell_sorted(dim, n)
    nb = -(-len(pts) // BLOCK)
    bs = -(-len(pts) // nb)
    out = np.zeros((nb * bs, dim), np.float64)
    mask = np.zeros(nb * bs, bool)
    out[: len(pts)] = pts
    mask[: len(pts)] = True
    return out.reshape(nb, bs, dim), mask.reshape(nb, bs)


def _block_sum(term_fn, dim, n):
    """``sum_blocks term_fn(points, mask)`` over the cube, scanned for > 1 block."""
    blocks, masks = _blocks(dim, n)
    if len(blocks) == 1:
        return term_fn(jnp.asarray(blocks[0]), jnp.asarray(masks[0]))
    first = term_fn(jnp.asarray(blocks[0]), jnp.asarray(masks[0]))

    @jax.checkpoint
    def body(s, blk):
        return s + term_fn(*blk), None

    s, _ = jax.lax.scan(body, first, (jnp.asarray(blocks[1:]), jnp.asarray(masks[1:])))
    return s


# ------------------------------------------------------------------ pre-pass


def _concrete(*xs):
    try:
        return [np.asarray(x) for x in xs]
    except (jax.errors.TracerArrayConversionError, jax.errors.ConcretizationTypeError):
        return None


def _bucket(n, dim):
    cap = MAX_SHELLS[dim]
    for b in BUCKETS:
        if n <= b <= cap:
            return b
    return cap


def _plane_spacing(a, dim):
    """Distance of neighbouring lattice planes (lower bound of the shell radius)."""
    if dim == 1:
        return abs(float(a))
    a = np.asarray(a, float)
    if dim == 2:
        return abs(np.linalg.det(a)) / np.linalg.norm(a, axis=1).max()
    cr = [np.linalg.norm(np.cross(a[i], a[j])) for i, j in ((0, 1), (1, 2), (0, 2))]
    return abs(np.linalg.det(a)) / max(cr)


def _real_nshells(dim, lmax, k, a, r, eta, order0, tol=TOL):
    """Host pre-pass (ADR-005): smallest shell index with negligible real-space tail.

    Bounds ``|x^l I_n(x, eta)|``, ``n = 2l + order0`` (``order0 = 0`` spherical,
    ``-1`` cylindrical), by ``eta^(n-1) exp(1/(2 eta^2) - (x eta)^2/2) / x^2`` at the
    distance of shell ``N``, times the number of points of the shell. Returns
    ``MAX_SHELLS[dim]`` if the inputs are traced or the bound is not usable.
    """
    cap = MAX_SHELLS[dim]
    vals = _concrete(k, a, r, eta)
    if vals is None:
        return cap
    k, a, r, eta = vals
    k, eta = np.broadcast_arrays(k, eta)
    k, eta = np.ravel(k), np.ravel(eta)
    ea = np.abs(eta)
    if not (np.all(np.isfinite(k * eta)) and np.all(ea > 0)):
        return cap
    h = _plane_spacing(a, dim)
    rn = np.linalg.norm(np.reshape(r, (-1, r.shape[-1])), axis=1).max()
    ns = np.arange(1, cap + 1)[:, None, None]  # (N, 1, 1), then (l, element)
    lab = np.arange(lmax + 1)[None, :, None]
    rho = np.maximum(ns * h - rn, 1e-300)
    xe2 = np.real((k * eta) ** 2) * rho**2  # Re (x eta)^2, (N, 1, E)
    if np.any(xe2[-1] <= 0):
        return cap
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        logt = (
            lab * np.log(np.abs(k) * rho)
            + (2 * lab + order0 - 1) * np.log(ea)
            - 0.5 * xe2
            + 0.5 / ea**2
            - np.log(xe2 / ea**2)
        )
    size = (2 * ns[:, 0, 0] + 1) ** dim - (2 * ns[:, 0, 0] - 1) ** dim
    logb = logt.max(axis=(1, 2)) + np.log(size) + np.log(2.0)
    ok = logb < np.log(tol * 1e-3)
    tail = np.flip(np.logical_and.accumulate(np.flip(ok)))
    if not tail.any():
        return cap
    return _bucket(int(tail.argmax()) + 1, dim)


# ------------------------------------------------------------------ helpers


def _prep(k, eta, a, dim):
    k = jnp.asarray(k)
    k = k.astype(jnp.result_type(k.dtype, float))
    eta = ewald_eta(eta, k, a, dim)
    return k, eta


def _vec(v, d):
    v = jnp.asarray(v)
    v = v.astype(jnp.result_type(v.dtype, float))
    if v.shape[-1:] != (d,):
        raise ValueError(f"expected a vector of length {d}, got shape {v.shape}")
    return v


def _lattice(a, dim):
    a = jnp.asarray(a)
    a = a.astype(jnp.result_type(a.dtype, float))
    if dim == 1:
        if a.ndim:
            raise ValueError("the 1d lattice constant must be a scalar")
    elif a.shape != (dim, dim):
        raise ValueError(f"the lattice vectors must have shape ({dim}, {dim})")
    return a


#: set by :func:`treax.lattice.estimate_nshells`: the shell counts are recorded and the
#: sums are not evaluated
_RECORD = contextvars.ContextVar("treax_lattice_record", default=None)


#: set by :func:`treax.lattice.estimate_nshells` while tracing: a list that collects
#: ``(part, prepass, vals)`` of the sums with traced inputs (returned by the program);
#: None: the inputs reach the host through a callback instead
_SINK = contextvars.ContextVar("treax_lattice_sink", default=None)

_RECORD_LOCK = threading.Lock()


def _has_cpu():
    """Whether host callbacks work: they place their inputs on a CPU device."""
    try:
        return bool(jax.local_devices(backend="cpu"))
    except RuntimeError:  # JAX_PLATFORMS without "cpu"
        return False


def _record(part, n, rec=None):
    rec = _RECORD.get() if rec is None else rec
    if rec is not None:
        with _RECORD_LOCK:
            rec[part] = max(rec.get(part, 0), n)
    return n


def _prepass(part, prepass, cap, *vals):
    """Shell count of the pre-pass ``prepass(*vals)``, recorded while estimating.

    While :func:`treax.lattice.estimate_nshells` traces with abstract inputs, the
    sum uses ``cap`` (it is not evaluated) and the pre-pass runs later with the
    concrete ``vals``: they are outputs of the traced program (``_SINK``) or, inside
    ``vmap`` or loops, where they cannot leave the trace, go to the host through a
    callback when the program executes.
    """
    rec = _RECORD.get()
    if rec is not None and _concrete(*vals) is None:
        sink = _SINK.get()
        if sink is not None:
            sink.append((part, prepass, vals))
            return cap
        if not _has_cpu():  # no host callbacks: treams' cap (prepass of traced vals)
            return _record(part, prepass(*vals))

        def host(*vals):
            _record(part, prepass(*vals), rec)

        io_callback(host, None, *vals)  # effectful: XLA keeps it
        return cap
    return _record(part, prepass(*vals))


def _check_nshells(nshells):
    nshells = int(nshells)
    if nshells < 0:
        raise ValueError(f"nshells must be >= 0, got {nshells}")
    return nshells


def _nshells(nshells, dim, lmax, k, a, r, eta, *, order0):
    if nshells is None:

        def prepass(k, a, r, eta):
            return _real_nshells(dim, lmax, k, a, r, eta, order0=order0)

        return _prepass("real", prepass, MAX_SHELLS[dim], k, a, r, eta)
    return _record("real", _check_nshells(nshells))


def _radial(x, eta, lmax, cyl):
    """``x^l I_{2l}(x)`` (spherical) or ``x^l I_{2l-1}(x)`` (cylindrical), l <= lmax."""
    nmin = -1 if cyl else 0
    ik = intkambe_table(nmin, 2 * lmax + nmin, x, eta, step=2)  # one parity
    return x[..., None] ** np.arange(lmax + 1) * ik


def _safe(valid, x, fill=1.0):
    return jnp.where(valid, x, fill)


def _sph_terms(coord, valid, k, eta, lmax):
    """``x^l I_{2l}(x) Y_lm(theta, phi)`` for cartesian ``coord (..., P, 3)``."""
    cs = _safe(valid[..., None], coord)
    rho = jnp.sqrt(jnp.sum(cs * cs, axis=-1))
    # theta = arctan2(rho_xy, z), phi = 0 on the z axis: finite gradients there (the
    # lattice moves along the axis), unlike arccos(z / rho) and arctan2(0, 0) (#131)
    rxy2 = cs[..., 0] ** 2 + cs[..., 1] ** 2
    axis = rxy2 == 0
    rxy = jnp.where(axis, 0.0, jnp.sqrt(jnp.where(axis, 1.0, rxy2)))
    theta = jnp.arctan2(rxy, cs[..., 2])
    phi = jnp.where(
        axis, 0.0, jnp.arctan2(cs[..., 1], jnp.where(axis, 1.0, cs[..., 0]))
    )
    x = k[..., None] * rho
    rad = _radial(x, eta[..., None], lmax, cyl=False)  # (..., P, L)
    return rad[..., None] * sph_harm_table(lmax, phi, theta)  # (..., P, L, M)


def _cyl_terms(coord, valid, k, eta, lmax):
    """``x^|l| I_{2|l|-1}(x) e^{i l phi}``, times ``(-1)^l`` for ``l < 0``."""
    cs = _safe(valid[..., None], coord)
    rho = jnp.sqrt(jnp.sum(cs * cs, axis=-1))
    phi = jnp.arctan2(cs[..., 1], cs[..., 0])
    x = k[..., None] * rho
    rad = _radial(x, eta[..., None], lmax, cyl=True)  # (..., P, lmax + 1)
    ls = np.arange(-lmax, lmax + 1)
    pref = np.where(ls < 0, (-1.0) ** ls, 1.0)
    return rad[..., np.abs(ls)] * pref * jnp.exp(1j * ls * phi[..., None])


def _masked_sum(t, valid, phase):
    """Sum ``t (..., P, *modes)`` over the valid points with ``phase (..., P)``."""
    nmodes = t.ndim - valid.ndim
    w = jnp.where(valid, phase, 0)
    return jnp.sum(t * w.reshape(w.shape + (1,) * nmodes), axis=valid.ndim - 1)


def _nonzero(coord):
    return jnp.any(coord != 0, axis=-1)


def _sw_modes(lmax):
    ls = np.arange(lmax + 1)[:, None]
    ms = np.arange(-lmax, lmax + 1)[None, :]
    return ls, ms


# ---------------------------------------------------------- 3d, 2d lattices


def _sum2d3d(dim, lmax, k, eta, kpar, a, r, nshells, coord_dims, terms_fn):
    """Common loop: ``R = -n @ a``, ``coord = (R - r_par, -r_perp)``."""

    def term(p, m):
        vec = -(p @ a)  # (P, dim)
        pad = coord_dims - dim
        vec3 = jnp.pad(vec, ((0, 0), (0, pad))) if pad else vec
        coord = vec3 - r[..., None, :]  # (..., P, coord_dims)
        valid = m & _nonzero(coord)
        t = terms_fn(coord, valid, k, eta, lmax)
        phase = jnp.exp(-1j * jnp.sum(vec * kpar[..., None, :], axis=-1))
        return _masked_sum(t, valid, phase)

    return _block_sum(term, dim, nshells)


def _batch(k, eta, *vecs):
    shape = jnp.broadcast_shapes(k.shape, eta.shape, *(v.shape[:-1] for v in vecs))
    k, eta = jnp.broadcast_to(k, shape), jnp.broadcast_to(eta, shape)
    return k, eta, [jnp.broadcast_to(v, shape + v.shape[-1:]) for v in vecs]


_CORES = {}


def _core(fn):
    _CORES[fn.__name__.removeprefix("_core_")] = fn
    return fn


@functools.partial(jax.jit, static_argnums=(0, 1, 2, 8))
def _run_jit(name, lmax, n, k, eta, kpar, a, r, config=None):
    # ``config``: the branch cut settings read while tracing, as part of the cache key
    return _CORES[name](lmax, n, k, eta, kpar, a, r)


def _run(name, lmax, n, k, eta, kpar, a, r):
    """The sums after the host pre-pass, jitted per (variant, lmax, shell count).

    While :func:`treax.lattice.estimate_nshells` records, zeros of the result's shape.
    """
    if _RECORD.get() is not None:
        out = jax.eval_shape(
            functools.partial(_run_jit, name, lmax, n), k, eta, kpar, a, r
        )
        return jnp.zeros(out.shape, out.dtype)
    return _run_jit(name, lmax, n, k, eta, kpar, a, r, _config.snapshot())


@_core
def _core_sw3d(lmax, n, k, eta, kpar, a, r):
    s = _sum2d3d(3, lmax, k, eta, kpar, a, r, n, 3, _sph_terms)
    s = -1j * np.sqrt(2 / np.pi) * s
    ls, _ = _sw_modes(lmax)
    sym = jnp.all(kpar == 0, -1) & jnp.all(r == 0, -1)
    return jnp.where(sym[..., None, None] & (ls % 2 == 1), 0, s)


def realsumsw3d_table(
    lmax: int,
    k: ArrayLike,
    kpar: ArrayLike,
    a: ArrayLike,
    r: ArrayLike,
    eta: ArrayLike = 0,
    *,
    nshells: int | None = None,
) -> jnp.ndarray:
    r"""Real-space sum of a 3d lattice, spherical solutions, all ``l <= lmax``.

    Port of ``realsumsw3d`` (``_esum.pyx:825-870``):

    .. math::

        -i \sqrt{2/\pi} \sum_R (k \rho)^l I_{2l}(k \rho, \eta) Y_{lm}(\theta, \varphi)
        e^{-i k_\parallel \cdot R}

    with ``(rho, theta, phi)`` the spherical coordinates of ``R - r``.

    Args:
        lmax: Static maximal degree.
        k: Wave number(s), real or complex.
        kpar: Bloch wave vector ``(..., 3)``.
        a: Lattice vectors as rows ``(3, 3)``.
        r: Shift ``(..., 3)``.
        eta: Ewald parameter, 0 for treams' automatic choice (:func:`ewald_eta`).
        nshells: Static shell count ``N`` (cube ``[-N, N]^3``); None: pre-pass.

    Returns:
        Complex ``(..., lmax + 1, 2 lmax + 1)``, indexed ``[l, m + lmax]``; 0 for
        ``|m| > l`` and exactly 0 for odd ``l`` at ``kpar = r = 0`` (as treams).
    """
    a = _lattice(a, 3)
    k, eta = _prep(k, eta, a, 3)
    k, eta, (kpar, r) = _batch(k, eta, _vec(kpar, 3), _vec(r, 3))
    n = _nshells(nshells, 3, lmax, k, a, r, eta, order0=0)
    return _run("sw3d", lmax, n, k, eta, kpar, a, r)


def _sw2d_pref(lmax):
    ls, ms = _sw_modes(lmax)
    out = np.zeros(ls.shape[:1] + ms.shape[1:], complex)
    for l in range(lmax + 1):  # noqa: E741
        for m in range(-l, l + 1):
            if (l + m) % 2:
                continue
            lg = 0.5 * (math.lgamma(l + m + 1) + math.lgamma(l - m + 1))
            lg -= math.lgamma((l + m) // 2 + 1) + math.lgamma((l - m) // 2 + 1)
            out[l, m + lmax] = (
                -1j
                * (-1) ** ((l + m) // 2)
                * math.sqrt((2 * l + 1) * 0.5)
                * math.exp(lg)
                / (math.pi * 2**l)
            )
    return out


def _pol_sw_terms(coord, valid, k, eta, lmax):
    """``x^l I_{2l}(x) e^{i m phi}`` for polar ``coord (..., P, 2)``."""
    cs = _safe(valid[..., None], coord)
    rho = jnp.sqrt(jnp.sum(cs * cs, axis=-1))
    phi = jnp.arctan2(cs[..., 1], cs[..., 0])
    x = k[..., None] * rho
    rad = _radial(x, eta[..., None], lmax, cyl=False)
    ms = np.arange(-lmax, lmax + 1)
    return rad[..., None] * jnp.exp(1j * ms * phi[..., None, None])


@_core
def _core_sw2d(lmax, n, k, eta, kpar, a, r):
    s = _sum2d3d(2, lmax, k, eta, kpar, a, r, n, 2, _pol_sw_terms)
    s = s * _sw2d_pref(lmax)
    _, ms = _sw_modes(lmax)
    sym = jnp.all(kpar == 0, -1) & jnp.all(r == 0, -1)
    return jnp.where(sym[..., None, None] & (ms % 2 == 1), 0, s)


def realsumsw2d_table(
    lmax: int,
    k: ArrayLike,
    kpar: ArrayLike,
    a: ArrayLike,
    r: ArrayLike,
    eta: ArrayLike = 0,
    *,
    nshells: int | None = None,
) -> jnp.ndarray:
    r"""Real-space sum of a 2d lattice (in the xy plane), spherical solutions.

    Port of ``realsumsw2d`` (``_esum.pyx:560-610``): the in-plane sum
    ``sum_R (k rho)^l I_{2l}(k rho, eta) e^{i m phi} e^{-i kpar . R}`` of ``R - r``
    in polar coordinates, times treams' prefactor
    ``-i (-1)^((l+m)/2) sqrt((2l+1)/2) sqrt((l+m)! (l-m)!) /
    (((l+m)/2)! ((l-m)/2)! pi 2^l)``.

    Args:
        lmax: Static maximal degree.
        k: Wave number(s), real or complex.
        kpar: Bloch wave vector ``(..., 2)``.
        a: Lattice vectors as rows ``(2, 2)``.
        r: In-plane shift ``(..., 2)``.
        eta: Ewald parameter, 0 for the automatic choice (3d scale, as treams).
        nshells: Static shell count; None: pre-pass.

    Returns:
        Complex ``(..., lmax + 1, 2 lmax + 1)``; exactly 0 for odd ``l + m``, and
        for odd ``m`` at ``kpar = r = 0`` (as treams); 0 for ``|m| > l``.
    """
    a = _lattice(a, 2)
    k, eta = _prep(k, eta, a, 2)
    k, eta, (kpar, r) = _batch(k, eta, _vec(kpar, 2), _vec(r, 2))
    n = _nshells(nshells, 2, lmax, k, a, r, eta, order0=0)
    return _run("sw2d", lmax, n, k, eta, kpar, a, r)


def realsumsw2d_shift_table(
    lmax: int,
    k: ArrayLike,
    kpar: ArrayLike,
    a: ArrayLike,
    r: ArrayLike,
    eta: ArrayLike = 0,
    *,
    nshells: int | None = None,
) -> jnp.ndarray:
    r"""Real-space sum of a 2d lattice with an out-of-plane shift ``r = (x, y, z)``.

    Port of ``realsumsw2d_shift`` (``_esum.pyx:1060-1100``): for ``|z| < 1e-100``
    this is :func:`realsumsw2d_table` of ``(x, y)``, otherwise the 3d summand of
    :func:`realsumsw3d_table` over the in-plane lattice at ``(R - r_par, -z)``.

    Args:
        lmax: Static maximal degree.
        k: Wave number(s), real or complex.
        kpar: In-plane Bloch wave vector ``(..., 2)``.
        a: Lattice vectors as rows ``(2, 2)``.
        r: Shift ``(..., 3)``.
        eta: Ewald parameter, 0 for the automatic choice.
        nshells: Static shell count; None: pre-pass.

    Returns:
        Complex ``(..., lmax + 1, 2 lmax + 1)``.
    """
    a = _lattice(a, 2)
    k, eta = _prep(k, eta, a, 2)
    k, eta, (kpar, r) = _batch(k, eta, _vec(kpar, 2), _vec(r, 3))
    n = _nshells(nshells, 2, lmax, k, a, r, eta, order0=0)
    return _run("sw2d_shift", lmax, n, k, eta, kpar, a, r)


@_core
def _core_sw2d_shift(lmax, n, k, eta, kpar, a, r):
    inplane = jnp.abs(r[..., 2]) < 1e-100
    s2 = _core_sw2d(lmax, n, k, eta, kpar, a, r[..., :2])
    r3 = jnp.where(inplane[..., None], jnp.array([0.0, 0.0, 1.0]), r)
    s3 = _sum2d3d(2, lmax, k, eta, kpar, a, r3, n, 3, _sph_terms)
    s3 = -1j * np.sqrt(2 / np.pi) * s3
    return jnp.where(inplane[..., None, None], s2, s3)


def realsumcw2d_table(
    lmax: int,
    k: ArrayLike,
    kpar: ArrayLike,
    a: ArrayLike,
    r: ArrayLike,
    eta: ArrayLike = 0,
    *,
    nshells: int | None = None,
) -> jnp.ndarray:
    r"""Real-space sum of a 2d lattice, cylindrical solutions, ``|l| <= lmax``.

    Port of ``realsumcw2d`` (``_esum.pyx:510-545``):
    ``-2i/pi sum_R (k rho)^|l| I_{2|l|-1}(k rho, eta) e^{i l phi} e^{-i kpar . R}``
    (times ``(-1)^l`` for ``l < 0``) of ``R - r`` in polar coordinates.

    Args:
        lmax: Static maximal order.
        k: Wave number(s), real or complex.
        kpar: Bloch wave vector ``(..., 2)``.
        a: Lattice vectors as rows ``(2, 2)``.
        r: Shift ``(..., 2)``.
        eta: Ewald parameter, 0 for the automatic choice.
        nshells: Static shell count; None: pre-pass.

    Returns:
        Complex ``(..., 2 lmax + 1)`` for ``l = -lmax .. lmax``; exactly 0 for odd
        ``l`` at ``kpar = r = 0`` (as treams).
    """
    a = _lattice(a, 2)
    k, eta = _prep(k, eta, a, 2)
    k, eta, (kpar, r) = _batch(k, eta, _vec(kpar, 2), _vec(r, 2))
    n = _nshells(nshells, 2, lmax, k, a, r, eta, order0=-1)
    return _run("cw2d", lmax, n, k, eta, kpar, a, r)


@_core
def _core_cw2d(lmax, n, k, eta, kpar, a, r):
    s = -2j / np.pi * _sum2d3d(2, lmax, k, eta, kpar, a, r, n, 2, _cyl_terms)
    ls = np.arange(-lmax, lmax + 1)
    sym = jnp.all(kpar == 0, -1) & jnp.all(r == 0, -1)
    return jnp.where(sym[..., None] & (ls % 2 == 1), 0, s)


# ---------------------------------------------------------------- 1d lattices


def _sum1d(lmax, k, eta, kpar, a, n, coord_fn, terms_fn):
    """Common loop for 1d lattices: ``R = a n``, phase ``exp(+i kpar R)``."""

    def term(p, m):
        vec = a * p[:, 0]  # (P,)
        coord = coord_fn(vec)  # (..., P, d)
        valid = m & _nonzero(coord)
        t = terms_fn(coord, valid, k, eta, lmax)
        return _masked_sum(t, valid, jnp.exp(1j * kpar[..., None] * vec))

    return _block_sum(term, 1, n)


def _line_terms(cyl):
    def terms(coord, valid, k, eta, lmax):
        x = k[..., None] * _safe(valid, coord[..., 0])  # signed, as treams
        rad = _radial(x, eta[..., None], lmax, cyl)
        if not cyl:
            return rad
        ls = np.arange(-lmax, lmax + 1)
        return rad[..., np.abs(ls)] * np.where(ls < 0, (-1.0) ** ls, 1.0)

    return terms


def _scalar(v):
    v = jnp.asarray(v)
    return v.astype(jnp.result_type(v.dtype, float))


def _line(lmax, k, eta, kpar, a, r, n, cyl):
    """``realsumsw1d`` / ``realsumcw1d`` along the lattice at the signed shift r."""
    s = _sum1d(
        lmax,
        k,
        eta,
        kpar,
        a,
        n,
        lambda vec: -(r[..., None] + vec)[..., None],
        _line_terms(cyl),
    )
    if cyl:
        ls = np.arange(-lmax, lmax + 1)
        s = -2j / np.pi * s
    else:
        ls = np.arange(lmax + 1)
        s = -1j * np.sqrt((2 * ls + 1) * 0.5) * s / np.pi
    sym = (kpar == 0) & ((r == 0) | (jnp.abs(a * 0.5) == jnp.abs(r)))
    return jnp.where(sym[..., None] & (ls % 2 == 1), 0, s)


def _batch1d(k, eta, kpar, r):
    shape = jnp.broadcast_shapes(k.shape, eta.shape, kpar.shape, r.shape)
    return [jnp.broadcast_to(v, shape) for v in (k, eta, kpar, r)]


def realsumsw1d_table(
    lmax: int,
    k: ArrayLike,
    kpar: ArrayLike,
    a: ArrayLike,
    r: ArrayLike,
    eta: ArrayLike = 0,
    *,
    nshells: int | None = None,
) -> jnp.ndarray:
    r"""Real-space sum of a 1d lattice (along z), spherical solutions with ``m = 0``.

    Port of ``realsumsw1d`` (``_esum.pyx:745-770``):
    ``-i sqrt((2l+1)/2) / pi sum_R x^l I_{2l}(x, eta) e^{i kpar R}`` with the signed
    ``x = -k (r + R)``, ``R = a n``.

    Args:
        lmax: Static maximal degree.
        k: Wave number(s), real or complex.
        kpar: Bloch wave number(s) (scalar per batch entry).
        a: Lattice constant (scalar).
        r: Shift along the lattice (scalar per batch entry).
        eta: Ewald parameter, 0 for the automatic choice (3d scale, as treams).
        nshells: Static shell count; None: pre-pass.

    Returns:
        Complex ``(..., lmax + 1)``; exactly 0 for odd ``l`` at ``kpar = 0`` with
        ``r = 0`` or ``|r| = |a|/2`` (as treams).
    """
    a = _lattice(a, 1)
    k, eta = _prep(k, eta, a, 1)
    k, eta, kpar, r = _batch1d(k, eta, _scalar(kpar), _scalar(r))
    n = _nshells(nshells, 1, lmax, k, a, r[..., None], eta, order0=0)
    return _run("sw1d", lmax, n, k, eta, kpar, a, r)


@_core
def _core_sw1d(lmax, n, k, eta, kpar, a, r):
    return _line(lmax, k, eta, kpar, a, r, n, cyl=False)


def realsumcw1d_table(
    lmax: int,
    k: ArrayLike,
    kpar: ArrayLike,
    a: ArrayLike,
    r: ArrayLike,
    eta: ArrayLike = 0,
    *,
    nshells: int | None = None,
) -> jnp.ndarray:
    r"""Real-space sum of a 1d lattice (along x), cylindrical solutions.

    Port of ``realsumcw1d`` (``_esum.pyx:785-817``):
    ``-2i/pi sum_R x^|l| I_{2|l|-1}(x, eta) e^{i kpar R}`` (times ``(-1)^l`` for
    ``l < 0``) with the signed ``x = -k (r + R)``.

    Args:
        lmax: Static maximal order.
        k: Wave number(s), real or complex.
        kpar: Bloch wave number(s).
        a: Lattice constant (scalar).
        r: Shift along the lattice.
        eta: Ewald parameter, 0 for the automatic choice (2d scale, as treams).
        nshells: Static shell count; None: pre-pass.

    Returns:
        Complex ``(..., 2 lmax + 1)`` for ``l = -lmax .. lmax``; exactly 0 for odd
        ``l`` at ``kpar = 0`` with ``r = 0`` or ``|r| = |a|/2``.
    """
    a = _lattice(a, 1)
    k, eta = _prep(k, eta, a, 1)
    k, eta, kpar, r = _batch1d(k, eta, _scalar(kpar), _scalar(r))
    n = _nshells(nshells, 1, lmax, k, a, r[..., None], eta, order0=-1)
    return _run("cw1d", lmax, n, k, eta, kpar, a, r)


@_core
def _core_cw1d(lmax, n, k, eta, kpar, a, r):
    return _line(lmax, k, eta, kpar, a, r, n, cyl=True)


def realsumsw1d_shift_table(
    lmax: int,
    k: ArrayLike,
    kpar: ArrayLike,
    a: ArrayLike,
    r: ArrayLike,
    eta: ArrayLike = 0,
    *,
    nshells: int | None = None,
) -> jnp.ndarray:
    r"""Real-space sum of a 1d lattice along z with an off-axis shift ``r = (x, y, z)``.

    Port of ``realsumsw1d_shift`` (``_esum.pyx:1125-1160``): for ``x = y = 0``
    (``< 1e-100``) this is :func:`realsumsw1d_table` at ``z`` for ``m = 0`` and 0
    otherwise; else the 3d summand of :func:`realsumsw3d_table` at
    ``(-x, -y, -z - R)`` with the phase ``exp(+i kpar R)``.

    Args:
        lmax: Static maximal degree.
        k: Wave number(s), real or complex.
        kpar: Bloch wave number(s).
        a: Lattice constant (scalar).
        r: Shift ``(..., 3)``.
        eta: Ewald parameter, 0 for the automatic choice.
        nshells: Static shell count; None: pre-pass.

    Returns:
        Complex ``(..., lmax + 1, 2 lmax + 1)``.
    """
    a = _lattice(a, 1)
    k, eta = _prep(k, eta, a, 1)
    r = _vec(r, 3)
    k, eta, kpar, _ = _batch1d(k, eta, _scalar(kpar), r[..., 2])
    r = jnp.broadcast_to(r, k.shape + (3,))
    n = _nshells(nshells, 1, lmax, k, a, r, eta, order0=0)
    return _run("sw1d_shift", lmax, n, k, eta, kpar, a, r)


@_core
def _core_sw1d_shift(lmax, n, k, eta, kpar, a, r):
    rz = r[..., 2]
    onaxis = (jnp.abs(r[..., 0]) < 1e-100) & (jnp.abs(r[..., 1]) < 1e-100)
    s1 = _line(lmax, k, eta, kpar, a, rz, n, cyl=False)
    ms = np.arange(-lmax, lmax + 1)
    s1 = jnp.where(ms == 0, s1[..., None], 0)
    rs = jnp.where(onaxis[..., None], jnp.array([1.0, 0.0, 0.0]), r)

    def coord(vec):
        shape = rs.shape[:-1] + vec.shape
        x, y = (jnp.broadcast_to(-rs[..., i : i + 1], shape) for i in (0, 1))
        return jnp.stack([x, y, -rs[..., 2:3] - vec], axis=-1)

    s3 = -1j * np.sqrt(2 / np.pi) * _sum1d(lmax, k, eta, kpar, a, n, coord, _sph_terms)
    return jnp.where(onaxis[..., None, None], s1, s3)


def realsumcw1d_shift_table(
    lmax: int,
    k: ArrayLike,
    kpar: ArrayLike,
    a: ArrayLike,
    r: ArrayLike,
    eta: ArrayLike = 0,
    *,
    nshells: int | None = None,
) -> jnp.ndarray:
    r"""Real-space sum of a 1d lattice along x with an off-axis shift ``r = (x, y)``.

    Port of ``realsumcw1d_shift`` (``_esum.pyx:1180-1210``): for ``|y| < 1e-100``
    this is :func:`realsumcw1d_table` at ``x``, else the cylindrical summand of
    :func:`realsumcw2d_table` at ``(-x - R, -y)`` with the phase ``exp(+i kpar R)``.

    Args:
        lmax: Static maximal order.
        k: Wave number(s), real or complex.
        kpar: Bloch wave number(s).
        a: Lattice constant (scalar).
        r: Shift ``(..., 2)``.
        eta: Ewald parameter, 0 for the automatic choice.
        nshells: Static shell count; None: pre-pass.

    Returns:
        Complex ``(..., 2 lmax + 1)`` for ``l = -lmax .. lmax``.
    """
    a = _lattice(a, 1)
    k, eta = _prep(k, eta, a, 1)
    r = _vec(r, 2)
    k, eta, kpar, _ = _batch1d(k, eta, _scalar(kpar), r[..., 0])
    r = jnp.broadcast_to(r, k.shape + (2,))
    n = _nshells(nshells, 1, lmax, k, a, r, eta, order0=-1)
    return _run("cw1d_shift", lmax, n, k, eta, kpar, a, r)


@_core
def _core_cw1d_shift(lmax, n, k, eta, kpar, a, r):
    rx = r[..., 0]
    online = jnp.abs(r[..., 1]) < 1e-100
    s1 = _line(lmax, k, eta, kpar, a, rx, n, cyl=True)
    rs = jnp.where(online[..., None], jnp.array([0.0, 1.0]), r)

    def coord(vec):
        y = jnp.broadcast_to(-rs[..., 1:2], rs.shape[:-1] + vec.shape)
        return jnp.stack([-rs[..., :1] - vec, y], axis=-1)

    s2 = -2j / np.pi * _sum1d(lmax, k, eta, kpar, a, n, coord, _cyl_terms)
    return jnp.where(online[..., None], s1, s2)
