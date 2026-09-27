"""Spike E1.4 (#17): 1d and 3d Ewald sums, shell-block scan and N buckets.

Prototype JAX versions of treams' ``realsumcw1d`` / ``recsumcw1d``
(``_esum.pyx:772-817``, summands ``_realcw1d`` :493 and ``_reccw1d`` :339) and
``realsumsw3d`` / ``recsumsw3d`` (``_esum.pyx:825-913``, summands ``_realsw`` :385 and
``_recsw3d`` :179), for all modes and a leading ``K`` axis at once, with the same
strategies as ``esum.py``:

(a) ``cube``:    fixed maximal cube ``[-nmax, nmax]^d`` (199 in 1d, 9 in 3d), masked;
(b) ``prepass``: host pre-pass picks ``N`` (generalised to 1d/3d), static cube;
(c) ``while``:   padded shells in a ``lax.while_loop`` with treams' stopping rule;
(s) ``scan``:    the ADR-005 kernel: static cube, split into a static number of
    blocks of whole shells, summed with ``lax.scan`` and ``jax.checkpoint``.

Special functions: ``intkambe`` from ``esum.py`` (treams callback), the reduced
incomplete gamma ``Gamma(nu, z) / (-z)^nu`` for half-integer ``nu`` (1d reciprocal
sum) and ``Gamma(-1/2, z)`` (3d zero term) through treams callbacks without
derivative rules (only accuracy is measured with them), and ``Y_lm`` from
``jax.scipy.special.sph_harm_y`` (pure JAX; convention checked against
``treams.special.sph_harm`` in ``accuracy_nd.py``).

The ``_shift`` variants of treams (1d lattice with an off-axis shift) are not covered.
This is prototype code, not library code.
"""

from __future__ import annotations

import math

import esum
import jax
import jax.numpy as jnp
import numpy as np
import treams.special as tsp

TOL = esum.TOL
MAX_SHELLS = esum.MAX_SHELLS
BUCKETS = (2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128)  # plus the per-dim cap


# ----------------------------------------------------------------- special functions
def _redincgamma_host(nu, z):
    """treams ``_redincgamma(nu, z)`` = Gamma(nu, z) / (-z)^nu (``_esum.pyx:59``)."""
    nu, z = np.broadcast_arrays(np.asarray(nu, float), np.asarray(z, np.complex128))
    z = np.array(z)
    out = np.empty(z.shape, np.complex128)
    small = (z.real**2 + z.imag**2) < 1e-12
    zz = z[~small].copy()
    zz.imag = np.where(zz.imag == 0, -0.0, zz.imag)
    nn = nu[~small]
    out[~small] = tsp.incgamma(nn, zz) / (-zz) ** nn
    if small.any():  # singular branch (Wood anomaly): replicate treams
        ns = nu[small]
        tw = np.rint(2 * ns).astype(int)
        sing = 1e-7
        res = np.where(
            (tw > 0) & ((tw + 2) % 4 != 0),
            np.array([math.gamma(v) if v > 0 else 0.0 for v in ns])
            * (1 + np.exp(-1j * np.pi * ns))
            / (2 * sing),
            0.0,
        )
        val = res - (-1j) ** (2 * ns) / np.where(ns == 0, 1, ns)
        val = np.where(tw == 0, -np.euler_gamma - np.log(sing) + 0.5j * np.pi, val)
        out[small] = val
    return out


def redincgamma(nu, z):
    shape = jnp.broadcast_shapes(jnp.shape(nu), jnp.shape(z))
    return jax.pure_callback(
        _redincgamma_host,
        jax.ShapeDtypeStruct(shape, jnp.complex128),
        jnp.asarray(nu, float),
        jnp.asarray(z, jnp.complex128),
        vmap_method="broadcast_all",
    )


def _incgamma_mhalf_host(z):
    z = np.array(z, np.complex128)
    z.imag = np.where(z.imag == 0, -0.0, z.imag)
    return np.asarray(tsp.incgamma(-0.5, z), np.complex128)


def incgamma_mhalf(z):
    return jax.pure_callback(
        _incgamma_mhalf_host,
        jax.ShapeDtypeStruct(jnp.shape(z), jnp.complex128),
        z,
        vmap_method="broadcast_all",
    )


def ylm(ls, ms, theta, phi, lmax):
    """Y_lm(theta, phi) for mode arrays (M,) and angles (...,) -> (..., M)."""
    th = jnp.broadcast_to(theta[..., None], (*theta.shape, len(ls)))
    ph = jnp.broadcast_to(phi[..., None], (*phi.shape, len(ls)))
    shp = th.shape
    out = jax.scipy.special.sph_harm_y(
        jnp.broadcast_to(jnp.asarray(ls), shp).ravel(),
        jnp.broadcast_to(jnp.asarray(ms), shp).ravel(),
        th.ravel(),
        ph.ravel(),
        n_max=lmax,
    )
    return out.reshape(shp)


def sw_modes(lmax):
    ls = np.array([deg for deg in range(lmax + 1) for _ in range(-deg, deg + 1)])
    ms = np.array([m for deg in range(lmax + 1) for m in range(-deg, deg + 1)])
    return ls, ms


# ----------------------------------------------------------------- lattice helpers
def cell(a, dim):
    a = np.atleast_2d(np.asarray(a, float)) if dim > 1 else np.asarray(a, float)
    if dim == 1:
        return float(abs(a.reshape(())))
    return float(abs(np.linalg.det(a)))


def eta_auto(k, a, dim):
    """treams ``_check_eta`` (``_esum.pyx:41-56``) for dl = dim."""
    c = cell(a, dim)
    res = 1 / (k * (c if dim == 1 else c ** (2.0 / 3) if dim == 3 else np.sqrt(c)))
    absres = jnp.abs(res)
    res = jnp.where(absres < 0.125, res * 0.125 / absres, res)
    return res * np.sqrt(2 * np.pi)


# ----------------------------------------------------------------- summands
def real_terms_cw1d(pts, valid, k, kpar, a, r, eta, lmax):
    """Summands of realsumcw1d, (K, P, L), L = 2 lmax + 1."""
    ls = np.arange(-lmax, lmax + 1)
    vec = a * jnp.asarray(pts[:, 0], float)  # (P,)
    arg = -(r + vec)
    valid = valid & (arg != 0)
    arg = jnp.where(valid, arg, 1.0)
    x = k[:, None] * arg[None, :]  # signed, (K, P)
    n = 2 * np.abs(ls) - 1
    ik = esum.INTKAMBE["fn"](n[None, None, :], x[..., None], eta[:, None, None])
    sign = np.where(ls < 0, (-1.0) ** ls, 1.0)
    t = x[..., None] ** np.abs(ls) * ik * sign
    t = t * jnp.exp(1j * kpar[0] * vec)[None, :, None]
    return jnp.where(valid[None, :, None], t, 0)


def rec_terms_cw1d(pts, valid, k, kpar, a, r, eta, lmax):
    """Summands of recsumcw1d, (K, P, L)."""
    ls = np.arange(-lmax, lmax + 1)
    b = 2 * np.pi / a
    q = kpar[0] + b * jnp.asarray(pts[:, 0], float)  # (P,)
    beta = q[None, :] / k[:, None]  # (K, P)
    val = (beta * beta - 1) / (2 * eta[:, None] ** 2)
    labs_ = np.abs(ls)
    nmax = lmax // 2
    ns = np.arange(nmax + 1)
    rig = redincgamma(0.5 - ns, val[..., None])  # (K, P, n)
    t = jnp.zeros((*beta.shape, len(ls)), jnp.complex128)
    for j, la in enumerate(labs_):
        acc = 0
        for n in range(la // 2 + 1):
            c = math.factorial(la) / (math.factorial(la - 2 * n) * math.factorial(n))
            acc = acc + (
                c
                * beta ** (la - 2 * n)
                * eta[:, None] ** (2 * n - 1)
                / 2.0**n
                * rig[..., n]
            )
        t = t.at[..., j].set(acc)
    t = t * jnp.exp(-1j * q * r)[None, :, None]
    return jnp.where(valid[None, :, None], t, 0)


def real_terms_sw3d(pts, valid, k, kpar, a, r, eta, lmax):
    """Summands of realsumsw3d, (K, P, M), M = (lmax + 1)^2."""
    ls, ms = sw_modes(lmax)
    vec = -(jnp.asarray(pts, float) @ a)
    coord = vec - r
    rr = jnp.sqrt(jnp.sum(coord * coord, -1))
    valid = valid & (rr > 0)
    cs = jnp.where(valid[:, None], coord, 1.0)
    rr = jnp.sqrt(jnp.sum(cs * cs, -1))
    theta = jnp.arccos(jnp.clip(cs[:, 2] / rr, -1, 1))
    phi = jnp.arctan2(cs[:, 1], cs[:, 0])
    y = ylm(ls, ms, theta, phi, lmax)  # (P, M)
    x = k[:, None] * rr[None, :]
    lu = np.arange(lmax + 1)
    ik = esum.INTKAMBE["fn"](2 * lu[None, None, :], x[..., None], eta[:, None, None])
    rad = (x[..., None] ** lu * ik)[..., ls]  # (K, P, M)
    t = rad * y[None] * jnp.exp(-1j * (vec @ kpar))[None, :, None]
    return jnp.where(valid[None, :, None], t, 0)


def rec_terms_sw3d(pts, valid, k, kpar, a, r, eta, lmax):
    """Summands of recsumsw3d, (K, P, M)."""
    ls, ms = sw_modes(lmax)
    b = esum.recvec(a)
    vec = kpar[None, :] + jnp.asarray(pts, float) @ b
    q2 = jnp.sum(vec * vec, -1)
    zero = q2 == 0
    vs = jnp.where(zero[:, None], 1.0, vec)
    q = jnp.sqrt(jnp.sum(vs * vs, -1))
    theta = jnp.arccos(jnp.clip(vs[:, 2] / q, -1, 1))
    phi = jnp.arctan2(vs[:, 1], vs[:, 0])
    y = ylm(ls, ms, theta, phi, lmax)  # (P, M)
    beta = jnp.where(zero[None, :], 0.0, q[None, :] / k[:, None])
    eta2 = (eta * eta)[:, None]
    val = (beta * beta - 1) / (2 * eta2)
    small = jnp.abs(val) ** 2 < 1e-12
    v2 = jnp.where(small, 1.0, val)
    redinc = jnp.where(small, 1.0, jnp.exp(-v2) / (-v2))
    bs = jnp.where(zero[None, :], 1.0, beta)
    lu = np.arange(lmax + 1)
    t = y[None] * ((bs[..., None] ** lu)[..., ls] * (redinc / eta2)[..., None])
    t0 = jnp.where(ls == 0, (jnp.exp(-val) / np.sqrt(np.pi))[..., None], 0.0)
    t = jnp.where(zero[None, :, None], t0, t)
    t = t * jnp.exp(-1j * (vec @ r))[None, :, None]
    return jnp.where(valid[None, :, None], t, 0)


TERMS = {
    ("real", 1): real_terms_cw1d,
    ("rec", 1): rec_terms_cw1d,
    ("real", 3): real_terms_sw3d,
    ("rec", 3): rec_terms_sw3d,
}


def finish(kind, dim, s, k, kpar, a, r, eta, lmax):
    if dim == 1:
        ls = np.arange(-lmax, lmax + 1)
        if kind == "real":
            s = -2j * s / np.pi
        else:
            s = s * ((-1j) ** ls * np.sqrt(2 / np.pi))[None] / (abs(a) * k[:, None])
            if r == 0:
                z2d = 1j * esum.incgamma0(-0.5 / (eta * eta) + 0j) / np.pi
                s = s + jnp.where(ls == 0, z2d[:, None], 0.0)
        oddz = (ls % 2 == 1) & (r == 0 or abs(a / 2) == abs(r))
        return jnp.where(oddz[None] & (kpar[0] == 0), 0.0, s)
    ls, _ = sw_modes(lmax)
    if kind == "real":
        s = -1j * np.sqrt(2 / np.pi) * s
    else:
        s = s * (2j * (-1j) ** ls * np.pi)[None] / (cell(a, 3) * k[:, None] ** 3)
        if not np.any(r):
            z3d = incgamma_mhalf(-0.5 / (eta * eta) + 0j) / (4 * np.pi)
            s = s + jnp.where(ls == 0, z3d[:, None], 0.0)
    if np.any(r):
        return s
    return jnp.where((ls % 2 == 1)[None] & jnp.all(kpar == 0), 0.0, s)


def _prep(dim, a, r):
    if dim == 1:
        return float(a), float(r)
    return np.asarray(a, float), np.asarray(r, float)


def sum_cube(kind, dim, lmax, k, kpar, a, r, n=None):
    """(a) (n = None: treams' maximum) and (b) (n from the pre-pass)."""
    n = MAX_SHELLS[dim] - 1 if n is None else n
    a, r = _prep(dim, a, r)
    eta = eta_auto(k, a, dim)
    pts, _ = esum.cube_points(n, dim)
    valid = np.ones(len(pts), bool)
    s = TERMS[kind, dim](pts, valid, k, kpar, a, r, eta, lmax).sum(1)
    return finish(kind, dim, s, k, kpar, a, r, eta, lmax)


def sum_while(kind, dim, lmax, k, kpar, a, r, nshells=None):
    """(c) padded shells in a while_loop with treams' stopping rule."""
    nshells = MAX_SHELLS[dim] if nshells is None else nshells
    a, r = _prep(dim, a, r)
    eta = eta_auto(k, a, dim)
    shells, mask = esum.padded_shells(nshells, dim)
    nm = 2 * lmax + 1 if dim == 1 else (lmax + 1) ** 2
    shape = (k.shape[0], nm)
    inf = jnp.full(shape, jnp.inf, jnp.complex128)

    def cond(c):
        i, s, _, pprev = c
        return (i < nshells) & jnp.any(jnp.abs(s - pprev) >= TOL)

    def body(c):
        i, s, prev, _ = c
        t = TERMS[kind, dim](
            jnp.asarray(shells)[i], jnp.asarray(mask)[i], k, kpar, a, r, eta, lmax
        )
        return i + 1, s + t.sum(1), s, prev

    zero = jnp.zeros(shape, jnp.complex128)
    ns, s, _, _ = jax.lax.while_loop(cond, body, (0, zero, inf, inf))
    return finish(kind, dim, s, k, kpar, a, r, eta, lmax), ns


def block_points(n, dim, nblocks):
    """Cube [-n, n]^dim sorted by shell, split into ``nblocks`` equal padded blocks."""
    pts, _ = esum.cube_points(n, dim)
    size = -(-len(pts) // nblocks)
    out = np.zeros((nblocks * size, dim), np.int64)
    mask = np.zeros(nblocks * size, bool)
    out[: len(pts)] = pts
    mask[: len(pts)] = True
    return out.reshape(nblocks, size, dim), mask.reshape(nblocks, size)


def sum_scan(kind, dim, lmax, k, kpar, a, r, n, nblocks, terms=None):
    """(s) ADR-005: static cube in ``nblocks`` blocks, lax.scan + checkpoint."""
    a, r = _prep(dim, a, r)
    eta = eta_auto(k, a, dim)
    blocks, mask = block_points(n, dim, nblocks)
    terms = TERMS[kind, dim] if terms is None else terms

    @jax.checkpoint
    def body(s, blk):
        p, m = blk
        return s + terms(p, m, k, kpar, a, r, eta, lmax).sum(1), None

    nm = 2 * lmax + 1 if dim == 1 else (lmax + 1) ** 2
    s0 = jnp.zeros((k.shape[0], nm), jnp.complex128)
    s, _ = jax.lax.scan(body, s0, (jnp.asarray(blocks), jnp.asarray(mask)))
    return finish(kind, dim, s, k, kpar, a, r, eta, lmax)


# ------------------------------------------------------------ (b) host pre-pass
def prepass_shells(kind, dim, lmax, k, kpar, a, r, tol=TOL, margin=1e-3, cap=None):
    """Generalisation of ``esum.prepass_shells`` to 1d and 3d.

    Shell distance: N times the lattice-plane spacing (|a| in 1d, V / max|a_i x a_j|
    in 3d) minus |r|; reciprocal: N times 2 pi / max|a_i| minus |kpar|. Summand
    bounds as in 2d, with I_{2l-1} (cw) or I_{2l} (sw), times the shell size
    (2N+1)^d - (2N-1)^d and the prefactors (max |Y_lm| <= sqrt((2 lmax+1)/(4 pi))).
    """
    k = np.asarray(k, float)
    cap = MAX_SHELLS[dim] - 1 if cap is None else cap
    ns = np.arange(1, cap + 1)[:, None]
    lab = np.array([0, 1, lmax])[:, None, None]
    if dim == 1:
        c = abs(float(a))
        h = c
        gsp = 2 * np.pi / c
    else:
        a = np.asarray(a, float)
        c = cell(a, 3)
        cr = [np.linalg.norm(np.cross(a[i], a[j])) for i, j in ((0, 1), (1, 2), (0, 2))]
        h = c / max(cr)
        gsp = 2 * np.pi / np.linalg.norm(a, axis=1).max()
    eta = np.abs(np.asarray(eta_auto(k, a, dim)))
    ymax = 1.0 if dim == 1 else np.sqrt((2 * lmax + 1) / (4 * np.pi))
    if kind == "real":
        rho = np.maximum(ns * h - np.linalg.norm(np.atleast_1d(r)), 1e-300)
        x = k[None] * rho
        xe = x * eta
        order = 2 * lab - 1 if dim == 1 else 2 * lab
        logt = (
            lab * np.log(x)
            + order * np.log(eta)
            - 0.5 * xe**2
            + 0.5 / eta**2
            - 2 * np.log(np.maximum(xe, 1e-300))
        )
        scale = (2 / np.pi if dim == 1 else np.sqrt(2 / np.pi)) * ymax
    else:
        q = np.maximum(ns * gsp - np.linalg.norm(np.atleast_1d(kpar)), 0)
        beta = q / k[None]
        v = (beta**2 - 1) / (2 * eta**2)
        with np.errstate(divide="ignore", invalid="ignore"):
            logt = (
                lab * np.log(np.maximum(beta, 1e-300))
                - v
                - np.log(np.maximum(np.abs(v), 1e-300))
                - 2 * np.log(eta)
            )
            if dim == 1:  # n-sum of _reccw1d: up to lmax/2 extra powers of eta^2/v
                logt = logt + (lmax // 2) * np.maximum(
                    0, np.log(np.maximum(eta**2 / np.abs(v), 1e-300))
                )
        logt = np.where(v > 1, logt, np.inf)
        scale = ymax * (
            np.sqrt(2 / np.pi) / (c * k[None])
            if dim == 1
            else 2 * np.pi / (c * k[None] ** 3)
        )
    size = (2 * ns + 1) ** dim - (2 * ns - 1) ** dim
    logb = logt.max(0) + np.log(size) + np.log(scale)
    ok = logb < np.log(tol * margin)
    tail_ok = np.flip(np.logical_and.accumulate(np.flip(ok, 0), 0), 0)
    first = np.where(tail_ok.any(0), tail_ok.argmax(0) + 1, cap)
    return int(min(first.max() + 1, cap))


def bucket(n, dim):
    """Round N up to the ADR-005 bucket set, capped at treams' limit."""
    cap = MAX_SHELLS[dim] - 1
    for b in BUCKETS:
        if n <= b <= cap:
            return b
    return cap
