"""Spike E1.4 (#17): truncation strategies for the 2d cylindrical Ewald sums.

Prototype JAX versions of treams' ``realsumcw2d`` and ``recsumcw2d``
(``treams/lattice/_esum.pyx:521-594``) for all ``l in [-lmax, lmax]`` and a
leading ``K`` axis at once, with three lattice-point truncation strategies:

(a) ``cube``:   fixed maximal cube ``[-19, 19]^2`` (treams' 20-shell limit), masked.
(b) ``prepass``: a host pre-pass picks the shell count ``N`` from k, eta and the
    lattice; the sum then runs over the static cube ``[-N, N]^2``.
(c) ``while``:  shells padded to a common length and summed in a ``lax.while_loop``
    with treams' stopping rule (change over two shells < 1e-10, absolute).

The special functions are *not* the subject of this spike (they belong to E2, #14):
``intkambe`` and ``incgamma`` come from treams through ``jax.pure_callback`` with a
``custom_jvp`` built from their analytic derivatives, so reverse mode works. The
callback skips arguments where the Kambe integral underflows (``x * eta > 15``); that
is a host-side speed-up only and does not change which lattice points are summed.

This is prototype code, not library code.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import treams.special as tsp

jax.config.update("jax_enable_x64", True)

TOL = 1e-10  # treams' absolute stopping tolerance (_esum.pyx:551)
MAX_SHELLS = {1: 200, 2: 20, 3: 10}  # range(start, 200/20/10) in _esum.pyx
_XETA_CUT = 15.0  # host callback: intkambe(n, x, eta) ~ exp(-(x eta)^2 / 2) -> 0


# ----------------------------------------------------------------- special functions
def _intkambe_host(n, x, eta):
    n, x, eta = np.broadcast_arrays(np.asarray(n), np.asarray(x), np.asarray(eta))
    out = np.zeros(x.shape, np.complex128)
    live = np.abs(x * eta) < _XETA_CUT
    if live.any():
        out[live] = tsp.intkambe(n[live], x[live], eta[live])
    return out


@jax.custom_jvp
def intkambe(n, x, eta):
    """treams.special.intkambe(n, x, eta) via pure_callback (n: int array, static)."""
    shape = jnp.broadcast_shapes(jnp.shape(n), jnp.shape(x), jnp.shape(eta))
    return jax.pure_callback(
        _intkambe_host,
        jax.ShapeDtypeStruct(shape, jnp.complex128),
        n,
        x,
        eta,
        vmap_method="broadcast_all",
    )


@intkambe.defjvp
def _intkambe_jvp(primals, tangents):
    # I_n(x, eta) = int_eta^inf t^n exp(-x^2 t^2 / 2 + 1 / (2 t^2)) dt
    # dI_n/dx = -x I_{n+2};  dI_n/deta = -eta^n exp(-x^2 eta^2 / 2 + 1 / (2 eta^2))
    n, x, eta = primals
    _, dx, deta = tangents
    val = intkambe(n, x, eta)
    dval_dx = -x * intkambe(n + 2, x, eta)
    dval_deta = -(eta**n) * jnp.exp(-0.5 * x * x * eta * eta + 0.5 / (eta * eta))
    return val, dval_dx * dx + dval_deta * deta


def _incgamma0_host(z):
    z = np.array(z, np.complex128)
    z.imag = np.where(z.imag == 0, -0.0, z.imag)  # treams: branch below the cut
    return np.asarray(tsp.incgamma(0, z), np.complex128)


@jax.custom_jvp
def incgamma0(z):
    """Gamma(0, z) with treams' branch (Im z = -0) via pure_callback."""
    return jax.pure_callback(
        _incgamma0_host,
        jax.ShapeDtypeStruct(jnp.shape(z), jnp.complex128),
        z,
        vmap_method="broadcast_all",
    )


@incgamma0.defjvp
def _incgamma0_jvp(primals, tangents):
    (z,), (dz,) = primals, tangents
    return incgamma0(z), -jnp.exp(-z) / z * dz


def intkambe_surrogate(n, x, eta):
    """Cheap pure-JAX stand-in with the shape and decay of intkambe (timing only).

    ``eta^n exp(-(x eta)^2 / 2) / (1 + (x eta)^2)``: used to time the truncation
    strategies without the host callback (whose ~130 us/eval would dominate). A real
    JAX intkambe (E2, #14) costs more flops per element; the point counts do not change.
    """
    xe = x * eta
    return (eta**n * jnp.exp(-0.5 * xe * xe) / (1 + xe * xe)).astype(jnp.complex128)


INTKAMBE = {"fn": intkambe}


def use_surrogate(flag: bool):
    INTKAMBE["fn"] = intkambe_surrogate if flag else intkambe


# ----------------------------------------------------------------- lattice helpers
def area(a):
    return float(abs(a[0, 0] * a[1, 1] - a[0, 1] * a[1, 0]))


def recvec(a):
    """Rows b_i with a_i . b_j = 2 pi delta_ij (treams _misc.pyx:81 recvec2)."""
    return 2 * np.pi * np.linalg.inv(np.asarray(a, float)).T


def eta_auto(k, a):
    """treams' automatic eta for a 2d lattice (_esum.pyx:41-56)."""
    res = 1 / (k * np.sqrt(area(a)))
    absres = jnp.abs(res)
    res = jnp.where(absres < 0.125, res * 0.125 / absres, res)
    return res * np.sqrt(2 * np.pi)


def cube_points(n, dim=2):
    """Integer points of [-n, n]^dim sorted by shell index max|p_i|, and the shells."""
    ax = np.arange(-n, n + 1)
    pts = np.stack(np.meshgrid(*[ax] * dim, indexing="ij"), -1).reshape(-1, dim)
    shell = np.abs(pts).max(-1)
    order = np.argsort(shell, kind="stable")
    return pts[order], shell[order]


def padded_shells(nshells, dim=2):
    """Shells 0..nshells-1 padded to a common length.

    Returns points (S, M, dim) and mask (S, M).
    """
    pts, shell = cube_points(nshells - 1, dim)
    m = int(np.bincount(shell).max())
    out = np.zeros((nshells, m, dim), np.int64)
    mask = np.zeros((nshells, m), bool)
    for i in range(nshells):
        p = pts[shell == i]
        out[i, : len(p)] = p
        mask[i, : len(p)] = True
    return out, mask


# ----------------------------------------------------------------- summands
def _ls(lmax):
    return np.arange(-lmax, lmax + 1)


def real_terms(pts, valid, k, kpar, a, r, eta, lmax):
    """Summands of realsumcw2d, (K, P, L); _esum.pyx:411 (_realcw) and :521."""
    ls = _ls(lmax)
    vec = -(jnp.asarray(pts, float) @ a)  # constant-folded unless pts is traced
    coord = vec - r
    rho = jnp.hypot(coord[:, 0], coord[:, 1])
    valid = valid & (rho > 0)
    csafe = jnp.where(valid[:, None], coord, 1.0)
    rho = jnp.hypot(csafe[:, 0], csafe[:, 1])
    phi = jnp.arctan2(csafe[:, 1], csafe[:, 0])
    x = k[:, None] * rho[None, :]  # (K, P)
    n = 2 * np.abs(ls) - 1
    ik = INTKAMBE["fn"](n[None, None, :], x[..., None], eta[:, None, None])
    sign = np.where(ls < 0, (-1.0) ** ls, 1.0)
    pref = sign * jnp.exp(1j * ls[None, :] * phi[:, None])
    phase = jnp.exp(-1j * (vec @ kpar))  # (P,)
    t = x[..., None] ** np.abs(ls) * ik * pref[None] * phase[None, :, None]
    return jnp.where(valid[None, :, None], t, 0)


def rec_terms(pts, valid, k, kpar, a, r, eta, lmax):
    """Summands of recsumcw2d, (K, P, L); _esum.pyx:213 (_reccw2d) and :557."""
    ls = _ls(lmax)
    b = recvec(a)
    vec = kpar[None, :] + jnp.asarray(pts, float) @ b  # (P, 2), depends on kpar
    q2 = jnp.sum(vec * vec, -1)
    zero = q2 == 0
    vsafe = jnp.where(zero[:, None], 1.0, vec)  # double where: finite gradients
    q = jnp.sqrt(jnp.sum(vsafe * vsafe, -1))
    phi = jnp.arctan2(vsafe[:, 1], vsafe[:, 0])
    beta = jnp.where(zero[None, :], 0.0, q[None, :] / k[:, None])  # (K, P)
    eta2 = (eta * eta)[:, None]
    val = (beta * beta - 1) / (2 * eta2)
    small = jnp.abs(val) ** 2 < 1e-12  # _redincgamma(1, z ~ 0) -> 1
    vsafe2 = jnp.where(small, 1.0, val)
    redinc = jnp.where(small, 1.0, jnp.exp(-vsafe2) / (-vsafe2))  # Gamma(1,z)/(-z)
    bsafe = jnp.where(zero[None, :], 1.0, beta)
    t = (
        jnp.exp(1j * ls * phi[:, None])[None]
        * bsafe[..., None] ** np.abs(ls)
        * (redinc / eta2)[..., None]
    )
    t0 = jnp.where(ls == 0, 2 * jnp.exp(-val)[..., None], 0.0)
    t = jnp.where(zero[None, :, None], t0, t)
    t = t * jnp.exp(-1j * (vec @ r))[None, :, None]
    return jnp.where(valid[None, :, None], t, 0)


def _finish_real(s):
    return -2j * s / np.pi


def _finish_rec(s, k, kpar, a, r, eta, lmax):
    ls = _ls(lmax)
    s = s * (2j * (-1j) ** ls)[None] / (area(a) * k[:, None] ** 2)
    if not np.any(r):
        z2d = 1j * incgamma0(-0.5 / (eta * eta) + 0j) / np.pi
        s = s + jnp.where(ls == 0, z2d[:, None], 0.0)
    return s


def _odd_zero(s, kpar, r, lmax):
    """treams returns 0 for odd l if kpar = r = 0 (_esum.pyx:522)."""
    if np.any(r):
        return s
    odd = (_ls(lmax) % 2 == 1)[None]
    return jnp.where(odd & jnp.all(kpar == 0), 0.0, s)


# ----------------------------------------------------------------- strategies
_TERMS = {"real": real_terms, "rec": rec_terms}


def _finish(kind, s, k, kpar, a, r, eta, lmax):
    s = _finish_real(s) if kind == "real" else _finish_rec(s, k, kpar, a, r, eta, lmax)
    return _odd_zero(s, kpar, r, lmax)


def sum_cube(kind, lmax, k, kpar, a, r, n=MAX_SHELLS[2] - 1):
    """(a) fixed cube [-n, n]^2 (default: treams' maximum) plus mask; also (b)."""
    a, r = np.asarray(a, float), np.asarray(r, float)
    eta = eta_auto(k, a)
    pts, _ = cube_points(n)
    valid = np.ones(len(pts), bool)
    s = _TERMS[kind](pts, valid, k, kpar, a, r, eta, lmax).sum(1)
    return _finish(kind, s, k, kpar, a, r, eta, lmax)


def sum_while(kind, lmax, k, kpar, a, r, nshells=MAX_SHELLS[2]):
    """(c) shell-blocked while_loop with treams' stopping rule, batched over (K, l)."""
    a, r = np.asarray(a, float), np.asarray(r, float)
    eta = eta_auto(k, a)
    shells, mask = padded_shells(nshells)
    shape = (k.shape[0], 2 * lmax + 1)
    inf = jnp.full(shape, jnp.inf, jnp.complex128)

    def cond(c):
        i, s, _, pprev = c
        return (i < nshells) & jnp.any(jnp.abs(s - pprev) >= TOL)

    def body(c):
        i, s, prev, _ = c
        pts = jnp.asarray(shells)[i]
        valid = jnp.asarray(mask)[i]
        t = _TERMS[kind](pts, valid, k, kpar, a, r, eta, lmax)
        return i + 1, s + t.sum(1), s, prev

    zero = jnp.zeros(shape, jnp.complex128)
    nshell, s, _, _ = jax.lax.while_loop(cond, body, (0, zero, inf, inf))
    return _finish(kind, s, k, kpar, a, r, eta, lmax), nshell


# ------------------------------------------------------------ (b) host pre-pass
def prepass_shells(kind, lmax, k, kpar, a, r, tol=TOL, margin=1e-3):
    """Pick the shell count N on the host from k, eta and the lattice (strategy b).

    Cheap log-bounds of the largest summand on shell N (no special functions):

    - real: |(k rho)^|l| I_{2|l|-1}(k rho, eta)| <~ (k rho)^|l| eta^(2|l|-1)
      exp(-(k rho eta)^2 / 2 + 1 / (2 eta^2)) / ((k rho eta)^2), rho = shell distance;
    - rec: |beta^|l| exp(-v) / (v eta^2)|, v = (beta^2 - 1) / (2 eta^2),
      beta = shell distance / k.

    The shell distance is N times the lattice-line spacing (A / |a_i| in real space,
    2 pi / |a_i| in reciprocal space) minus |r| (resp. |kpar|). N is the first shell
    whose bound times the shell size (8 N) is below ``tol * margin``, plus one shell,
    maximised over the K axis and capped at treams' limit.
    """
    a = np.asarray(a, float)
    k = np.asarray(k, float)
    eta = np.abs(np.asarray(eta_auto(k, a)))
    ns = np.arange(1, MAX_SHELLS[2])[:, None]  # (S, 1)
    lab = np.array([0, 1, lmax])[:, None, None]
    if kind == "real":
        h = area(a) / np.linalg.norm(a, axis=1).max()
        rho = np.maximum(ns * h - np.linalg.norm(r), 1e-300)
        x = k[None] * rho  # (S, K)
        xe = x * eta
        logt = (
            lab * np.log(x)
            + (2 * lab - 1) * np.log(eta)
            - 0.5 * xe**2
            + 0.5 / eta**2
            - 2 * np.log(np.maximum(xe, 1e-300))
        )
        scale = 2 / np.pi
    else:
        g = 2 * np.pi / np.linalg.norm(a, axis=1).max()
        q = np.maximum(ns * g - np.linalg.norm(np.asarray(kpar, float)), 0)
        beta = q / k[None]
        v = (beta**2 - 1) / (2 * eta**2)
        with np.errstate(divide="ignore", invalid="ignore"):
            logt = (
                lab * np.log(np.maximum(beta, 1e-300))
                - v
                - np.log(np.maximum(np.abs(v), 1e-300))
                - 2 * np.log(eta)
            )
        logt = np.where(v > 1, logt, np.inf)  # only trust the bound past the peak
        scale = 2 / (area(a) * k[None] ** 2)
    logb = logt.max(0) + np.log(8 * ns) + np.log(scale)  # (S, K)
    ok = logb < np.log(tol * margin)
    # first shell from which every later shell is below the tolerance
    tail_ok = np.flip(np.logical_and.accumulate(np.flip(ok, 0), 0), 0)
    first = np.where(tail_ok.any(0), tail_ok.argmax(0) + 1, MAX_SHELLS[2] - 1)
    return int(min(first.max() + 1, MAX_SHELLS[2] - 1))
