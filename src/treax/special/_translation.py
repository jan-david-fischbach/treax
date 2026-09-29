r"""Translation coefficients of vector spherical waves (issue #34 [3.5]).

Port of ``treams/special/_waves.pyx:438-565`` (``_tl_vsw_helper``, ``tl_vsw_A``,
``tl_vsw_B``, ``tl_vsw_rA``, ``tl_vsw_rB``). For modes ``(lambda, mu)`` (rows) and
``(l, m)`` (columns), treams sums over ``p``:

.. math::

    A = \sum_p C^A_{\lambda\mu, lm, p} \, z_p(kr) \, P_p^{m-\mu}(\cos\theta)
        \, e^{i (m - \mu) \varphi}

(and the same with ``C^B`` for ``B``), where ``z_p`` is ``h_p^(1)`` (singular) or
``j_p`` (regular) and ``P_p^{d}`` the unnormalised associated Legendre function
(``lpmv``). The coefficient tensor ``C`` depends only on the (static) mode indices:

* ``C^A = s (2p + 1) i^{lambda - l + p} sqrt((p - d)! / (p + d)!)
  3j(l, lambda, p; m, -mu, mu - m) 3j(l, lambda, p; 0, 0, 0)
  (l (l + 1) + lambda (lambda + 1) - p (p + 1))``,
* ``C^B`` the same with ``3j(l, lambda, p - 1; 0, 0, 0)`` and
  ``sqrt((l + lambda + 1 + p)(l + lambda + 1 - p)(p + lambda - l)(p - lambda + l))``
  instead of the last factor,

with ``d = m - mu`` and ``s = (-1)^m / 2 sqrt((2l + 1)(2 lambda + 1) /
(l (l + 1) lambda (lambda + 1)))``. It is computed on the host from the Wigner 3j
tables (#25) and cached per ``lmax``. The dynamic part is one Bessel table and one
Legendre table up to ``p = 2 lmax``; the result is a contraction over ``p``
(accumulated in a ``scan`` over ``p``, so the peak memory is a few times the
``(..., N, N)`` output), for ``N`` modes.

Modes are ordered like treams' spherical wave bases: ``l = 1 .. lmax`` and, for each
``l``, ``m = -l .. l``. Coefficients with ``l = 0`` or ``lambda = 0`` are 0 (treams
raises ``ZeroDivisionError``, D5).
"""

from functools import lru_cache
from math import lgamma

import jax
import jax.numpy as jnp
import numpy as np

from treax.special._bessel_sph import spherical_hankel1_table, spherical_jn_table
from treax.special._legendre import lpmv_table
from treax.special._recurrence import check_order
from treax.special._wigner3j import wigner3j_table

__all__ = [
    "tl_vsw_A",
    "tl_vsw_A_table",
    "tl_vsw_B",
    "tl_vsw_B_table",
    "tl_vsw_rA",
    "tl_vsw_rA_table",
    "tl_vsw_rB",
    "tl_vsw_rB_table",
    "vsw_modes",
]


def vsw_modes(lmax: int) -> tuple[np.ndarray, np.ndarray]:
    """Mode indices ``(l, m)`` of the translation tables (``l = 1 .. lmax``).

    Args:
        lmax: Maximal degree, a static int ``>= 1``.

    Returns:
        Host int arrays ``l`` and ``m`` of length ``lmax (lmax + 2)``.
    """
    lmax = check_order(lmax, "lmax")
    l = np.concatenate([np.full(2 * n + 1, n) for n in range(1, lmax + 1)])  # noqa: E741
    m = np.concatenate([np.arange(-n, n + 1) for n in range(1, lmax + 1)])
    return l.astype(np.int64), m.astype(np.int64)


def _coeffs(lam, mu, l, m, pmax, kind):  # noqa: E741
    """``C[..., p]`` for index arrays (broadcast), ``p = 0 .. pmax``, host complex."""
    arrs = (np.asarray(a, np.int64) for a in (lam, mu, l, m))
    lam, mu, l, m = np.broadcast_arrays(*arrs)  # noqa: E741
    jmax = int(max(lam.max(initial=0), l.max(initial=0), 0))
    t3 = wigner3j_table(max(jmax, 0))  # [j1, j2, j3, m1 + jmax, m2 + jmax]
    p = np.arange(pmax + 1)
    ex = (Ellipsis, None)
    lb, lamb, mb, mub = l[ex], lam[ex], m[ex], mu[ex]
    d = mb - mub
    ok_lm = (lb > 0) & (lamb > 0) & (np.abs(mb) <= lb) & (np.abs(mub) <= lamb)
    if kind == "A":
        q = p
        pmin = np.maximum(np.abs(lamb - lb), np.abs(d))
        pmaxv = lb + lamb
    else:
        q = p - 1
        pmin = np.maximum(np.abs(lamb - lb) + 1, np.abs(d))
        pmaxv = lb + lamb - 1
    ok = ok_lm & (p >= pmin) & (p <= pmaxv) & ((q + lb + lamb) % 2 == 0)
    ok &= (q >= np.abs(lb - lamb)) & (q <= lb + lamb) & (p <= 2 * jmax)
    # clip indices for the gathers; masked entries are zeroed below
    lc = np.where(ok, lb, 0)
    lamc = np.where(ok, lamb, 0)
    pc = np.where(ok, p, 0)
    qc = np.where(ok, q, 0)
    mc = np.where(ok, mb, 0) + jmax
    muc = np.where(ok, -mub, 0) + jmax
    w1 = t3[lc, lamc, pc, mc, muc]
    w0 = t3[lc, lamc, qc, jmax, jmax]
    lg = np.vectorize(lgamma, otypes=[float])
    fac = np.exp(
        0.5 * (lg(np.where(ok, pc - d, 0) + 1) - lg(np.where(ok, pc + d, 0) + 1))
    )
    phase = 1j ** ((lamb - lb + p) % 4)
    val = (2 * p + 1) * phase * fac * w1 * w0
    lf, lamf, pf = lb.astype(float), lamb.astype(float), p.astype(float)
    if kind == "A":
        val = val * (lf * (lf + 1) + lamf * (lamf + 1) - pf * (pf + 1))
    else:
        rad = (lf + lamf + 1 + pf) * (lf + lamf + 1 - pf) * (pf + lamf - lf)
        rad = rad * (pf - lamf + lf)
        val = val * np.sqrt(np.where(ok, rad, 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (
            0.5
            * (1.0 - 2.0 * (m % 2))
            * np.sqrt((2 * l + 1) * (2 * lam + 1) / (l * (l + 1.0) * lam * (lam + 1)))
        )
    s = np.where((l > 0) & (lam > 0), s, 0.0)
    return np.where(ok, val * s[ex], 0)


@lru_cache(maxsize=32)
def _table_coeffs(lmax, kind):
    """Dense ``C[i, j, p]`` over the mode grid and the index ``d_ij + 2 lmax``."""
    lv, mv = vsw_modes(lmax)
    c = _coeffs(lv[:, None], mv[:, None], lv[None, :], mv[None, :], 2 * lmax, kind)
    d = mv[None, :] - mv[:, None]
    c.setflags(write=False)
    return c, d


def _dynamic(pmax, kr, theta, regular):
    """``W[..., p, d + pmax] = z_p(kr) P_p^d(cos theta)``."""
    kr = jnp.asarray(kr)
    if regular:
        z = spherical_jn_table(pmax, kr)
    else:
        z = spherical_hankel1_table(pmax, kr.astype(jnp.result_type(kr.dtype, complex)))
    theta = jnp.asarray(theta)
    theta = theta.astype(jnp.result_type(theta.dtype, float))
    p = lpmv_table(pmax, jnp.cos(theta))  # (..., pmax + 1, 2 pmax + 1)
    return z[..., :, None] * p


def _table_core(lmax, kr, theta, phi, kind, regular):
    c, d = _table_coeffs(lmax, kind)
    pmax = 2 * lmax
    kr, theta, phi = jnp.broadcast_arrays(*(jnp.asarray(a) for a in (kr, theta, phi)))
    w = _dynamic(pmax, kr, theta, regular)  # (..., P, D)
    # sum_p C[i, j, p] W[..., p, d_ij], accumulated over p so that only (..., N, N)
    # arrays are live (a gather of W[..., :, d_ij] would hold (..., P, N, N))
    dj = jnp.asarray(d + pmax)
    cp = jnp.moveaxis(jnp.asarray(c), -1, 0)  # (P, N, N)

    def step(acc, xs):
        c_p, w_p = xs  # (N, N), (..., D)
        return acc + c_p * w_p[..., dj], None

    acc0 = jnp.zeros(w.shape[:-2] + d.shape, jnp.result_type(w.dtype, complex))
    out, _ = jax.lax.scan(step, acc0, (cp, jnp.moveaxis(w, -2, 0)))
    phi = jnp.asarray(phi)
    phi = phi.astype(jnp.result_type(phi.dtype, float))
    return out * jnp.exp(1j * jnp.asarray(d) * phi[..., None, None])


_table_jit = jax.jit(_table_core, static_argnums=(0, 4, 5))


def _table(lmax, kr, theta, phi, kind, regular):
    lmax = check_order(lmax, "lmax")
    if lmax < 1:
        raise ValueError("lmax must be >= 1 (there are no l = 0 vector waves)")
    return _table_jit(lmax, jnp.asarray(kr), jnp.asarray(theta), jnp.asarray(phi),
                      kind, regular)  # fmt: skip


def _table_doc(name, src, regular):
    z = "j_p (regular)" if regular else "h_p^(1) (singular)"
    return f"""Translation coefficients ``{name}`` for all mode pairs up to ``lmax``.

    Table version of ``treams.special.{src}``, with ``{z}``.

    Args:
        lmax: Static maximal degree ``>= 1``.
        kr: Radial argument (for example a leading ``K`` axis and pairs ``P``).
            Broadcasts with the angles.
        theta: Polar angle of the translation vector (real or complex).
        phi: Azimuth of the translation vector (real).

    Returns:
        Complex array ``(*shape, N, N)`` with ``N = lmax (lmax + 2)``; rows are
        ``(lambda, mu)``, columns ``(l, m)``, ordered as :func:`vsw_modes`.
    """


def tl_vsw_A_table(lmax, kr, theta, phi):  # noqa: D103
    return _table(lmax, kr, theta, phi, "A", False)


def tl_vsw_B_table(lmax, kr, theta, phi):  # noqa: D103
    return _table(lmax, kr, theta, phi, "B", False)


def tl_vsw_rA_table(lmax, kr, theta, phi):  # noqa: D103
    return _table(lmax, kr, theta, phi, "A", True)


def tl_vsw_rB_table(lmax, kr, theta, phi):  # noqa: D103
    return _table(lmax, kr, theta, phi, "B", True)


tl_vsw_A_table.__doc__ = _table_doc("A", "tl_vsw_A (_waves.pyx:458)", False)
tl_vsw_B_table.__doc__ = _table_doc("B", "tl_vsw_B (_waves.pyx:510)", False)
tl_vsw_rA_table.__doc__ = _table_doc("A", "tl_vsw_rA (_waves.pyx:484)", True)
tl_vsw_rB_table.__doc__ = _table_doc("B", "tl_vsw_rB (_waves.pyx:539)", True)


# ------------------------------------------------------------- elementwise API


def _static_ints(v, name):
    if isinstance(v, jax.core.Tracer):
        raise TypeError(f"{name} must be static (a Python int or NumPy integer array)")
    a = np.asarray(v)
    if a.dtype.kind == "f" and np.all(a == np.round(a)):
        a = a.astype(np.int64)
    if a.dtype.kind not in "iu":
        raise ValueError(f"{name} must be integers, got {v!r}")
    return a.astype(np.int64)


def _elementwise(lam, mu, l, m, kr, theta, phi, kind, regular):  # noqa: E741
    idx = [
        _static_ints(a, n)
        for a, n in zip((lam, mu, l, m), ("lambda_", "mu", "l", "m"), strict=True)
    ]
    if any(np.any(a < 0) for a in (idx[0], idx[2])):
        raise ValueError("l and lambda_ must be non-negative")
    args = [jnp.asarray(a) for a in (kr, theta, phi)]
    shape = np.broadcast_shapes(*(a.shape for a in idx), *(a.shape for a in args))
    lam, mu, l, m = (np.broadcast_to(a, shape) for a in idx)  # noqa: E741
    pmax = int((lam + l).max(initial=0))
    c = _coeffs(lam, mu, l, m, pmax, kind)  # (*shape, P)
    d = m - mu
    dd = np.clip(d, -pmax, pmax) + pmax
    kr, theta, phi = (jnp.broadcast_to(a, shape) for a in args)
    w = _dynamic(pmax, kr, theta, regular)  # (*shape, P, D)
    wg = jnp.take_along_axis(w, jnp.asarray(dd)[..., None, None], axis=-1)[..., 0]
    out = jnp.sum(wg * jnp.asarray(c), axis=-1)
    phi = phi.astype(jnp.result_type(phi.dtype, float))
    return out * jnp.exp(1j * jnp.asarray(d) * phi)


def _elem_doc(name, src):
    return f"""Translation coefficient ``{name}``, elementwise (treams API).

    Port of ``treams.special.{src}``. The mode indices are static integers
    (broadcast with the arguments); ``l = 0`` or ``lambda_ = 0`` gives 0 (D5).

    Returns:
        Complex array with the broadcast shape of all arguments.
    """


def tl_vsw_A(lambda_, mu, l, m, kr, theta, phi):  # noqa: D103, E741
    return _elementwise(lambda_, mu, l, m, kr, theta, phi, "A", False)


def tl_vsw_B(lambda_, mu, l, m, kr, theta, phi):  # noqa: D103, E741
    return _elementwise(lambda_, mu, l, m, kr, theta, phi, "B", False)


def tl_vsw_rA(lambda_, mu, l, m, kr, theta, phi):  # noqa: D103, E741
    return _elementwise(lambda_, mu, l, m, kr, theta, phi, "A", True)


def tl_vsw_rB(lambda_, mu, l, m, kr, theta, phi):  # noqa: D103, E741
    return _elementwise(lambda_, mu, l, m, kr, theta, phi, "B", True)


tl_vsw_A.__doc__ = _elem_doc("A", "tl_vsw_A (_waves.pyx:458)")
tl_vsw_B.__doc__ = _elem_doc("B", "tl_vsw_B (_waves.pyx:510)")
tl_vsw_rA.__doc__ = _elem_doc("A", "tl_vsw_rA (_waves.pyx:484)")
tl_vsw_rB.__doc__ = _elem_doc("B", "tl_vsw_rB (_waves.pyx:539)")
