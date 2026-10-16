"""Associated Legendre functions, spherical harmonics, pi and tau (issue #24 [2.7]).

Port of ``treams/special/_waves.pyx:30-155``: ``clpmv``, ``csph_harm``, ``lpmv``,
``sph_harm``, ``pi_fun`` and ``tau_fun``. For real arguments treams calls scipy's
``lpmv`` and ``sph_harm``; for complex arguments its own ``clpmv`` recurrence with
``w = csqrt(1 - z^2)``. treax uses one order-table recurrence for both (ADR-002):

* diagonal ``P_{|m|}^m = c_m w^{|m|}`` (``c_m = (-1)^m (2m - 1)!!`` for ``m >= 0``,
  ``1 / (2^{|m|} |m|!)`` for ``m < 0``, Condon-Shortley phase included, as in
  ``clpmv``), then upward in ``l``:
  ``(l - m) P_l^m = (2l - 1) x P_{l-1}^m - (l + m - 1) P_{l-2}^m`` (``clpmv``,
  _waves.pyx:55-61). This is the dominant direction in ``l``, so it is stable;
* the **normalised** tables use ``N_l^m P_l^m`` with
  ``N_l^m = sqrt((2l + 1) / (4 pi) (l - m)! / (l + m)!)`` (the spherical-harmonic
  normalisation), evaluated with the normalised recurrence
  (``a = sqrt((4l^2 - 1) / (l^2 - m^2))``), which does not overflow at large ``l``.

Tables have shape ``(*x.shape, lmax + 1, 2 lmax + 1)``; ``[..., l, lmax + m]`` holds
order ``m``. Entries with ``|m| > l`` are 0.

The branch of ``w`` follows ``clpmv``: ``w = csqrt((1 - x)(1 + x))`` for complex ``x``
(on the real axis with ``|x| > 1`` this is ``+i sqrt(x^2 - 1)`` for both signs of a
zero imaginary part, like treams), ``sqrt((1 - x)(1 + x))`` (NaN for ``|x| > 1``) for
real ``x``, as scipy. The factored form is more accurate than ``1 - x^2`` near
``x = +-1``.
"""

from __future__ import annotations

from functools import lru_cache
from math import lgamma, log, pi

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.typing import ArrayLike

from treax.special._misc import csqrt, safe_where
from treax.special._recurrence import check_order

#: treams' pole test for pi_fun: |sqrt(1 - x^2)|^2 < 1e-40 (_waves.pyx:118-125)
_POLE = 1e-40


# --------------------------------------------------------------- static coefficients


@lru_cache(maxsize=64)
def _coeffs(lmax: int, normalized: bool):
    """Host tables: diagonal constants c_m, recurrence A[l, m], B[l, m], N[l, m].

    ``P_l = A x P_{l-1} - B P_{l-2}`` for ``l > |m|``; ``N`` is the normalisation.
    """
    m = np.arange(-lmax, lmax + 1)
    am = np.abs(m)
    l = np.arange(lmax + 1)[:, None]  # noqa: E741
    valid = l > am
    lf = l.astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        if normalized:
            a = np.sqrt((4 * lf**2 - 1) / (lf**2 - am**2))
            b = np.sqrt(((lf - 1) ** 2 - am**2) / (4 * (lf - 1) ** 2 - 1))
            A = a
            B = a * np.where(lf - 1 >= am, b, 0.0)
        else:
            A = (2 * lf - 1) / (lf - m)
            B = (lf + m - 1) / (lf - m)
    A = np.where(valid, A, 0.0)
    B = np.where(valid, np.nan_to_num(B), 0.0)
    # diagonal constants
    if normalized:
        # N_{|m|}^{|m|} (2|m| - 1)!! (-1)^|m|, and N_l^{-m} P_l^{-m} = (-1)^m N P_l^m
        logc = np.array(
            [
                0.5 * (log((2 * k + 1) / (4 * pi)) - lgamma(2 * k + 1))
                + (lgamma(2 * k + 1) - k * log(2) - lgamma(k + 1))
                for k in am
            ]
        )
        c = np.exp(logc) * (-1.0) ** am * np.where(m < 0, (-1.0) ** am, 1.0)
    else:
        logc = np.array(
            [
                (lgamma(2 * k + 1) - k * log(2) - lgamma(k + 1))
                if mm >= 0
                else -(k * log(2) + lgamma(k + 1))
                for k, mm in zip(am, m, strict=True)
            ]
        )
        with np.errstate(over="ignore"):
            c = np.exp(logc) * np.where(m >= 0, (-1.0) ** am, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        lognorm = 0.5 * (
            np.log((2 * lf + 1) / (4 * pi))
            + np.vectorize(lgamma)(np.maximum(lf - m + 1, 1))
            - np.vectorize(lgamma)(np.maximum(lf + m + 1, 1))
        )
    with np.errstate(over="ignore"):  # entries beyond float64 are masked below
        norm = np.where(l >= am, np.exp(lognorm), 0.0)
    return c, A, B, norm


# ----------------------------------------------------------------------- recurrence


def _w(x: jnp.ndarray) -> jnp.ndarray:
    """sqrt(1 - x^2) with clpmv's branch (csqrt) for complex, NaN for real |x| > 1.

    Finite gradient at x = +-1 (double where, ADR-004).
    """
    s = (1 - x) * (1 + x)
    if jnp.issubdtype(x.dtype, jnp.complexfloating):
        return safe_where(s != 0, csqrt, s, jnp.zeros((), x.dtype))
    return safe_where(s != 0, jnp.sqrt, s, jnp.zeros((), x.dtype))


def _table(lmax: int, x: jnp.ndarray, w: jnp.ndarray, normalized: bool) -> jnp.ndarray:
    """P_l^m (or N_l^m P_l^m) for l = 0..lmax, m = -lmax..lmax: (..., L, M)."""
    c, A, B, _ = _coeffs(lmax, normalized)
    dtype = x.dtype
    am = np.abs(np.arange(-lmax, lmax + 1))
    # w^k for k = 0..lmax by repeated multiplication
    if lmax > 0:
        wk = jnp.cumprod(jnp.broadcast_to(w[..., None], (*w.shape, lmax)), axis=-1)
        wk = jnp.concatenate([jnp.ones_like(wk[..., :1]), wk], axis=-1)
    else:
        wk = jnp.ones((*w.shape, 1), dtype)
    diag = jnp.asarray(c, dtype) * wk[..., am]  # (..., M)
    xm = x[..., None]
    zeros = jnp.zeros_like(diag)

    def step(carry, inp):
        p1, p2 = carry  # P_{l-1}, P_{l-2}
        l, a, b = inp  # noqa: E741
        rec = a * xm * p1 - b * p2
        p = jnp.where(l == am, diag, jnp.where(l > am, rec, zeros))
        return (p, p1), p

    ls = np.arange(lmax + 1)
    _, ps = lax.scan(
        step,
        (zeros, zeros),
        (jnp.asarray(ls), jnp.asarray(A, x.real.dtype), jnp.asarray(B, x.real.dtype)),
    )
    return jnp.moveaxis(ps, 0, -2)


def _as_float(x):
    x = jnp.asarray(x)
    return x.astype(jnp.result_type(x, 1.0))


# --------------------------------------------------------------------------- tables


def lpmv_table(lmax: int, x: ArrayLike, normalized: bool = False) -> jnp.ndarray:
    """Associated Legendre functions ``P_l^m(x)`` for all ``l <= lmax``, ``|m| <= l``.

    treams: ``lpmv(m, l, x)`` (_waves.pyx:78-85), i.e. scipy ``lpmv`` for real ``x``
    and ``clpmv`` (_waves.pyx:30-61) for complex ``x``. Condon-Shortley phase
    included. Real input gives real output (NaN for ``|x| > 1`` and ``m != 0``, like
    scipy); complex input uses ``w = csqrt(1 - x^2)`` like ``clpmv``.

    Args:
        lmax: Static maximal degree, ``>= 0``.
        x: Real or complex argument, any shape.
        normalized: Return ``N_l^m P_l^m`` with
            ``N_l^m = sqrt((2l + 1) / (4 pi) (l - m)! / (l + m)!)`` instead, computed
            with the normalised recurrence (no overflow at large ``l``).

    Returns:
        Array ``(*x.shape, lmax + 1, 2 lmax + 1)``; order ``m`` at index
        ``lmax + m``; 0 where ``|m| > l``.
    """
    lmax = check_order(lmax, "lmax")
    x = _as_float(x)
    return _table(lmax, x, _w(x), bool(normalized))


def sph_harm_table(lmax: int, phi: ArrayLike, theta: ArrayLike) -> jnp.ndarray:
    """Spherical harmonics ``Y_l^m(theta, phi)`` for all ``l <= lmax``, ``|m| <= l``.

    treams: ``sph_harm(m, l, phi, theta)`` (_waves.pyx:88-93), scipy for real
    ``theta`` and ``csph_harm`` (_waves.pyx:66-75) for complex ``theta``:
    ``Y = N_l^m P_l^m(cos theta) e^{i m phi}``. For real ``theta``,
    ``sqrt(1 - cos^2 theta)`` is taken as ``|sin theta|``, which is accurate near
    the poles; for complex ``theta`` the branch of ``csqrt(1 - cos^2 theta)`` is
    used, like ``csph_harm``.

    Args:
        lmax: Static maximal degree, ``>= 0``.
        phi: Azimuth (real), broadcasts with ``theta``.
        theta: Polar angle, real or complex.

    Returns:
        Complex array ``(*broadcast(phi, theta).shape, lmax + 1, 2 lmax + 1)``; 0
        where ``|m| > l``.
    """
    lmax = check_order(lmax, "lmax")
    theta = _as_float(theta)
    phi = _as_float(phi)
    x = jnp.cos(theta)
    s = jnp.sin(theta)
    if jnp.issubdtype(theta.dtype, jnp.complexfloating):
        # csqrt(sin^2) = +-sin theta with Re >= 0; ties (Re sin = 0) go through
        # the clpmv formula to get the same side of the cut as treams
        re = jnp.real(s)
        w = jnp.where(re > 0, s, jnp.where(re < 0, -s, _w(x)))
    else:
        w = jnp.abs(s)
    p = _table(lmax, x, w, True)
    return p * azimuthal_phase(lmax, phi)[..., None, :]


def azimuthal_phase(lmax: int, phi: jnp.ndarray) -> jnp.ndarray:
    """``exp(i m phi)`` for ``m = -lmax..lmax`` (real ``phi``): ``(..., 2 lmax + 1)``.

    One complex exponential per element; the orders are its integer powers (and
    their conjugates for ``m < 0``). A table of ``exp(i m phi)`` costs ``2 lmax + 1``
    exponentials, and XLA recomputes them in every fused consumer.
    """
    e1 = jnp.exp(1j * phi)
    pos = [jnp.ones_like(e1)]
    for _ in range(lmax):
        pos.append(pos[-1] * e1)
    return jnp.stack([jnp.conj(v) for v in pos[:0:-1]] + pos, -1)


def pi_fun_table(lmax: int, x: ArrayLike, normalized: bool = False) -> jnp.ndarray:
    """Angular functions ``pi_l^m(x) = m P_l^m(x) / sqrt(1 - x^2)``.

    treams: ``pi_fun(l, m, x)`` (_waves.pyx:96-125). Where
    ``|sqrt(1 - x^2)|^2 < 1e-40`` the limits of treams are used:
    ``-x^{l+1} l (l + 1) / 2`` for ``m = 1``, ``-x^{l+1} / 2`` for ``m = -1`` and 0
    otherwise. Real ``|x| > 1`` gives NaN, like treams.

    Args:
        lmax: Static maximal degree, ``>= 0``.
        x: Real or complex argument.
        normalized: Multiply by ``N_l^m`` (see :func:`lpmv_table`).

    Returns:
        Array ``(*x.shape, lmax + 1, 2 lmax + 1)``.
    """
    lmax = check_order(lmax, "lmax")
    x = _as_float(x)
    w = _w(x)
    return _pi_from(_table(lmax, x, w, bool(normalized)), x, w, bool(normalized))


def _pi_from(p, x, w, normalized):
    """``pi`` table from the ``P`` table ``p = _table(lmax, x, w, normalized)``."""
    lmax = p.shape[-2] - 1
    m = np.arange(-lmax, lmax + 1)
    l = np.arange(lmax + 1)[:, None]  # noqa: E741
    pole = (jnp.abs(w) ** 2 < _POLE)[..., None, None]
    wb = w[..., None, None]
    val = safe_where(~pole, lambda v: m * p / v, wb, jnp.zeros((), p.dtype))
    # integer powers x^(l+1) by multiplication (an array exponent lowers to pow)
    xl = [x]
    for _ in range(lmax):
        xl.append(xl[-1] * x)
    xl = jnp.stack(xl, -1)[..., None]
    lim = jnp.where(m == 1, -xl * (l * (l + 1) * 0.5), jnp.where(m == -1, -xl * 0.5, 0))
    lim = jnp.where(l >= np.abs(m), lim, 0)
    if normalized:
        lim = lim * jnp.asarray(_coeffs(lmax, True)[3], x.real.dtype)
    inside = l >= np.abs(m)
    return jnp.where(inside, jnp.where(pole, lim.astype(p.dtype), val), 0)


def tau_fun_table(lmax: int, x: ArrayLike, normalized: bool = False) -> jnp.ndarray:
    """Angular functions ``tau_l^m(x) = d P_l^m(cos theta) / d theta``.

    treams: ``tau_fun(l, m, x)`` (_waves.pyx:128-155),
    ``(P_l^{m+1} - (l + m)(l - m + 1) P_l^{m-1}) / 2``. With ``normalized`` the
    result is multiplied by ``N_l^m``, i.e.
    ``(sqrt((l+m+1)(l-m)) Pn_l^{m+1} - sqrt((l+m)(l-m+1)) Pn_l^{m-1}) / 2`` in
    normalised functions.

    Args:
        lmax: Static maximal degree, ``>= 0``.
        x: Real or complex argument.
        normalized: Multiply by ``N_l^m`` (see :func:`lpmv_table`).

    Returns:
        Array ``(*x.shape, lmax + 1, 2 lmax + 1)``; 0 where ``|m| > l``.
    """
    lmax = check_order(lmax, "lmax")
    x = _as_float(x)
    return _tau_from(_table(lmax, x, _w(x), bool(normalized)), x, bool(normalized))


def _pi_tau_fun_tables(
    lmax: int, x: jnp.ndarray, w: jnp.ndarray, normalized: bool = False
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Private helper for pi/tau tables from ``x`` and a supplied ``w``.

    Used where ``w = sqrt(1 - x^2)`` is known more accurately from geometry.
    """
    p = _table(lmax, x, w, bool(normalized))
    return _pi_from(p, x, w, bool(normalized)), _tau_from(p, x, bool(normalized))


def _tau_from(p, x, normalized):
    """``tau`` table from the ``P`` table ``p = _table(lmax, x, w, normalized)``."""
    lmax = p.shape[-2] - 1
    pad = jnp.zeros_like(p[..., :1])
    up = jnp.concatenate([p[..., 1:], pad], -1)  # P^{m+1}
    down = jnp.concatenate([pad, p[..., :-1]], -1)  # P^{m-1}
    m = np.arange(-lmax, lmax + 1)
    l = np.arange(lmax + 1)[:, None]  # noqa: E741
    inside = l >= np.abs(m)
    with np.errstate(invalid="ignore"):
        if normalized:
            cu = np.sqrt(np.maximum((l + m + 1) * (l - m), 0))
            cd = np.sqrt(np.maximum((l + m) * (l - m + 1), 0))
        else:
            cu = np.ones_like(l + m)
            cd = (l + m) * (l - m + 1)
    cu = np.where(inside, 0.5 * cu, 0.0)
    cd = np.where(inside, 0.5 * cd, 0.0)
    rd = x.real.dtype
    out = jnp.asarray(cu, rd) * up - jnp.asarray(cd, rd) * down
    return jnp.where(inside, out, 0)


# ------------------------------------------------------------- treams-style wrappers


def _static_int(v, what):
    if isinstance(v, jax.core.Tracer):
        raise TypeError(f"{what} must be static (host int or NumPy array)")
    arr = np.asarray(v)
    if arr.dtype.kind not in "iub":
        if arr.dtype.kind != "f" or not np.all(arr == np.round(arr)):
            raise ValueError(f"{what} must be integers, got {v!r}")
    return arr.astype(np.int64)


def _gather(table: jnp.ndarray, lmax: int, l, m, xshape) -> jnp.ndarray:  # noqa: E741
    """Pick ``table[..., l, lmax + m]`` with l, m broadcast against the batch shape."""
    shape = jnp.broadcast_shapes(xshape, l.shape, m.shape)
    ok = (l >= 0) & (np.abs(m) <= l)
    flat = np.where(ok, l * (2 * lmax + 1) + (m + lmax), 0)
    t = table.reshape(*table.shape[:-2], -1)
    t = jnp.broadcast_to(t, (*shape, t.shape[-1]))
    idx = jnp.broadcast_to(jnp.asarray(flat), shape)[..., None]
    out = jnp.take_along_axis(t, idx, axis=-1)[..., 0]
    return out, jnp.broadcast_to(jnp.asarray(ok), shape)


def _lmax_of(l):  # noqa: E741
    return max(int(l.max()), 0) if l.size else 0


def lpmv(m: ArrayLike, l: ArrayLike, x: ArrayLike) -> jnp.ndarray:  # noqa: E741
    """Associated Legendre function ``P_l^m(x)`` (treams/scipy ``lpmv(m, l, x)``).

    Gathers from :func:`lpmv_table` (_waves.pyx:78-85). ``|m| > l`` (including
    ``l < 0``) gives 0 like treams.

    Args:
        m: Static integer order(s).
        l: Static integer degree(s).
        x: Real or complex argument; broadcasts with ``m`` and ``l``.

    Returns:
        Array with the broadcast shape.
    """
    m = _static_int(m, "m")
    l = _static_int(l, "l")  # noqa: E741
    x = _as_float(x)
    lmax = _lmax_of(l)
    out, ok = _gather(lpmv_table(lmax, x), lmax, l, m, x.shape)
    return jnp.where(ok, out, jnp.zeros((), out.dtype))


def sph_harm(m: ArrayLike, l: ArrayLike, phi: ArrayLike, theta: ArrayLike):  # noqa: E741
    """Spherical harmonic ``Y_l^m(theta, phi)`` in treams' argument order.

    treams: ``sph_harm(m, l, phi, theta)`` (_waves.pyx:88-93), complex ``theta``
    allowed. For ``m > l`` this is NaN, like treams (``lgamma(l - m + 1)`` is a pole,
    ``0 * inf``). For ``m < -l`` with **real** ``theta`` (scipy) it is also NaN, but
    for **complex** ``theta`` (``csph_harm``) it is 0: ``lgamma(l + m + 1)`` is the
    pole there, giving ``exp(-inf) = 0``, so the ``0 * 0`` from ``clpmv``'s exact zero
    survives instead of ``0 * inf`` (D20).

    Args:
        m: Static integer order(s).
        l: Static integer degree(s).
        phi: Azimuth (real).
        theta: Polar angle, real or complex.

    Returns:
        Complex array with the broadcast shape of all arguments.
    """
    m = _static_int(m, "m")
    l = _static_int(l, "l")  # noqa: E741
    phi = _as_float(phi)
    theta = _as_float(theta)
    lmax = _lmax_of(l)
    shape = jnp.broadcast_shapes(phi.shape, theta.shape)
    t = sph_harm_table(
        lmax, jnp.broadcast_to(phi, shape), jnp.broadcast_to(theta, shape)
    )
    out, ok = _gather(t, lmax, l, m, shape)
    nan = jnp.array(jnp.nan, out.dtype)
    if jnp.issubdtype(theta.dtype, jnp.complexfloating):
        # D20: m < -l gives 0 (not NaN) for complex theta only.
        zero_below = (np.asarray(l) >= 0) & (np.asarray(m) < -np.asarray(l))
        fallback = jnp.where(jnp.asarray(zero_below), jnp.zeros((), out.dtype), nan)
    else:
        fallback = nan
    return jnp.where(ok, out, fallback)


def pi_fun(l: ArrayLike, m: ArrayLike, x: ArrayLike) -> jnp.ndarray:  # noqa: E741
    """Angular function ``pi_l^m(x)`` (treams ``pi_fun(l, m, x)``, _waves.pyx:96).

    Args:
        l: Static integer degree(s).
        m: Static integer order(s).
        x: Real or complex argument.

    Returns:
        Array with the broadcast shape; 0 where ``|m| > l``.
    """
    m = _static_int(m, "m")
    l = _static_int(l, "l")  # noqa: E741
    x = _as_float(x)
    lmax = _lmax_of(l)
    out, ok = _gather(pi_fun_table(lmax, x), lmax, l, m, x.shape)
    return jnp.where(ok, out, jnp.zeros((), out.dtype))


def tau_fun(l: ArrayLike, m: ArrayLike, x: ArrayLike) -> jnp.ndarray:  # noqa: E741
    """Angular function ``tau_l^m(x)`` (treams ``tau_fun(l, m, x)``, _waves.pyx:128).

    Args:
        l: Static integer degree(s).
        m: Static integer order(s).
        x: Real or complex argument.

    Returns:
        Array with the broadcast shape; 0 where ``|m| > l`` (treams returns
        ``P_l^{-l} / 2`` for ``m = -l - 1``, see D19).
    """
    m = _static_int(m, "m")
    l = _static_int(l, "l")  # noqa: E741
    x = _as_float(x)
    lmax = _lmax_of(l)
    out, ok = _gather(tau_fun_table(lmax, x), lmax, l, m, x.shape)
    return jnp.where(ok, out, jnp.zeros((), out.dtype))
