r"""Wigner small-d and D matrices (issue #26 [2.9]).

Port of ``treams/special/_wignerd.pyx`` (``wignersmalld``, ``wignerd``). The
convention is treams' (Wikipedia / Varshalovich, the opposite angle of Dachsel and
Mathematica):

.. math::

    d^l_{mk}(\theta) = \sum_s (-1)^{m - k + s}
    \frac{\sqrt{(l + m)! (l - m)! (l + k)! (l - k)!}}
    {(l + k - s)! s! (m - k + s)! (l - m - s)!}
    \cos^{2l + k - m - 2s}\frac\theta2 \sin^{m - k + 2s}\frac\theta2,

    D^l_{mk}(\varphi, \theta, \psi)
    = e^{-i m \varphi} d^l_{mk}(\theta) e^{-i k \psi}.

treams evaluates one element per call with Dachsel's recursions in ``m`` and ``k``
(with a per-call cache), after reducing ``theta`` to ``[0, pi/2]``. treax evaluates an
**order table** (ADR-002) for all ``l <= lmax`` and ``|m|, |k| <= l`` at once:

* start at ``l0 = max(|m|, |k|)``, where the sum above has a single term (host
  coefficient times integer powers of ``cos(theta/2)``, ``sin(theta/2)``);
* recur upwards in ``l`` with the three-term recurrence (it reduces to Bonnet's
  recursion for the Legendre polynomials at ``m = k = 0``):

  .. math::

      (l - 1) \sqrt{(l^2 - m^2)(l^2 - k^2)} d^l_{mk}
      = (2l - 1) [l (l - 1) \cos\theta - m k] d^{l-1}_{mk}
      - l \sqrt{((l-1)^2 - m^2)((l-1)^2 - k^2)} d^{l-2}_{mk}.

  Like the Legendre recursion in ``l`` (#24) this runs in the dominant direction.

The same formulas hold for complex ``theta`` (analytic continuation).
"""

from __future__ import annotations

from functools import lru_cache
from math import lgamma

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from treax.special._recurrence import check_order

__all__ = ["wignerd", "wignerd_table", "wignersmalld", "wignersmalld_table"]


@lru_cache(maxsize=64)
def _coeffs(lmax: int):
    """Host constants: start values ``c0 cos^p sin^q`` at ``l0`` and recurrence rows."""
    m = np.arange(-lmax, lmax + 1)[:, None]
    k = m.T
    l0 = np.maximum(np.abs(m), np.abs(k))
    s0 = np.maximum(0, k - m)
    j = l0
    lg = np.vectorize(lgamma)
    logc = 0.5 * (lg(j + m + 1) + lg(j - m + 1) + lg(j + k + 1) + lg(j - k + 1)) - (
        lg(j + k - s0 + 1) + lg(s0 + 1) + lg(m - k + s0 + 1) + lg(j - m - s0 + 1)
    )
    c0 = (1.0 - 2.0 * ((m - k + s0) % 2)) * np.exp(logc)
    p = 2 * j + k - m - 2 * s0
    q = m - k + 2 * s0
    l = np.arange(lmax + 1)[:, None, None]  # noqa: E741
    lf = l.astype(float)
    mf, kf = m.astype(float), k.astype(float)
    special = (l == 1) & (l0 == 0)  # d^1_00 = cos(theta): the recurrence is 0 = 0
    valid = (l > l0) & ~special
    with np.errstate(divide="ignore", invalid="ignore"):
        den = (lf - 1) * np.sqrt((lf**2 - mf**2) * (lf**2 - kf**2))
        a1 = np.where(valid, (2 * lf - 1) * lf * (lf - 1) / den, 0.0)
        a0 = np.where(valid, (2 * lf - 1) * mf * kf / den, 0.0)
        b = np.where(
            valid,
            lf
            * np.sqrt(np.abs(((lf - 1) ** 2 - mf**2) * ((lf - 1) ** 2 - kf**2)))
            / den,
            0.0,
        )
    start = l == l0
    return c0, p, q, a1, a0, b, start, special


def _powers(x, n):
    """``x^0 .. x^n`` on a new last axis (products, so gradients stay finite)."""
    out = [jnp.ones_like(x)]
    for _ in range(n):
        out.append(out[-1] * x)
    return jnp.stack(out, axis=-1)


def _recur(lmax, theta, mi, ki, elementwise):
    """``d^l_{mk}`` for ``l = 0 .. lmax`` (new leading axis) at the index arrays.

    ``mi``, ``ki`` are host indices ``m + lmax``, ``k + lmax``. With
    ``elementwise=False`` they are the full ``(2 lmax + 1)^2`` grid and the result has
    shape ``(lmax + 1, *theta.shape, *mi.shape)``; with ``elementwise=True`` they have
    ``theta``'s shape (one ``(m, k)`` per element, the treams-style scalar API), and
    the result ``(lmax + 1, *theta.shape)``. The recursions of different ``(m, k)``
    are independent, so the scalar API never builds the full table.
    """
    c0, p, q, a1, a0, b, start, special = _coeffs(lmax)
    c0, p, q = c0[mi, ki], p[mi, ki], q[mi, ki]
    rows = tuple(jnp.asarray(r[:, mi, ki]) for r in (a1, a0, b, start, special))
    half = theta / 2
    cp = _powers(jnp.cos(half), 2 * lmax)
    sp = _powers(jnp.sin(half), 2 * lmax)
    if elementwise:
        cp = jnp.take_along_axis(cp, jnp.asarray(p)[..., None], -1)[..., 0]
        sp = jnp.take_along_axis(sp, jnp.asarray(q)[..., None], -1)[..., 0]
        x = jnp.cos(theta)
    else:
        cp, sp = cp[..., p], sp[..., q]
        x = jnp.cos(theta)[..., None, None]
    init = jnp.asarray(c0) * cp * sp
    zero = jnp.zeros_like(init)

    def step(carry, row):
        prev, prev2 = carry
        a1_l, a0_l, b_l, start_l, special_l = row
        cur = (a1_l * x - a0_l) * prev - b_l * prev2
        cur = jnp.where(start_l, init, cur)
        cur = jnp.where(special_l, jnp.broadcast_to(x, cur.shape), cur)
        return (cur, prev), cur

    _, out = jax.lax.scan(step, (zero, zero), rows)

    # treams' exact special cases after reducing Re(theta) to [0, 2 pi)
    # (_wignerd.pyx:163-179): d(0) = delta_mk, d(pi) = (-1)^(l+k) delta_{k,-m}
    red = jnp.mod(jnp.real(theta), 2 * np.pi)
    red = jax.lax.complex(red, jnp.imag(theta)) if jnp.iscomplexobj(theta) else red
    at0, atpi = red == 0, jnp.abs(red - np.pi) < 1e-16
    if not elementwise:
        at0, atpi = at0[..., None, None], atpi[..., None, None]
    l = np.arange(lmax + 1).reshape((-1,) + (1,) * mi.ndim)  # noqa: E741
    m, k = mi - lmax, ki - lmax
    inside = (np.abs(m) <= l) & (np.abs(k) <= l)
    d0 = np.where(inside & (m == k), 1.0, 0.0)
    dpi = np.where(inside & (k == -m), 1.0 - 2.0 * ((l + k) % 2), 0.0)
    if not elementwise:  # l axis first, then theta's axes, then (m, k)
        d0 = d0.reshape((lmax + 1,) + (1,) * theta.ndim + mi.shape)
        dpi = dpi.reshape(d0.shape)
    out = jnp.where(at0, jnp.asarray(d0, out.dtype), out)
    return jnp.where(atpi, jnp.asarray(dpi, out.dtype), out)


def _table(lmax, theta):
    """Full table ``(*theta.shape, lmax + 1, 2 lmax + 1, 2 lmax + 1)``."""
    n = 2 * lmax + 1
    mi, ki = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    return jnp.moveaxis(_recur(lmax, theta, mi, ki, False), 0, -3)


def _prepare(theta):
    theta = jnp.asarray(theta)
    return theta.astype(jnp.result_type(theta.dtype, float))


def wignersmalld_table(lmax: int, theta: ArrayLike) -> jnp.ndarray:
    """Wigner small-d ``d^l_{mk}(theta)`` for all ``l <= lmax``, ``|m|, |k| <= l``.

    Order-table version (ADR-002) of ``treams.special.wignersmalld``
    (``treams/special/_wignerd.pyx:132-214``); method in the module docstring.

    Args:
        lmax: Largest degree, a static non-negative int.
        theta: Real or complex angle, any shape (for example a leading ``K`` axis).

    Returns:
        Array of shape ``(*theta.shape, lmax + 1, 2 lmax + 1, 2 lmax + 1)``;
        ``[..., l, m + lmax, k + lmax]`` holds ``d^l_{mk}``, 0 where ``|m| > l`` or
        ``|k| > l``. Real for real ``theta``.
    """
    lmax = check_order(lmax, "lmax")
    return _table(lmax, _prepare(theta))


def wignerd_table(
    lmax: int, phi: ArrayLike, theta: ArrayLike, psi: ArrayLike
) -> jnp.ndarray:
    """Wigner D ``D^l_{mk}(phi, theta, psi)`` for all ``l <= lmax``, ``|m|, |k| <= l``.

    ``D^l_{mk} = e^{-i m phi} d^l_{mk}(theta) e^{-i k psi}``.

    Order-table version of ``treams.special.wignerd``
    (``treams/special/_wignerd.pyx:217-248``).

    Args:
        lmax: Largest degree, a static non-negative int.
        phi: Real angle. Broadcasts with ``theta`` and ``psi``.
        theta: Real or complex angle.
        psi: Real angle.

    Returns:
        Complex array of shape ``(*broadcast.shape, lmax + 1, 2 lmax + 1, 2 lmax + 1)``
        indexed like :func:`wignersmalld_table`.
    """
    lmax = check_order(lmax, "lmax")
    phi, theta, psi = jnp.broadcast_arrays(
        _prepare(phi), _prepare(theta), _prepare(psi)
    )
    d = _table(lmax, theta)
    m = np.arange(-lmax, lmax + 1)
    em = jnp.exp(-1j * m * phi[..., None])[..., None, :, None]
    ek = jnp.exp(-1j * m * psi[..., None])[..., None, None, :]
    return em * d * ek


def _static_lmk(l, m, k):  # noqa: E741
    arrs = []
    for name, v in (("l", l), ("m", m), ("k", k)):
        if isinstance(v, jax.core.Tracer):
            raise TypeError(
                f"{name} must be static (a Python int or NumPy integer array); for "
                "traced indices gather from wignersmalld_table"
            )
        a = np.asarray(v)
        if a.dtype.kind == "f" and np.all(a == np.round(a)):
            a = a.astype(np.int64)
        if a.dtype.kind not in "iu":
            raise ValueError(f"{name} must be integers, got {v!r}")
        arrs.append(a.astype(np.int64))
    if np.any(arrs[0] < 0):
        raise ValueError(f"{l} is not non-negative")
    return arrs


def wignersmalld(l: ArrayLike, m: ArrayLike, k: ArrayLike, theta: ArrayLike):  # noqa: E741
    """Wigner small-d ``d^l_{mk}(theta)``, elementwise (treams API).

    Port of ``treams.special.wignersmalld`` (``treams/special/_wignerd.pyx:132``).
    Gathers from :func:`wignersmalld_table` up to ``max(l)``.

    Args:
        l: Static non-negative integer degree(s).
        m: Static integer order(s); 0 where ``|m| > l``.
        k: Static integer order(s); 0 where ``|k| > l``.
        theta: Real or complex angle.

    Returns:
        Array with the broadcast shape of all arguments.

    Raises:
        ValueError: If ``l < 0`` or an index is not an integer (treams raises too).
        TypeError: If an index is traced.
    """
    l, m, k = _static_lmk(l, m, k)  # noqa: E741
    theta = _prepare(theta)
    shape = np.broadcast_shapes(l.shape, m.shape, k.shape, theta.shape)
    lmax = int(l.max()) if l.size else 0
    lb, mb, kb = (np.broadcast_to(a, shape) for a in (l, m, k))
    inside = (np.abs(mb) <= lb) & (np.abs(kb) <= lb)
    mi = np.where(inside, mb + lmax, lmax)
    ki = np.where(inside, kb + lmax, lmax)
    out = _recur(lmax, jnp.broadcast_to(theta, shape), mi, ki, True)
    g = jnp.take_along_axis(out, jnp.asarray(np.where(inside, lb, 0))[None], 0)[0]
    return jnp.where(jnp.asarray(inside), g, jnp.zeros((), g.dtype))


def wignerd(
    l: ArrayLike,  # noqa: E741
    m: ArrayLike,
    k: ArrayLike,
    phi: ArrayLike,
    theta: ArrayLike,
    psi: ArrayLike,
) -> jnp.ndarray:
    """Wigner D ``D^l_{mk}(phi, theta, psi)``, elementwise (treams API).

    Port of ``treams.special.wignerd`` (``treams/special/_wignerd.pyx:217``):
    ``e^{-i m phi} d^l_{mk}(theta) e^{-i k psi}``.

    Args:
        l: Static non-negative integer degree(s).
        m: Static integer order(s).
        k: Static integer order(s).
        phi: Real angle.
        theta: Real or complex angle.
        psi: Real angle.

    Returns:
        Complex array with the broadcast shape of all arguments.

    Raises:
        ValueError: If ``l < 0`` or an index is not an integer.
        TypeError: If an index is traced.
    """
    l, m, k = _static_lmk(l, m, k)  # noqa: E741
    d = wignersmalld(l, m, k, theta)
    phi = _prepare(phi)
    psi = _prepare(psi)
    return jnp.exp(-1j * (m * phi + k * psi)) * d
