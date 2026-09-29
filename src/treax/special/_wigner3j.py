"""Wigner 3j symbols (issue #25 [2.8]).

Port of ``treams/special/_wigner3j.pyx``. 3j symbols depend only on integers, so they
are **static** (docs/ARCHITECTURE.md): everything here runs on the host in NumPy and
returns NumPy arrays (``wigner3j`` returns a JAX array for API compatibility, but its
arguments must be host integers).

For fixed ``(j1, j2, m1, m2)`` (``m3 = -m1 - m2``), the symbols ``x(j3)`` for all
``j3 = j3min .. j3max`` (``j3min = max(|j1 - j2|, |m1 + m2|)``, ``j3max = j1 + j2``)
satisfy the three-term recurrence of Y.-L. Xu, J. Comput. Phys. 139, 137-165 (1998),
eq. (6), which treams uses (_wigner3j.pyx:9-37):

    j3 C(j3 + 1) x(j3 + 1) + D(j3) x(j3) + (j3 + 1) C(j3) x(j3 - 1) = 0.

treams recurs forward from ``j3min`` below the crossover
``(j1 + j2 - |j1 - j2|) // 4 + |j1 - j2|`` and backward from ``j3max`` above it,
each started from a closed-form value. For large ``j`` either direction can run into a
classically forbidden region where the symbols decay exponentially and the
recursion is unstable, and treams then returns values that are wrong by up to
``1e-6`` absolute (D22). treax uses the two-sided scheme of Schulten and Gordon
(J. Math. Phys. 16, 1961 (1975)) instead:

* forward from ``x(j3min) = 1`` until ``|x|`` stops growing (the first maximum, which
  lies in the classically allowed region, where both directions are stable);
* backward from ``x(j3max) = 1`` down to that point ``jm``;
* scale the forward part to agree with the backward part at ``jm``, normalise with
  ``sum_j3 (2 j3 + 1) x(j3)^2 = 1`` (DLMF 34.3.18) and fix the sign with
  ``sign x(j3max) = (-1)^(j1 - j2 - m3)`` (DLMF 34.3.1 with Xu eq. (15)).

Each recursion is stable in the direction of growth, so the result is accurate to
about ``1e-16`` absolute (the symbols are bounded by 1), and to ``1e-12`` relative
down to ``|x| ~ 1e-60``; deeper in the decaying tails the rescaling (``_BIG``) pushes
values into the subnormal range and only the absolute accuracy remains. One pass
gives the whole ``j3`` range, and all ``(m1, m2)`` of a
``(j1, j2)`` pair are recurred together as NumPy vectors.

Unphysical combinations (``|m_i| > j_i``, ``m1 + m2 + m3 != 0``, triangle violated)
give 0, like treams; negative ``j`` raises ``ValueError``, like treams
(_wigner3j.pyx:210-212).
"""

from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

__all__ = [
    "Wigner3jCOO",
    "wigner3j",
    "wigner3j_j3",
    "wigner3j_sparse",
    "wigner3j_table",
]

#: rescale a recursion when a value exceeds this (the rows are normalised at the end)
_BIG = 1e100


def _coeffc(j1, j2, j3, m3):
    """C of Xu eq. (7) (_wigner3j.pyx:9-23); float, broadcasts."""
    j3 = np.asarray(j3, dtype=float)
    return np.sqrt(
        (j3 * j3 - (j1 - j2) ** 2)
        * ((j1 + j2 + 1) ** 2 - j3 * j3)
        * (j3 * j3 - np.asarray(m3, dtype=float) ** 2)
    )


def _coeffd(j1, j2, j3, m1, m2, m3):
    """D of Xu eq. (7) (_wigner3j.pyx:26-37); float, broadcasts."""
    return (2 * j3 + 1.0) * (
        j3 * (j3 + 1.0) * (m2 - m1) + j2 * (j2 + 1.0) * m3 - j1 * (j1 + 1.0) * m3
    )


def _rows(j1: int, j2: int, m1: np.ndarray, m2: np.ndarray) -> np.ndarray:
    """Symbols for ``j3 = 0 .. j1 + j2``, shape ``(m1.size, j1 + j2 + 1)``.

    ``m1``, ``m2`` are 1-d integer arrays with ``|m1| <= j1``, ``|m2| <= j2``. Entries
    with ``j3 < j3min`` are 0. Two-sided recursion, see the module docstring.
    """
    m1 = np.asarray(m1, dtype=np.int64)
    m2 = np.asarray(m2, dtype=np.int64)
    m3 = -(m1 + m2)
    n = m1.size
    jmax = j1 + j2
    j3min = np.maximum(abs(j1 - j2), np.abs(m3))
    rows = np.arange(n)

    with np.errstate(divide="ignore", invalid="ignore"):
        # forward from x(j3min) = 1 up to the first maximum of |x| (jm)
        fwd = np.zeros((n, jmax + 1))
        jm = np.full(n, jmax)
        active = np.ones(n, dtype=bool)
        prev2 = np.zeros(n)
        prev = np.zeros(n)
        for j3 in range(jmax + 1):
            if j3 == 1:
                # j3min == 0 (j1 == j2, m3 == 0) needs its own step: (j3 - 1) = 0
                # (_wigner3j.pyx:117-121)
                gen = -prev * (m2 - m1) / _coeffc(j1, j2, 1, m3)
            else:
                num = -_coeffd(j1, j2, j3 - 1, m1, m2, m3) * prev
                num = num - j3 * _coeffc(j1, j2, j3 - 1, m3) * prev2
                gen = num / ((j3 - 1) * _coeffc(j1, j2, j3, m3))
            cur = np.where(j3 == j3min, 1.0, np.where(j3 > j3min, gen, 0.0))
            stop = active & (j3 > j3min) & (np.abs(cur) < np.abs(prev))
            jm = np.where(stop, j3 - 1, jm)
            active &= ~stop
            cur = np.where(active, cur, 0.0)
            scale = np.where(np.abs(cur) > _BIG, 1 / _BIG, 1.0)
            fwd[:, :j3] *= scale[:, None]
            prev = prev * scale
            fwd[:, j3] = cur * scale
            prev2, prev = prev, fwd[:, j3]
            if not active.any():
                break

        # backward from x(jmax) = 1 down to jm
        bwd = np.zeros((n, jmax + 1))
        nxt2 = np.zeros(n)
        nxt = np.zeros(n)
        for j3 in range(jmax, -1, -1):
            if j3 == jmax:
                cur = np.ones(n)
            else:
                num = -_coeffd(j1, j2, j3 + 1, m1, m2, m3) * nxt
                num = num - (j3 + 1) * _coeffc(j1, j2, j3 + 2, m3) * nxt2
                cur = num / ((j3 + 2) * _coeffc(j1, j2, j3 + 1, m3))
            cur = np.where(j3 >= jm, cur, 0.0)
            scale = np.where(np.abs(cur) > _BIG, 1 / _BIG, 1.0)
            bwd[:, j3 + 1 :] *= scale[:, None]
            nxt = nxt * scale
            bwd[:, j3] = cur * scale
            nxt2, nxt = nxt, bwd[:, j3]
            if j3 <= jm.min():
                break

    ratio = bwd[rows, jm] / fwd[rows, jm]
    j3s = np.arange(jmax + 1)
    x = np.where(j3s < jm[:, None], fwd * ratio[:, None], bwd)
    x = np.where(j3s >= j3min[:, None], x, 0.0)
    norm = np.sqrt(np.sum((2 * j3s + 1.0) * x * x, axis=-1))
    sign = 1.0 - 2.0 * ((j1 - j2 - m3) % 2)
    return x * (sign * np.sign(x[:, -1]) / norm)[:, None]


def _check_j(*js):
    for j in js:
        if np.any(np.asarray(j) < 0):
            raise ValueError("j values must be non-negative")


@lru_cache(maxsize=1024)
def _block(j1: int, j2: int) -> np.ndarray:
    """All symbols of a ``(j1, j2)`` pair: ``[m1 + j1, m2 + j2, j3]``, read-only."""
    m1, m2 = np.meshgrid(np.arange(-j1, j1 + 1), np.arange(-j2, j2 + 1), indexing="ij")
    out = _rows(j1, j2, m1.ravel(), m2.ravel()).reshape(2 * j1 + 1, 2 * j2 + 1, -1)
    out.setflags(write=False)
    return out


def wigner3j_j3(j1: int, j2: int, m1: int, m2: int) -> tuple[np.ndarray, np.ndarray]:
    """All non-trivial ``j3`` for fixed ``(j1, j2, m1, m2)``, ``m3 = -m1 - m2``.

    One pass of Xu's recursion (treams' forward/backward split, module docstring).

    Args:
        j1: Non-negative integer.
        j2: Non-negative integer.
        m1: Integer.
        m2: Integer.

    Returns:
        ``(j3, values)``: host arrays for ``j3 = max(|j1 - j2|, |m1 + m2|) .. j1 + j2``.
        Both are empty if ``|m1| > j1`` or ``|m2| > j2``.

    Raises:
        ValueError: If ``j1`` or ``j2`` is negative.
    """
    j1, j2, m1, m2 = (int(x) for x in (j1, j2, m1, m2))
    _check_j(j1, j2)
    if abs(m1) > j1 or abs(m2) > j2:
        return np.zeros(0, dtype=np.int64), np.zeros(0)
    j3min = max(abs(j1 - j2), abs(m1 + m2))
    row = _rows(j1, j2, np.array([m1]), np.array([m2]))[0]
    return np.arange(j3min, j1 + j2 + 1), row[j3min:]


def _static_ints(x, name):
    if isinstance(x, jax.core.Tracer):
        raise TypeError(
            f"{name} must be static (host integers): 3j symbols are precomputed on the "
            "host (wigner3j_table / wigner3j_sparse)"
        )
    a = np.asarray(x)
    if a.dtype.kind == "f" and np.all(a == np.round(a)):
        a = a.astype(np.int64)
    if a.dtype.kind not in "iub":
        raise ValueError(f"{name} must be integers, got {x!r}")
    return a.astype(np.int64)


def wigner3j(
    j1: ArrayLike,
    j2: ArrayLike,
    j3: ArrayLike,
    m1: ArrayLike,
    m2: ArrayLike,
    m3: ArrayLike,
) -> jnp.ndarray:
    """Wigner 3j symbol ``(j1 j2 j3; m1 m2 m3)``, elementwise.

    Port of ``treams.special.wigner3j`` (_wigner3j.pyx:196-231), elementwise with
    broadcasting like the treams ufunc. The arguments are static host integers; the
    values come from :func:`wigner3j_j3`-style rows, computed per ``(j1, j2)`` pair.

    Args:
        j1: Non-negative integer(s); all arguments broadcast.
        j2: Non-negative integer(s).
        j3: Non-negative integer(s).
        m1: Integer(s).
        m2: Integer(s).
        m3: Integer(s).

    Returns:
        JAX float64 array with the broadcast shape of the arguments; 0 for unphysical
        combinations (triangle rule, ``|m_i| > j_i``, ``m1 + m2 + m3 != 0``).

    Raises:
        ValueError: If a ``j`` is negative or an argument is not an integer.
        TypeError: If an argument is a traced JAX value.
    """
    names = ("j1", "j2", "j3", "m1", "m2", "m3")
    vals = (j1, j2, j3, m1, m2, m3)
    args = [_static_ints(a, n) for a, n in zip(vals, names, strict=True)]
    _check_j(*args[:3])
    shape = np.broadcast_shapes(*(a.shape for a in args))
    j1, j2, j3, m1, m2, m3 = (np.broadcast_to(a, shape).ravel() for a in args)
    out = np.zeros(j1.size)
    ok = (
        (np.abs(j1 - j2) <= j3)
        & (j3 <= j1 + j2)
        & (np.abs(m1) <= j1)
        & (np.abs(m2) <= j2)
        & (np.abs(m3) <= j3)
        & (m1 + m2 + m3 == 0)
    )
    if ok.any():
        a1, a2, a3, b1, b2 = (x[ok] for x in (j1, j2, j3, m1, m2))
        vals = np.zeros(a1.size)
        for p1, p2 in np.unique(np.stack([a1, a2], axis=-1), axis=0):
            sel = (a1 == p1) & (a2 == p2)
            rows = _rows(int(p1), int(p2), b1[sel], b2[sel])
            vals[sel] = rows[np.arange(rows.shape[0]), a3[sel]]
        out[ok] = vals
    out = out.reshape(shape)
    return jnp.asarray(out)


class Wigner3jCOO(NamedTuple):
    """Non-zero 3j symbols in coordinate form (host arrays, ``m3 = -m1 - m2``)."""

    j1: np.ndarray
    j2: np.ndarray
    j3: np.ndarray
    m1: np.ndarray
    m2: np.ndarray
    value: np.ndarray


def _check_lmax(lmax, name="lmax"):
    if isinstance(lmax, bool) or not isinstance(lmax, int | np.integer) or lmax < 0:
        raise ValueError(f"{name} must be a non-negative int, got {lmax!r}")
    return int(lmax)


@lru_cache(maxsize=16)
def wigner3j_table(lmax: int) -> np.ndarray:
    """Dense table of all 3j symbols with ``j1, j2 <= lmax`` (static, host).

    Args:
        lmax: Largest ``j1`` and ``j2``, a non-negative int.

    Returns:
        Read-only float64 array ``T`` of shape
        ``(lmax + 1, lmax + 1, 2 lmax + 1, 2 lmax + 1, 2 lmax + 1)`` with
        ``T[j1, j2, j3, m1 + lmax, m2 + lmax]`` the symbol with ``m3 = -m1 - m2``
        (``j3 = 0 .. 2 lmax``). Entries that violate a selection rule are 0.
        Its size grows like ``32 lmax^5`` (60 MB at ``lmax = 15``); for larger
        ``lmax`` use :func:`wigner3j_sparse`.
    """
    lmax = _check_lmax(lmax)
    n = 2 * lmax + 1
    out = np.zeros((lmax + 1, lmax + 1, n, n, n))
    for j1 in range(lmax + 1):
        for j2 in range(lmax + 1):
            b = _block(j1, j2)  # [m1 + j1, m2 + j2, j3]
            s1 = slice(lmax - j1, lmax + j1 + 1)
            s2 = slice(lmax - j2, lmax + j2 + 1)
            out[j1, j2, : j1 + j2 + 1, s1, s2] = np.moveaxis(b, -1, 0)
    out.setflags(write=False)
    return out


@lru_cache(maxsize=16)
def wigner3j_sparse(lmax: int) -> Wigner3jCOO:
    """All non-zero 3j symbols with ``j1, j2 <= lmax`` as COO arrays (static, host).

    Args:
        lmax: Largest ``j1`` and ``j2``, a non-negative int.

    Returns:
        :class:`Wigner3jCOO` with read-only int64 index arrays and float64 values,
        sorted by ``(j1, j2, m1, m2, j3)``. Only entries with a non-zero computed
        value are listed. Symbols forbidden by a selection rule are exactly 0 and
        dropped; accidental zeros (for example ``j1 + j2 + j3`` odd with all
        ``m = 0``) may come out as rounding-level values (``~1e-17``) and be kept.
    """
    lmax = _check_lmax(lmax)
    parts = []
    for j1 in range(lmax + 1):
        for j2 in range(lmax + 1):
            b = _block(j1, j2)
            i1, i2, i3 = np.nonzero(b)
            parts.append(
                np.stack(
                    [
                        np.full(i1.size, j1),
                        np.full(i1.size, j2),
                        i3,
                        i1 - j1,
                        i2 - j2,
                    ]
                ).astype(np.float64)
            )
            parts[-1] = np.vstack([parts[-1], b[i1, i2, i3]])
    cat = np.concatenate(parts, axis=1)
    fields = [cat[i].astype(np.int64) for i in range(5)] + [cat[5]]
    for f in fields:
        f.setflags(write=False)
    return Wigner3jCOO(*fields)
