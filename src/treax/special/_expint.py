"""Exponential integral ``E1`` for real and complex arguments (issue #20, [2.3]).

treams does not implement ``E1`` itself: ``incgamma(0, z)`` calls scipy's
``cython_special.exp1`` (``treams/special/_integrals.pyx:45``), which is the Fortran
``specfun`` routine ``E1Z`` (complex) or ``E1XB`` (real). treax evaluates it in pure JAX
with three fixed-cost expansions, selected elementwise with ``jnp.where`` (ADR-002: no
per-element loops, no callbacks):

* **Power series** (DLMF 6.6.2) ``E1(z) = -gamma - log z - sum_k (-z)^k / (k k!)``
  for ``|z| <= 2``, and near the negative real axis (``|z| + Re z <= 4``) up to
  ``|z| < 40``. In that wedge the terms barely cancel (the loss is about
  ``exp(|z| + Re z)``). Horner form with 100 terms.
* **Continued fraction** (DLMF 6.9.1, even contraction)
  ``E1(z) = exp(-z) / (z + 1 - 1 / (z + 3 - 4 / (z + 5 - ...)))`` elsewhere for
  ``|z| < 40``. Evaluated backwards from a fixed depth of 48 (the depth the worst
  point of the region, ``|z| = 2`` near ``arg z = 0.45``, needs for 1e-15).
* **Asymptotic expansion** (DLMF 6.12.1) ``E1(z) ~ exp(-z) / z sum_k (-1)^k k! / z^k``
  for ``|z| >= 40``, 30 terms (remainder below 3e-16). Near the negative real axis
  the Stokes jump (``2 pi i``) is ``exp(-|z|) |z|`` smaller than the value, below
  1e-15 relative for ``|z| >= 40``.

Accuracy against mpmath (40 digits) on 12650 points with ``|z|`` in ``[1e-3, 80]``,
all quadrants and down to ``1e-10`` from the cut: max relative error 1.2e-14, 99 %
below 2.5e-15. scipy's ``E1Z`` uses the series up to ``|z| = 5`` and loses up to about
5e-13 there, so the comparison with treams is limited by treams (see
``docs/treams_discrepancies.md``, D12).

The branch cut is the negative real axis. The sign of a zero imaginary part selects the
side, like scipy: ``E1(-x + 0j) = -Ei(x) - i pi`` and ``E1(-x - 0j) = -Ei(x) + i pi``.
"""

import math

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

_EULER_GAMMA = 0.57721566490153286061

_R_SERIES = 2.0  # power series for |z| <= _R_SERIES
_C_SERIES = 4.0  # ... and where |z| + Re z <= _C_SERIES (near the negative real axis)
_R_ASYM = 40.0  # asymptotic expansion for |z| >= _R_ASYM
_N_SERIES = 100
_N_CF = 48
_N_ASYM = 30

# Horner coefficients, highest order first. Series: sum_{k=1}^N (-1)^k / (k k!) z^k
# (divided by z). Asymptotic: sum_{k=0}^N (-1)^k k! w^k with w = 1 / z.
_SERIES_COEFFS = tuple(
    (-1) ** k / (k * math.factorial(k)) for k in range(_N_SERIES, 0, -1)
)
_ASYM_COEFFS = tuple(
    float((-1) ** k * math.factorial(k)) for k in range(_N_ASYM, -1, -1)
)


# Fixed-length loops are partially unrolled: a full Python unroll (about 180 steps)
# compiles in about 7 s, a rolled loop runs 3x slower; unroll=16 compiles in 0.6 s and
# is the fastest variant on CPU (1.1e7 complex evaluations/s, docs/benchmarks/2.3.md).
_UNROLL = 16


def _horner(coeffs, x):
    c = jnp.asarray(coeffs, dtype=x.real.dtype)

    def step(i, acc):
        return acc * x + c[i]

    init = jnp.full_like(x, coeffs[0])
    return jax.lax.fori_loop(1, len(coeffs), step, init, unroll=_UNROLL)


def _e1_series(z):
    """Power series, DLMF 6.6.2. ``log`` carries the branch cut and the sign of 0j."""
    return -_EULER_GAMMA - jnp.log(z) - z * _horner(_SERIES_COEFFS, z)


def _e1_cf(z):
    """Continued fraction DLMF 6.9.1 (even part), evaluated backwards, fixed depth."""

    def step(i, t):
        k = (_N_CF - i).astype(z.real.dtype)  # k = N, N - 1, ..., 1
        return z + (2 * k - 1) - (k * k) / t

    t = jax.lax.fori_loop(0, _N_CF, step, z + (2 * _N_CF + 1), unroll=_UNROLL)
    return jnp.exp(-z) / t


def _e1_asym(z):
    """Asymptotic expansion, DLMF 6.12.1."""
    return jnp.exp(-z) / z * _horner(_ASYM_COEFFS, 1 / z)


def _exp1_complex(z):
    r = jnp.abs(z)
    x, y = jnp.real(z), jnp.imag(z)
    finite = jnp.isfinite(r)
    use_asym = r >= _R_ASYM
    use_series = ~use_asym & ((r <= _R_SERIES) | (r + x <= _C_SERIES)) & (r > 0)
    use_cf = finite & ~use_asym & ~use_series & (r > 0)
    use_asym = use_asym & finite

    # double where: every branch only sees arguments from its own region, so no
    # branch produces inf/NaN at the masked entries (ADR-004)
    one = jnp.ones((), z.dtype)
    series = _e1_series(jnp.where(use_series, z, one))
    cf = _e1_cf(jnp.where(use_cf, z, 4 * one))
    asym = _e1_asym(jnp.where(use_asym, z, 50 * one))
    # exactly on the cut the asymptotic series gives the principal value; add the
    # jump like scipy's E1Z (-i pi on the upper side, +i pi for -0j)
    on_cut = use_asym & (x < 0) & (y == 0)
    asym = asym - jnp.where(on_cut, 1j * jnp.copysign(jnp.pi, y), 0)
    # exp(-z) overflows for Re z < -709: treams returns NaN + NaN j there (D13)
    nan = jnp.asarray(complex(jnp.nan, jnp.nan), z.dtype)
    asym = jnp.where(use_asym & ~jnp.isfinite(asym), nan, asym)

    out = jnp.where(use_asym, asym, jnp.where(use_cf, cf, series))
    out = jnp.where(r == 0, jnp.asarray(jnp.inf, z.dtype), out)
    return jnp.where(finite, out, nan)


@jax.custom_jvp
def _exp1(z):
    if jnp.issubdtype(z.dtype, jnp.complexfloating):
        return _exp1_complex(z)
    cdtype = jnp.result_type(z.dtype, jnp.complex64)
    out = jnp.real(_exp1_complex(z.astype(cdtype)))
    # scipy's real exp1: NaN for x < 0 (it has no real value), 0 at +inf
    out = jnp.where(z < 0, jnp.nan, out)
    return jnp.where(z == jnp.inf, jnp.zeros((), z.dtype), out)


@_exp1.defjvp
def _exp1_jvp(primals, tangents):
    (z,), (dz,) = primals, tangents
    # dE1/dz = -exp(-z) / z (DLMF 6.2.1); z = 0 is a genuine pole
    return _exp1(z), -jnp.exp(-z) / z * dz


def exp1(z: ArrayLike) -> jnp.ndarray:
    """Exponential integral ``E1(z) = int_z^inf exp(-t) / t dt``, elementwise.

    Replaces scipy's ``exp1``, which treams calls in ``incgamma`` for ``n = 0``
    (``treams/special/_integrals.pyx:45``). The value follows scipy, including the
    special cases:

    * The branch cut is the negative real axis. A zero imaginary part selects the
      side by its sign: ``exp1(-3 + 0j) = -Ei(3) - i pi``,
      ``exp1(complex(-3, -0.0)) = -Ei(3) + i pi``.
    * ``exp1(0) = inf`` (``inf + 0j`` for complex input): a genuine pole.
    * Real input: ``NaN`` for ``x < 0`` and ``0`` at ``+inf``. Complex input with a
      non-finite part gives ``NaN + NaN j``.
    * For ``Re z < -709`` the value overflows and treams returns ``NaN + NaN j``
      (scipy's ``exp1`` itself returns ``-inf + NaN j``); treax follows treams.

    Algorithm (module docstring): power series near the origin and the negative real
    axis, a continued fraction of fixed depth for ``|z| < 40``, the asymptotic
    expansion for ``|z| >= 40``. Max relative error against mpmath is 1.2e-14.

    The derivative is the analytic one, ``dE1/dz = -exp(-z) / z`` (``custom_jvp``).

    Args:
        z: Real or complex array. Integers are promoted to float.

    Returns:
        Array with the shape of ``z``: complex for complex input, else real.
    """
    z = jnp.asarray(z)
    z = z.astype(jnp.result_type(z.dtype, float))
    return _exp1(z)
