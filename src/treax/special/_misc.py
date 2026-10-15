"""Miscellaneous helpers (port of treams/special/_misc.pyx).

Issue #18 [2.1]. ``minusonepow`` and ``ipow`` port the integer helpers of
``_misc.pyx``; ``factorial_ratio_sqrt`` is the ``exp(0.5 * (lgamma(.) - lgamma(.)))``
normalisation used throughout ``_waves.pyx``; ``csqrt`` is C99 ``csqrt`` (which treams
calls through the fused ``sqrt`` for complex arguments) with its branch semantics.
``safe_where`` and ``safe_div`` implement the double-where policy of ADR-004.

treams declares these helpers ``cdef`` only (``_misc.pxd``), so they have no Python
API; the tests compare with the C library through NumPy/``math`` and mpmath, and with
``treams.special.sph_harm``, which uses ``lgamma``, ``csqrt`` and ``minusonepow``
(``_waves.pyx:40-75``).
"""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import gammaln
from jax.typing import ArrayLike


def minusonepow(l: ArrayLike) -> jnp.ndarray:  # noqa: E741
    """Compute ``(-1) ** l`` for integer ``l`` (also negative), elementwise.

    Port of ``treams.special._misc.minusonepow`` (_misc.pyx:71).

    Args:
        l: Integer array.

    Returns:
        Integer array with entries ``1`` or ``-1``.
    """
    l = jnp.asarray(l)  # noqa: E741
    return 1 - 2 * (l % 2)


def safe_where(
    cond: ArrayLike,
    f: Callable[..., jnp.ndarray],
    x: ArrayLike | tuple[ArrayLike, ...],
    fallback: ArrayLike,
    safe_x: ArrayLike | tuple[ArrayLike, ...] = 1.0,
) -> jnp.ndarray:
    """Evaluate ``where(cond, f(x), fallback)`` with finite gradients (double where).

    A plain ``jnp.where(cond, f(x), fallback)`` still differentiates ``f`` at the
    entries where ``cond`` is false. If ``f`` is singular there (``1 / x`` at 0,
    ``log`` at 0 ...), the cotangent ``0 * inf`` is NaN. Here ``f`` only ever sees
    ``safe_x`` at those entries, so the gradient there is the gradient of
    ``fallback`` (0 for a constant), never NaN (ADR-004).

    Args:
        cond: Boolean array, true where ``f(x)`` is valid. Broadcasts with ``x``.
        f: Elementwise function. Called once, with the same number of arguments as
            there are entries in ``x``.
        x: Argument of ``f``, or a tuple of arguments.
        fallback: Value where ``cond`` is false. Broadcasts with ``f(x)``.
        safe_x: Replacement argument(s) at the masked entries. Must be a point where
            ``f`` and its derivative are finite. A tuple if ``x`` is a tuple.

    Returns:
        Array with the broadcast shape of ``cond``, ``f(x)`` and ``fallback``.
    """
    xs = x if isinstance(x, tuple) else (x,)
    safe = safe_x if isinstance(safe_x, tuple) else (safe_x,) * len(xs)
    if len(safe) != len(xs):
        raise ValueError(f"got {len(xs)} arguments but {len(safe)} safe values")
    cond = jnp.asarray(cond)
    xs = tuple(
        jnp.where(cond, xi, jnp.asarray(si, dtype=jnp.result_type(xi)))
        for xi, si in zip(xs, safe, strict=True)
    )
    return jnp.where(cond, f(*xs), fallback)


def safe_div(a: ArrayLike, b: ArrayLike, fallback: ArrayLike = 0.0) -> jnp.ndarray:
    """Divide ``a / b``, returning ``fallback`` where ``b == 0``, with finite gradients.

    Use it only where the treams value at ``b == 0`` is a known limit (for example
    0 for a vanishing prefactor). Genuine poles keep ``inf``/``NaN`` like treams.

    Args:
        a: Numerator.
        b: Denominator (real or complex).
        fallback: Value where ``b == 0``.

    Returns:
        ``a / b`` where ``b != 0``, else ``fallback``, broadcast over all arguments.
    """
    a = jnp.asarray(a)
    b = jnp.asarray(b)
    nonzero = b != 0
    b_safe = jnp.where(nonzero, b, jnp.ones((), dtype=b.dtype))
    return jnp.where(nonzero, a / b_safe, fallback)


def ipow(base: ArrayLike, exponent: ArrayLike) -> jnp.ndarray:
    """Compute ``base ** exponent`` for integers with a non-negative exponent.

    Port of ``treams.special._misc.ipow`` (_misc.pyx:87-99), exponentiation by
    squaring. Integer overflow wraps around like C ``long`` (two's complement, int64
    with x64 enabled). Unlike ``jnp.power``, which returns garbage for negative integer
    exponents, a negative exponent is invalid input (ADR-004): a concrete one raises
    ``ValueError`` like treams, a traced one gives 0 (an integer result has no NaN).

    Args:
        base: Integer array.
        exponent: Integer array, ``>= 0``. Broadcasts with ``base``.

    Returns:
        Integer array with the broadcast shape and dtype of the arguments.

    Raises:
        ValueError: If ``exponent`` is concrete and has a negative entry.
    """
    if not isinstance(exponent, jax.core.Tracer) and np.any(np.asarray(exponent) < 0):
        raise ValueError("negative exponent")
    base = jnp.asarray(base)
    exponent = jnp.asarray(exponent)
    valid = exponent >= 0
    res = jnp.power(base, jnp.where(valid, exponent, 0))
    return jnp.where(valid, res, jnp.zeros((), res.dtype))


def factorial_ratio_sqrt(a: ArrayLike, b: ArrayLike) -> jnp.ndarray:
    """Compute ``sqrt(a! / b!)`` in log space, elementwise.

    This is the normalisation ``exp(0.5 * (lgamma(a + 1) - lgamma(b + 1)))`` of
    treams' spherical harmonics and vector waves, for example with ``a = l - m`` and
    ``b = l + m`` in ``csph_harm`` (_waves.pyx:72), ``vsh_*`` (_waves.pyx:168, 185)
    and ``_tl_vsw_helper`` (_waves.pyx:451). Like treams it goes through the
    log-gamma function, so it does not overflow for large orders; the relative error
    grows like ``eps * |lgamma(b + 1)|`` (about 1e-13 at order 200, as in treams).

    ``a`` and ``b`` may be non-integer (``a! = Gamma(a + 1)``). At the poles of the
    gamma function (negative integer ``a`` or ``b``) the result follows the libc
    formula: ``inf`` for a pole in ``a``, 0 for a pole in ``b``, NaN for both.

    Args:
        a: Numerator argument (integer or real array).
        b: Denominator argument, broadcasts with ``a``.

    Returns:
        Real array (float64 for integer input) with the broadcast shape.
    """
    dtype = jnp.result_type(a, b, 1.0)
    a = jnp.asarray(a, dtype)
    b = jnp.asarray(b, dtype)
    return jnp.exp(0.5 * (gammaln(a + 1) - gammaln(b + 1)))


@jax.custom_jvp
def _csqrt(z: jnp.ndarray) -> jnp.ndarray:
    x = jnp.real(z)
    y = jnp.imag(z)
    rdtype = x.dtype
    finfo = jnp.finfo(rdtype)
    zero = jnp.zeros((), rdtype)
    inf = jnp.array(jnp.inf, rdtype)
    ax = jnp.abs(x)
    ay = jnp.abs(y)
    m = jnp.maximum(ax, ay)

    # Rescale by an even power of two to avoid overflow in hypot(x, y) + |x| and
    # underflow (XLA flushes subnormals) in 0.5 * (hypot + |x|).
    shift = 2 * ((finfo.nmant + 3) // 2)
    big = m > finfo.max / 4
    small = m < finfo.tiny * 2.0**shift
    scale = jnp.where(big, 0.25, jnp.where(small, 2.0**shift, 1.0)).astype(rdtype)
    unscale = jnp.where(big, 2.0, jnp.where(small, 2.0 ** (-shift // 2), 1.0))
    unscale = unscale.astype(rdtype)
    xs = x * scale
    ys = y * scale
    d = jnp.hypot(xs, ys)
    # x > 0: t = sqrt((d + x) / 2) is the real part; x <= 0: t is |imag part|.
    # Both avoid the cancellation of d - |x|.
    t = jnp.sqrt(0.5 * (d + jnp.abs(xs)))
    t_safe = jnp.where(t == 0, jnp.ones((), rdtype), t)
    u = jnp.abs(0.5 * ys / t_safe)
    u = jnp.where(x == 0, t, u)  # exact symmetry on the imaginary axis
    pos = x > 0
    re = jnp.where(pos, t, u) * unscale
    im = jnp.copysign(jnp.where(pos, u, t) * unscale, y)

    # C99 Annex G special values (glibc csqrt), in increasing priority.
    nan = jnp.array(jnp.nan, rdtype)
    finite_y = jnp.isfinite(y)
    re = jnp.where(jnp.isnan(x) | jnp.isnan(y), nan, re)
    im = jnp.where(jnp.isnan(x) | jnp.isnan(y), nan, im)
    # x = +inf: (inf, +-0) for finite y, (inf, nan) for nan y
    re = jnp.where(x == inf, inf, re)
    im = jnp.where(x == inf, jnp.where(finite_y, jnp.copysign(zero, y), nan), im)
    # x = -inf: (+0, +-inf) for finite y, (nan, +-inf) for nan y
    re = jnp.where(x == -inf, jnp.where(finite_y, zero, nan), re)
    im = jnp.where(x == -inf, jnp.copysign(inf, y), im)
    # y = +-inf: (inf, +-inf) for any x, including nan
    re = jnp.where(jnp.isinf(y), inf, re)
    im = jnp.where(jnp.isinf(y), y, im)
    # z = 0: (+0, y)
    origin = (x == 0) & (y == 0)
    re = jnp.where(origin, zero, re)
    im = jnp.where(origin, y, im)
    return jax.lax.complex(re, im)


@_csqrt.defjvp
def _csqrt_jvp(primals, tangents):
    (z,) = primals
    (dz,) = tangents
    w = _csqrt(z)
    return w, dz / (2 * w)


def csqrt(z: ArrayLike) -> jnp.ndarray:
    """Principal complex square root with the branch semantics of C99 ``csqrt``.

    treams evaluates complex square roots with C ``csqrt`` (the fused ``sqrt`` of
    _misc.pyx:55-60, and directly in, for example, ``clpmv`` (_waves.pyx:43) and
    ``vcw_*`` (_waves.pyx:339)). The branch cut is the negative real axis and the
    sign of a zero imaginary part selects the side: ``csqrt(-4 + 0j) = 2j`` but
    ``csqrt(-4 - 0j) = -2j``. ``jnp.sqrt`` ignores the sign of the zero (it returns
    ``2j`` for both), so treax uses this function wherever treams calls ``csqrt``.
    The real part is always ``>= +0`` and ``csqrt(conj(z)) == conj(csqrt(z))``,
    including infinities and NaNs (C99 Annex G). The result agrees with glibc's
    ``csqrt`` to 2 ulp; subnormal inputs and outputs are flushed to zero by XLA.

    Real input is promoted to complex with a ``+0`` imaginary part, so
    ``csqrt(-4.0) = 2j``. For treams' real-typed ``sqrt`` (NaN for negative
    arguments) use ``jnp.sqrt``.

    The derivative is ``1 / (2 csqrt(z))`` (``custom_jvp``); it is infinite at 0.

    Args:
        z: Real or complex array.

    Returns:
        Complex array with the shape of ``z`` (complex128 for float64 input).
    """
    z = jnp.asarray(z)
    z = z.astype(jnp.result_type(z, 1j))
    return _csqrt(z)


def angled_cpow(
    base: ArrayLike, exponent: ArrayLike, branch_angle: float
) -> jnp.ndarray:
    """Power ``base ** exponent`` with the branch cut along ``arg = branch_angle``.

    Port of treaaams' ``angled_cpow`` (``special/_misc.pyx``): the branch contains the
    positive real axis, i.e. ``arg(base)`` is taken in ``(branch_angle - 2 pi,
    branch_angle]`` for ``branch_angle >= 0`` and in ``(branch_angle, branch_angle +
    2 pi]`` otherwise. So the principal power is multiplied by ``exp(-2 pi i
    exponent)`` where ``arg(base) > branch_angle >= 0`` and by ``exp(2 pi i
    exponent)`` where ``arg(base) <= branch_angle < 0``. ``branch_angle = -pi`` is the
    principal branch (up to ``base`` on the negative real axis with ``-0`` imaginary
    part, which is moved to the other sheet, as in treaaams), and ``-pi / 2`` puts the
    cut on the negative imaginary axis.

    Args:
        base: Complex array.
        exponent: Real exponent(s), broadcasting with ``base``.
        branch_angle: Static angle of the cut in ``[-pi, pi]``.

    Returns:
        Complex array of the broadcast shape.
    """
    base = jnp.asarray(base)
    base = base.astype(jnp.result_type(base, 1j))
    exponent = jnp.asarray(exponent)
    if branch_angle >= 0:
        beyond, sheet = jnp.angle(base) > branch_angle, -1
    else:
        beyond, sheet = jnp.angle(base) <= branch_angle, 1
    phase = jnp.where(beyond, jnp.exp(2j * jnp.pi * sheet * exponent), 1.0)
    # exp(n log z): log keeps the side of the cut given by the sign of a zero imag
    return jnp.exp(exponent * jnp.log(base)) * phase


def angled_sqrt(x: ArrayLike, branch_angle: float) -> jnp.ndarray:
    """Square root with its branch cut along ``arg = branch_angle``.

    Port of treaaams' fused ``angled_sqrt`` (``special/_misc.pyx``): real input gives
    the real square root (NaN for negative values), complex input
    :func:`angled_cpow` ``(x, 0.5, branch_angle)``, i.e. the principal root negated
    beyond the cut (``arg(x) > branch_angle`` for ``branch_angle >= 0``, ``arg(x) <=
    branch_angle`` otherwise).

    Args:
        x: Real or complex array.
        branch_angle: Static angle of the cut in ``[-pi, pi]``.

    Returns:
        Array of the shape and kind of ``x``.
    """
    x = jnp.asarray(x)
    if not jnp.issubdtype(x.dtype, jnp.complexfloating):
        return jnp.sqrt(x)
    phase = jnp.angle(x)
    beyond = phase > branch_angle if branch_angle >= 0 else phase <= branch_angle
    root = csqrt(x)
    return jnp.where(beyond, -root, root)
