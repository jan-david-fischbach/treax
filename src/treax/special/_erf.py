r"""Complex complementary error function and Faddeeva function (issue #19, E2.2).

treams calls scipy's complex ``erfc`` (Steven G. Johnson's Faddeeva package) from
``special/_integrals.pyx:49`` (``incgamma`` of half-integer order) and
``special/_integrals.pyx:101-137`` (Kambe integrals of order -1 and -3).
``jax.scipy.special.erfc`` is real only, so the Faddeeva function

.. math::

    w(z) = e^{-z^2} \operatorname{erfc}(-iz)

is implemented here in pure JAX, without data-dependent control flow. All regions are
evaluated for every element and one result is selected (branch free, suitable for
``jit``, ``vmap`` and GPUs). Every region sees a safe argument, so no NaN appears in
masked branches (ADR-004).

Algorithm, for ``v`` in the closed upper half-plane (the lower half-plane and
``erfc`` follow from symmetries):

* ``|v| >= 8``: Laplace continued fraction ``w = i/sqrt(pi) / (v - (1/2)/(v - 1/(v -
  ...)))`` with 12 levels.
* ``|v| < 1e-3``: Maclaurin series (8 terms).
* ``|v| < 8``, ``Im v >= 0.05``: Weideman's rational approximation with N = 40 terms
  (J. A. C. Weideman, SIAM J. Numer. Anal. 31, 1497 (1994)).
* ``|v| < 8``, ``Im v < 0.05``: ``w(v) = exp(-v^2) + (2i/sqrt(pi)) F(v)`` with the
  Dawson function ``F`` from a Taylor series in ``Im v`` about the real axis
  (derivatives up to order 9 from ``F' = 1 - 2xF``). ``F(x)`` itself comes from
  the imaginary part of the Weideman approximation on the real axis, which is accurate.

Weideman alone is accurate to about 1e-15 relative to ``|w|``. But ``Re w`` near the
real axis is exponentially small (``Re w(x) = exp(-x^2)``) and would lose all digits
there. The Taylor region and the explicit ``exp(-v^2)`` term in the continued-fraction
region (for ``Im v < |Re v| / 2``) keep the real and imaginary parts separately
accurate. ``exp(-z^2)`` uses error-free products (Dekker), so the phase ``2xy`` stays
exact for large ``|z|`` near the diagonals. There scipy loses up to about 1e-10.

Measured against mpmath (see ``tests/unit/test_special_erf.py``): relative error below
1e-13 for ``|z|`` in ``[1e-8, 1e3]`` in all quadrants, except near the zeros of
``erfc`` and ``w``, where only an absolute bound holds.
"""

from math import gamma

import jax
import jax.numpy as jnp
import jax.scipy.special as jsp
import numpy as np
from jax.typing import ArrayLike

_SQRT_PI = float(np.sqrt(np.pi))
_TWO_OVER_SQRT_PI = float(2 / np.sqrt(np.pi))

#: Radius beyond which the continued fraction is used.
_R_CF = 8.0
#: Levels of the continued fraction (converged to 1e-16 for |v| >= 8).
_N_CF = 12
#: Height of the strip above the real axis that uses the Taylor series.
_Y_TAYLOR = 0.05
#: Highest derivative of the Dawson function in the Taylor series.
_K_TAYLOR = 9
#: Radius below which the Maclaurin series is used, and its number of terms.
_R_SMALL = 1e-3
_N_SMALL = 8
#: Veltkamp splitting constant 2**27 + 1 for error-free products.
_SPLIT = 134217729.0
#: Above this magnitude the splitting would overflow; the products are not exact.
_SPLIT_MAX = 1e290


def _weideman_coefficients(n: int) -> tuple[float, tuple[float, ...]]:
    """Return ``L`` and the polynomial coefficients of Weideman's approximation.

    Weideman (1994), eq. (38) and the MATLAB code in its appendix; highest power first.
    Computed once on the host.
    """
    m = 2 * n
    k = np.arange(-m + 1, m)
    ell = np.sqrt(n / np.sqrt(2))
    t = ell * np.tan(k * np.pi / m / 2)
    f = np.concatenate([[0.0], np.exp(-(t**2)) * (ell**2 + t**2)])
    a = np.real(np.fft.fft(np.fft.fftshift(f))) / (2 * m)
    return float(ell), tuple(float(c) for c in np.flipud(a[1 : n + 1]))


_L, _A = _weideman_coefficients(40)


def _two_prod(a, b):
    """Error-free product ``a * b = p + e`` (Dekker; no FMA in XLA)."""
    p = a * b

    def split(v):
        v = jnp.where(jnp.abs(v) < _SPLIT_MAX, v, 0.0)
        c = _SPLIT * v
        hi = c - (c - v)
        return hi, v - hi

    ah, al = split(a)
    bh, bl = split(b)
    e = ((ah * bh - p) + ah * bl + al * bh) + al * bl
    exact = (jnp.abs(a) < _SPLIT_MAX) & (jnp.abs(b) < _SPLIT_MAX) & jnp.isfinite(p)
    return p, jnp.where(exact, e, 0.0)


def _mul0(a, b):
    """``a * b`` with exact zeros as strong zeros (``0 * inf = 0``, not NaN).

    The zero parts on the axes are exact (for example ``Im exp(-x**2) = 0``), so they
    must not turn an overflowing factor into NaN.
    """
    return jnp.where((a == 0) | (b == 0), jnp.zeros_like(a * b), a * b)


def _cmul(a, b):
    """Complex product that keeps exact zero parts (see ``_mul0``)."""
    ar, ai, br, bi = jnp.real(a), jnp.imag(a), jnp.real(b), jnp.imag(b)
    return jax.lax.complex(_mul0(ar, br) - _mul0(ai, bi), _mul0(ar, bi) + _mul0(ai, br))


def _two_sum(a, b):
    """Error-free sum ``a + b = s + e`` (Knuth)."""
    s = a + b
    bb = s - a
    e = (a - (s - bb)) + (b - bb)
    return s, jnp.where(jnp.isfinite(s), e, 0.0)


def _exp_mz2(x, y):
    """``exp(-z**2)`` for ``z = x + iy`` with exact exponent and phase.

    ``-z**2 = (y**2 - x**2) - 2ixy``. Both parts are formed from error-free products,
    so the result is accurate to a few ulp even when ``|z|`` is large and ``|x| ~ |y|``
    (large phase, modulus of order 1).
    """
    xx, exx = _two_prod(x, x)
    yy, eyy = _two_prod(y, y)
    re_hi, e_re = _two_sum(yy, -xx)
    re_lo = e_re + (eyy - exx)
    p, ep = _two_prod(2 * x, y)
    # the phase is 0 on the axes; this also avoids inf * 0 for infinite input
    on_axis = (x == 0) | (y == 0)
    p = jnp.where(on_axis, 0.0, p)
    ep = jnp.where(on_axis, 0.0, ep)
    mag = jnp.exp(re_hi) * (1 + re_lo)
    c, s = jnp.cos(p), jnp.sin(p)
    cos_p = c - s * ep
    sin_p = s + c * ep
    return jax.lax.complex(_mul0(mag, cos_p), -_mul0(mag, sin_p))


def _weideman(v):
    """Weideman's approximation of ``w(v)``, ``Im v >= 0`` (Weideman 1994, eq. 38)."""
    x, y = jnp.real(v), jnp.imag(v)
    iv = jax.lax.complex(-y, x)
    lmiv = _L - iv
    zz = (_L + iv) / lmiv
    p = jnp.zeros_like(v)
    for a in _A:
        p = p * zz + a
    return (2 * p / lmiv + 1 / _SQRT_PI) / lmiv


def _maclaurin(v):
    """``w(v) = sum_n (iv)^n / Gamma(n/2 + 1)`` for ``|v| < 1e-3`` (DLMF 7.6.3).

    Weideman loses relative accuracy of the tiny imaginary part for very small real
    ``v`` (``Im w(x) ~ 2x/sqrt(pi)``); eight terms are exact to 1e-19 here.
    """
    x, y = jnp.real(v), jnp.imag(v)
    u = jax.lax.complex(-y, x)
    out = jnp.zeros_like(v)
    for n in range(_N_SMALL - 1, -1, -1):
        out = out * u + float(1 / gamma(n / 2 + 1))
    return out


def _continued_fraction(v):
    """Laplace continued fraction for ``w(v)``, ``Im v >= 0``, ``|v| >= 8``."""
    t = v
    for k in range(_N_CF, 0, -1):
        t = v - (k / 2) / t
    return (1j / _SQRT_PI) / t


def _dawson_taylor(x, y, f0):
    """``(2i/sqrt(pi)) F(x + iy)`` from ``F(x) = f0`` by a Taylor series in ``y``.

    ``F`` is the Dawson function, real on the real axis, with
    ``F^(k+1) = -2x F^(k) - 2k F^(k-1)`` and ``F' = 1 - 2xF``. The odd orders give the
    real part and the even orders the imaginary part of ``(2i/sqrt(pi)) F``.
    """
    f_prev, f_k = f0, 1 - 2 * x * f0
    re = jnp.zeros_like(x)
    im = f0
    yk = y  # y**k / k!
    for k in range(1, _K_TAYLOR + 1):
        # (2i/sqrt(pi)) F^(k) (iy)^k / k!: i**(k+1) is real for odd k, imaginary
        # for even k
        if k % 2 == 1:
            re = re + (-1) ** ((k + 1) // 2) * f_k * yk
        else:
            im = im + (-1) ** (k // 2) * f_k * yk
        f_prev, f_k = f_k, -2 * x * f_k - 2 * k * f_prev
        yk = yk * y / (k + 1)
    return jax.lax.complex(_TWO_OVER_SQRT_PI * re, _TWO_OVER_SQRT_PI * im)


def _w_parts(v):
    """Split ``w(v) = [c] exp(-v**2) + g`` for ``Im v >= 0`` (``c`` is a bool mask).

    Returning the Gaussian part separately lets the callers combine it with their own
    ``exp(-z**2)`` exactly: for ``erfc`` the product ``exp(-z**2) exp(-v**2)`` is 1.
    """
    x, y = jnp.real(v), jnp.imag(v)
    absv = jnp.abs(v)
    use_cf = absv >= _R_CF
    use_small = absv < _R_SMALL
    use_taylor = ~use_cf & ~use_small & (y < _Y_TAYLOR)
    # one Weideman evaluation: on the real axis in the Taylor strip, else at v
    v_w = jnp.where(use_cf, jnp.zeros_like(v), v)
    v_w = jnp.where(use_taylor, jax.lax.complex(x, jnp.zeros_like(x)), v_w)
    _b = jax.lax.optimization_barrier
    w_w = _b(_weideman(v_w))
    g_taylor = _b(_dawson_taylor(x, y, jnp.imag(w_w) * (_SQRT_PI / 2)))
    g_cf = _b(_continued_fraction(jnp.where(use_cf, v, jnp.full_like(v, 1j * _R_CF))))
    # near the real axis the continued fraction is the Dawson part only
    cf_gauss = use_cf & (y < 0.5 * jnp.abs(x))
    g_small = _b(_maclaurin(jnp.where(use_small, v, jnp.zeros_like(v))))
    g = jnp.where(use_cf, g_cf, jnp.where(use_taylor, g_taylor, w_w))
    g = jnp.where(use_small, g_small, g)
    return use_taylor | cf_gauss, g


def _complex_dtype(z):
    z = jnp.asarray(z)
    # weak Python complex: float32 -> complex64, float64 and integers -> complex128
    return z.astype(jnp.result_type(z.dtype, complex))


@jax.custom_jvp
def _wofz(z):
    x, y = jnp.real(z), jnp.imag(z)
    lower = y < 0
    # w(-z) = 2 exp(-z^2) - w(z); the upper half-plane point is zu = -z
    zu = jnp.where(lower, -z, z)
    e = _exp_mz2(x, y)
    c, g = _w_parts(zu)
    # select instead of multiplying by c: exp(-z^2) may be inf where c is false
    out = jnp.where(lower, jnp.where(c, e, 2 * e) - g, jnp.where(c, e + g, g))
    # w(-conj z) = conj w(z): the imaginary axis maps to real values
    im = jnp.where(x == 0, jnp.copysign(jnp.zeros_like(x), x), jnp.imag(out))
    return jax.lax.complex(jnp.real(out), im)


@_wofz.defjvp
def _wofz_jvp(primals, tangents):
    (z,), (dz,) = primals, tangents
    w = _wofz(z)
    return w, (-2 * z * w + 2j / _SQRT_PI) * dz


@jax.custom_jvp
def _erfc_complex(z):
    x, y = jnp.real(z), jnp.imag(z)
    right = x >= 0
    # erfc(z) = exp(-z^2) w(iz) for Re z >= 0, and 2 - erfc(-z) otherwise.
    # v = +-iz lies in the closed upper half-plane; exp(-z^2) exp(-v^2) = 1.
    v = jnp.where(right, jax.lax.complex(-y, x), jax.lax.complex(y, -x))
    e = _exp_mz2(x, y)
    c, g = _w_parts(v)
    eg = _cmul(e, g)
    one = jnp.where(c, 1.0, 0.0)
    out = jnp.where(right, one + eg, (2 - one) - eg)
    # erfc(conj z) = conj erfc(z): real on the real axis, sign of zero from -y
    im = jnp.where(y == 0, jnp.copysign(jnp.zeros_like(y), -y), jnp.imag(out))
    return jax.lax.complex(jnp.real(out), im)


@_erfc_complex.defjvp
def _erfc_complex_jvp(primals, tangents):
    (z,), (dz,) = primals, tangents
    x, y = jnp.real(z), jnp.imag(z)
    return _erfc_complex(z), (-_TWO_OVER_SQRT_PI * _exp_mz2(x, y)) * dz


def erfc(z: ArrayLike) -> jnp.ndarray:
    """Complementary error function for real and complex arguments.

    Replaces scipy's ``erfc`` as called by treams in ``special/_integrals.pyx:49``
    (``incgamma(1/2, z) = sqrt(pi) erfc(sqrt(z))``) and
    ``special/_integrals.pyx:101-137`` (Kambe integrals). Real input gives a real
    result (``jax.scipy.special.erfc``), complex input a complex result from the
    Faddeeva function: ``erfc(z) = exp(-z^2) w(iz)`` for ``Re z >= 0`` and
    ``2 - erfc(-z)`` otherwise.

    ``erfc`` is entire, so there are no branch cuts. On the real axis the imaginary
    part is a zero with the sign of ``-Im z`` (``erfc(conj z) = conj erfc(z)``); on the
    imaginary axis the real part is exactly 1. The result overflows to ``inf`` where
    ``|erfc(z)|`` exceeds the float range (``Im(z)^2 - Re(z)^2 >~ 709``).

    The JVP is ``d/dz erfc(z) = -2/sqrt(pi) exp(-z^2)``.

    Args:
        z: Real or complex array. Broadcasts over all leading axes (for example a
            leading ``K`` axis).

    Returns:
        ``erfc(z)`` with the dtype of ``z`` (real or complex).
    """
    z = jnp.asarray(z)
    if not jnp.issubdtype(z.dtype, jnp.complexfloating):
        if not jnp.issubdtype(z.dtype, jnp.floating):
            z = z.astype(jnp.result_type(z.dtype, float))
        return jsp.erfc(z)
    return _erfc_complex(z)


def wofz(z: ArrayLike) -> jnp.ndarray:
    """Faddeeva function ``w(z) = exp(-z^2) erfc(-iz)``.

    Same as ``scipy.special.wofz`` (Johnson's Faddeeva package), which treams uses
    indirectly through ``erfc`` in ``special/_integrals.pyx``. Evaluated with
    Weideman's rational approximation, a continued fraction for ``|z| >= 8`` and a
    Taylor series near the real axis (see the module docstring). The lower half-plane
    uses ``w(z) = 2 exp(-z^2) - w(-z)``, which grows like ``exp(Im(z)^2)`` and
    overflows to ``inf`` for large ``|Im z|``, like scipy.

    On the real axis ``Re w(x) = exp(-x^2)`` is accurate to a few ulp. On the
    imaginary axis the result is real, with the sign of the zero imaginary part
    taken from ``Re z``.

    The JVP is ``w'(z) = -2 z w(z) + 2i/sqrt(pi)``. It loses about ``|z|^2`` ulp to
    cancellation for large ``|z|``.

    Args:
        z: Real or complex array. Broadcasts over all leading axes.

    Returns:
        Complex array ``w(z)`` (complex128 for float64 or complex128 input).
    """
    return _wofz(_complex_dtype(z))
