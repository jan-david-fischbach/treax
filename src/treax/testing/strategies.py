"""Hypothesis strategies for complex arguments in numerically delicate regions.

Needs ``hypothesis`` (``test`` extra). Magnitudes are drawn log-uniformly so that every
decade of the requested range is exercised. All scalar strategies produce Python
``complex``; use :func:`complex_arrays` to get ``complex128`` NumPy arrays.

Regions (see CONTRIBUTING.md, "Writing a kernel test"):

* :func:`small_complex`: ``|z|`` tiny (series expansions, cancellation near 0).
* :func:`large_complex`: ``|z|`` large (asymptotic expansions, overflow).
* :func:`near_negative_real_axis`: ``z = -x ± i*eps`` including exact ``±0j``, to
  test the side of branch cuts (``sqrt``, ``log``, Hankel functions ...).
* :func:`near_real_k`: wavenumbers ``k = x + i*eps`` with a small imaginary part
  (weakly lossy or gain media).
* :func:`moderate_complex`: generic arguments with ``|z|`` of order 1.
* :func:`complex_args`: mixture of all of the above.
"""

from __future__ import annotations

import math

import numpy as np
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

__all__ = [
    "complex_args",
    "complex_arrays",
    "k_axis",
    "large_complex",
    "log_uniform",
    "moderate_complex",
    "near_negative_real_axis",
    "near_real_k",
    "small_complex",
]


def log_uniform(lo: float, hi: float) -> st.SearchStrategy[float]:
    """Positive floats in ``[lo, hi]`` with ``log10`` drawn uniformly."""
    if not 0 < lo <= hi:
        raise ValueError("need 0 < lo <= hi")
    a, b = math.log10(lo), math.log10(hi)
    return st.floats(a, b, allow_nan=False, allow_infinity=False).map(
        lambda e: min(max(10.0**e, lo), hi)
    )


def _phase(max_abs_phase: float = math.pi) -> st.SearchStrategy[float]:
    return st.floats(-max_abs_phase, max_abs_phase, allow_nan=False)


def _polar(mag: st.SearchStrategy[float], phase: st.SearchStrategy[float]):
    return st.builds(lambda r, p: complex(r * math.cos(p), r * math.sin(p)), mag, phase)


def small_complex(
    min_abs: float = 1e-12, max_abs: float = 1e-2, allow_zero: bool = True
) -> st.SearchStrategy[complex]:
    """Complex numbers with small modulus ``min_abs <= |z| <= max_abs``, any phase.

    With ``allow_zero`` the four signed zeros ``(±0) + (±0)j`` are included.
    """
    s = _polar(log_uniform(min_abs, max_abs), _phase())
    if allow_zero:
        zeros = [complex(a, b) for a in (0.0, -0.0) for b in (0.0, -0.0)]
        s = st.one_of(st.sampled_from(zeros), s)
    return s


def large_complex(
    min_abs: float = 1e2, max_abs: float = 1e4, max_abs_phase: float = math.pi
) -> st.SearchStrategy[complex]:
    """Complex numbers with large modulus; ``|arg z| <= max_abs_phase``.

    Restrict ``max_abs_phase`` (e.g. to ``pi / 2``) for functions that overflow for
    large negative imaginary parts.
    """
    return _polar(log_uniform(min_abs, max_abs), _phase(max_abs_phase))


def near_negative_real_axis(
    min_abs: float = 1e-3, max_abs: float = 1e2, max_imag: float = 1e-8
) -> st.SearchStrategy[complex]:
    """``z = -x + i*y`` with ``x in [min_abs, max_abs]`` and ``|y| <= max_imag``.

    Includes exact ``+0j`` and ``-0j`` imaginary parts with high probability, so both
    sides of a branch cut along the negative real axis are exercised.
    """
    tiny = st.one_of(
        st.sampled_from([0.0, -0.0]),
        log_uniform(1e-300, max_imag),
        log_uniform(1e-300, max_imag).map(lambda v: -v),
    )
    return st.builds(complex, log_uniform(min_abs, max_abs).map(lambda v: -v), tiny)


def near_real_k(
    min_re: float = 1e-2,
    max_re: float = 1e2,
    max_imag: float = 1e-6,
    sign: str = "nonneg",
) -> st.SearchStrategy[complex]:
    """Wavenumbers ``k = x + i*y`` with ``x in [min_re, max_re]`` and small ``|y|``.

    Args:
        min_re: Smallest real part (positive).
        max_re: Largest real part.
        max_imag: Largest ``|Im k|``.
        sign: ``"nonneg"`` (passive/lossy media, ``Im k >= 0``, includes ``+0j``),
            ``"both"`` (also gain media and ``-0j``).
    """
    if sign not in ("nonneg", "both"):
        raise ValueError("sign must be 'nonneg' or 'both'")
    imag = st.one_of(st.just(0.0), log_uniform(1e-300, max_imag))
    if sign == "both":
        imag = st.one_of(imag, imag.map(lambda v: -v))
    return st.builds(complex, log_uniform(min_re, max_re), imag)


def moderate_complex(
    min_abs: float = 1e-1, max_abs: float = 1e1
) -> st.SearchStrategy[complex]:
    """Generic complex numbers with ``|z|`` of order one, any phase."""
    return _polar(log_uniform(min_abs, max_abs), _phase())


def complex_args() -> st.SearchStrategy[complex]:
    """Mixture of all regions (default argument strategy for special functions)."""
    return st.one_of(
        moderate_complex(),
        small_complex(),
        large_complex(),
        near_negative_real_axis(),
        near_real_k(sign="both"),
    )


def complex_arrays(
    elements: st.SearchStrategy[complex] | None = None,
    shape=None,
) -> st.SearchStrategy[np.ndarray]:
    """``complex128`` arrays whose entries are drawn from ``elements``.

    Args:
        elements: Scalar strategy, default :func:`complex_args`.
        shape: A fixed shape tuple or a strategy for shapes (default: 1 or 2 dims,
            sides 1 to 8).
    """
    if shape is None:
        shape = hnp.array_shapes(min_dims=1, max_dims=2, min_side=1, max_side=8)
    if elements is None:
        elements = complex_args()
    return hnp.arrays(np.complex128, shape, elements=elements)


def k_axis(
    min_size: int = 1, max_size: int = 8, elements=None
) -> st.SearchStrategy[np.ndarray]:
    """A ``(K,)`` wavenumber axis (ADR-001), entries from :func:`near_real_k`."""
    return hnp.arrays(
        np.complex128,
        st.integers(min_size, max_size).map(lambda n: (n,)),
        elements=near_real_k() if elements is None else elements,
    )
