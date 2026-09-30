"""Ewald splitting parameter and zero-point terms (issue #38 [4.2]).

Port of ``_check_eta`` (``treams/lattice/_esum.pyx:41-56``) and ``zero2d``/``zero3d``
(``_esum.pyx:135-176``). All functions are elementwise in ``k``/``eta`` and broadcast
over leading axes (a leading ``K`` axis). The automatic choice of ``eta`` depends on the
data; it is selected with ``where`` per element, so it works under ``jit``/``vmap``.
"""

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from treax.special import incgamma

from ._geometry import volume

__all__ = ["ewald_eta", "zero2d", "zero3d"]

_ETA_MIN = 0.125


def _cell(a, dim):
    """The length scale of the lattice cell: |a|, sqrt|A| or |V|^(2/3)."""
    if dim == 1:
        a = jnp.asarray(a)
        return jnp.abs(a.astype(jnp.result_type(a.dtype, float)))
    if jnp.shape(a)[-2:] != (dim, dim):
        raise ValueError(f"lattice vectors must have shape (..., {dim}, {dim})")
    vol = jnp.abs(volume(a))
    return jnp.sqrt(vol) if dim == 2 else vol ** (2.0 / 3)


def ewald_eta(eta: ArrayLike, k: ArrayLike, a: ArrayLike, dim: int) -> jnp.ndarray:
    r"""Ewald splitting parameter, with treams' automatic choice for ``eta == 0``.

    Port of ``_check_eta`` (``_esum.pyx:41-56``) for a lattice of dimension ``dim``
    (``dl`` in treams). Nonzero ``eta`` is returned unchanged. For ``eta == 0``

    .. math::

        \eta = \sqrt{2\pi} \frac{r}{|r|} \max(|r|, 1/8), \qquad
        r = \frac{1}{k\,c}

    with the cell scale ``c = |a|`` (1d), ``sqrt|area|`` (2d) or ``|volume|^(2/3)``
    (3d). As in treams, the result is complex for complex ``k`` (the clamp at
    ``|r| < 1/8`` keeps the phase of ``r``).

    Args:
        eta: Splitting parameter, 0 for the automatic choice. Real or complex.
        k: Wave number(s), real or complex, for example with a leading ``K`` axis.
        a: Lattice: the lattice constant ``(...)`` for ``dim = 1``, the lattice vectors
            as rows ``(..., dim, dim)`` for ``dim = 2, 3``. Broadcasts with ``k``.
        dim: Static lattice dimension, 1, 2 or 3.

    Returns:
        ``eta`` with the broadcast shape of ``eta``, ``k`` and the lattice.

    Raises:
        ValueError: For ``dim`` outside 1..3 (treams returns NaN).
    """
    if dim not in (1, 2, 3):
        raise ValueError(f"invalid lattice dimension {dim}")
    eta, k = jnp.asarray(eta), jnp.asarray(k)
    c = _cell(a, dim)
    dtype = jnp.result_type(eta.dtype, k.dtype, c.dtype, float)
    eta, k = eta.astype(dtype), k.astype(dtype)
    # double where: k = 0 or a degenerate cell must not give NaN gradients for eta != 0
    auto = eta == 0
    denom = k * c
    ok = auto & (denom != 0)
    res = 1 / jnp.where(ok, denom, 1)
    absres = jnp.abs(res)
    res = jnp.where(absres < _ETA_MIN, res * (_ETA_MIN / absres), res)
    res = jnp.where(ok | ~auto, res, jnp.inf) * np.sqrt(2 * np.pi)
    return jnp.where(auto, res, eta)


def _zero_arg(eta):
    """``-1 / (2 eta^2)`` with the imaginary part forced to -0.0 where it is zero."""
    eta = jnp.asarray(eta)
    eta = eta.astype(jnp.result_type(eta.dtype, complex))
    val = -0.5 / (eta * eta)
    im = jnp.where(jnp.imag(val) == 0, -0.0, jnp.imag(val))
    return jax.lax.complex(jnp.real(val), im)


def zero2d(eta: ArrayLike) -> jnp.ndarray:
    r"""Zero-point term of the 2d Ewald sums, ``(i / pi) Gamma(0, -1 / (2 eta^2))``.

    Port of ``zero2d`` (``_esum.pyx:135-155``). As in treams, a real argument
    ``-1/(2 eta^2)`` is taken with imaginary part -0.0, i.e. below the branch cut of
    ``Gamma(0, z)`` on the negative real axis.

    Args:
        eta: Splitting parameter, real or complex, any shape.

    Returns:
        Complex array, same shape as ``eta``.
    """
    return 1j * incgamma(0, _zero_arg(eta)) / np.pi


def zero3d(eta: ArrayLike) -> jnp.ndarray:
    r"""Zero-point term of the 3d Ewald sums, ``Gamma(-1/2, -1 / (2 eta^2)) / (4 pi)``.

    Port of ``zero3d`` (``_esum.pyx:158-176``), with the same -0.0 branch choice as
    :func:`zero2d`.

    Args:
        eta: Splitting parameter, real or complex, any shape.

    Returns:
        Complex array, same shape as ``eta``.
    """
    return incgamma(-0.5, _zero_arg(eta)) / (4 * np.pi)
