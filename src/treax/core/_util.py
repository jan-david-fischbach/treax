"""Shared helpers of the layer-3 types."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np


def as_inexact(x):
    """Convert to a JAX array with an inexact dtype, keeping tracers and dtypes."""
    x = jnp.asarray(x)
    if not jnp.issubdtype(x.dtype, jnp.inexact):
        x = x.astype(jnp.result_type(float))
    return x


def concrete(x, what: str) -> np.ndarray:
    """Host NumPy value of ``x``; raise ``ValueError`` if ``x`` is a tracer.

    Comparisons and set operations of the layer-3 types (``==``, ``|``, ``&``,
    sublattices) decide on values, so they work outside of ``jit`` only.
    """
    try:
        return np.asarray(x)
    except (jax.errors.TracerArrayConversionError, jax.errors.ConcretizationTypeError):
        raise ValueError(
            f"{what} needs concrete values (not available under jit)"
        ) from None


def is_concrete(x) -> bool:
    """Whether ``x`` holds a concrete value (not a tracer)."""
    return not isinstance(x, jax.core.Tracer)
