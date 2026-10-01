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


class HashableArray:
    """Immutable, hashable wrapper around a host NumPy array (static metadata).

    Used for mode indices stored as ``eqx.field(static=True)``. JAX hashes the
    treedef (and therefore every static field) on every call of a jitted function
    and compares it with ``==`` on a cache hit. A tuple of Python ints costs O(N)
    for both; this wrapper caches the hash (O(N) once, at construction) and short
    circuits equality on identity.

    Args:
        array: Array-like; it is copied and made read-only.
    """

    __slots__ = ("_array", "_hash")

    def __init__(self, array):
        arr = np.array(array, copy=True)
        arr.flags.writeable = False
        self._array = arr
        self._hash = hash((arr.shape, arr.dtype.str, arr.tobytes()))

    @property
    def array(self) -> np.ndarray:
        """The wrapped read-only array."""
        return self._array

    def __hash__(self):
        return self._hash

    def __eq__(self, other):
        if self is other:
            return True
        if not isinstance(other, HashableArray):
            return NotImplemented
        return (
            self._hash == other._hash
            and self._array.shape == other._array.shape
            and self._array.dtype == other._array.dtype
            and bool(np.array_equal(self._array, other._array))
        )

    def __len__(self):
        return len(self._array)

    def __repr__(self):
        return f"HashableArray({self._array!r})"
