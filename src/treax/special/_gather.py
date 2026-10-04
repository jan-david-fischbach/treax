"""Gathers with static (host) indices along a short axis, without XLA gathers.

``jnp.take_along_axis`` lowers to an XLA gather whose index array spans every batch
dimension of the result. With indices known on the host, XLA then constant-folds
that array: for a cluster of 54 cylinders at 72 frequencies the translation
coefficients gather from an index array of 72 x 270 x 270 x 4 integers (84 MB),
which alone takes minutes to compile, and the gradient of the gather is a
scatter-add. The tables gathered from here have short order axes (a few to a few
tens of entries), so a one-hot mask and a sum over that axis select the same
entries with elementwise operations that fuse with the broadcast of the table and
differentiate to a select.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

#: Longest axis selected with a one-hot mask; longer axes use ``take_along_axis``.
MAX_ONEHOT = 64


def compact(idx: np.ndarray) -> np.ndarray:
    """``idx`` with every axis along which it is constant reduced to length 1.

    Host arrays broadcast to the full batch shape would otherwise be embedded in the
    program as constants of that shape (and folded by XLA).
    """
    for a in range(idx.ndim):
        if idx.shape[a] > 1:
            first = idx[(slice(None),) * a + (slice(0, 1),)]
            if idx.strides[a] == 0 or np.array_equal(
                idx, np.broadcast_to(first, idx.shape)
            ):
                idx = first
    return np.array(idx)  # a contiguous copy; keeps 0-d (unlike ascontiguousarray)


def take_static(t, idx, axis=-1):
    """``jnp.take_along_axis(t, idx, axis)`` for host integer indices ``idx``.

    ``idx`` must be a NumPy array (or convertible), with ``t.ndim`` dimensions that
    broadcast against ``t`` except along ``axis``, and in range. Axes up to
    :data:`MAX_ONEHOT` long are selected with a one-hot mask (see the module doc);
    entries that are not selected (e.g. ``inf`` or ``nan`` in a table) do not reach
    the result or its gradient.
    """
    t = jnp.asarray(t)
    idx = np.asarray(idx)
    if not np.issubdtype(idx.dtype, np.integer):
        raise TypeError("take_static needs host integer indices")
    if idx.ndim != t.ndim:
        raise ValueError(f"idx has {idx.ndim} dimensions, t has {t.ndim}")
    axis = axis % t.ndim
    n = t.shape[axis]
    if n > MAX_ONEHOT:
        return jnp.take_along_axis(t, jnp.asarray(idx), axis=axis)
    idx = compact(idx)
    shape = np.broadcast_shapes(
        t.shape[:axis] + (1,) + t.shape[axis + 1 :], idx.shape
    )  # the result of take_along_axis
    if all(s == 1 for a, s in enumerate(idx.shape) if a != axis):
        # the same entries everywhere: a plain take of a few slices (a one-hot mask
        # would multiply the batch by the axis length, e.g. a 6.8 GB intermediate)
        return jnp.broadcast_to(jnp.take(t, idx.reshape(-1), axis=axis), shape)
    onehot = idx[..., None] == np.arange(n)  # (*idx, n), host bool
    src = jnp.expand_dims(jnp.moveaxis(t, axis, -1), axis)  # 1 at axis, n last
    return jnp.sum(jnp.where(onehot, src, jnp.zeros((), t.dtype)), axis=-1)
