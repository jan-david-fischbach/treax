"""Chunking of K-batched computations to bound memory (ADR-001, #65)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

__all__ = ["map_k"]


def _split(leaf, k, start, stop):
    return leaf[start:stop] if _has_k(leaf, k) else leaf


def _has_k(leaf, k):
    return hasattr(leaf, "shape") and len(leaf.shape) > 0 and leaf.shape[0] == k


def map_k(fn, k0, *args, batch_size, scan=None):
    """Evaluate a K-batched function in chunks of ``batch_size`` wave numbers.

    ``fn(k0_chunk, *args_chunk)`` must accept ``k0`` of shape ``(B,)`` and return a
    PyTree whose leaves have a leading K axis. Arguments (array leaves of PyTrees) with
    the same leading length as ``k0`` are split with it, all others are passed whole.
    The chunk results are concatenated along K, so the result equals ``fn(k0, *args)``
    while only ``batch_size`` wave numbers are held in memory at a time.

    Args:
        fn: K-batched function.
        k0: Wave numbers ``(K,)``.
        *args: Further arguments (PyTrees).
        batch_size: Wave numbers per chunk.
        scan: ``True`` runs the chunks with ``jax.lax.map`` (works under ``jit``, one
            compiled body; ``K`` is padded to a multiple of ``batch_size``), ``False``
            with a Python loop (eager, allows host-side steps such as the lattice sum
            truncation). Default: ``True`` if ``k0`` is traced.

    Returns:
        ``fn``'s result for all ``K`` wave numbers.
    """
    k0 = jnp.asarray(k0) if isinstance(k0, jax.core.Tracer) else np.asarray(k0)
    k = k0.shape[0]
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    scan = isinstance(k0, jax.core.Tracer) if scan is None else scan
    if not scan:
        parts = []
        for start in range(0, k, batch_size):
            stop = min(start + batch_size, k)
            chunk_args = jax.tree.map(
                lambda x, s=start, e=stop: _split(x, k, s, e), args
            )
            parts.append(fn(k0[start:stop], *chunk_args))
        return jax.tree.map(lambda *xs: jnp.concatenate(xs), *parts)
    n = -(-k // batch_size)
    pad = n * batch_size - k

    def chunked(x):
        if not _has_k(x, k):
            return None
        x = jnp.asarray(x)
        x = jnp.concatenate([x, jnp.repeat(x[-1:], pad, 0)]) if pad else x
        return x.reshape((n, batch_size) + x.shape[1:])

    leaves, tree = jax.tree.flatten(args)
    split = [chunked(leaf) for leaf in leaves]

    def body(xs):
        kb, parts = xs
        it = iter(parts)
        rebuilt = [next(it) if c is not None else leaf
                   for leaf, c in zip(leaves, split, strict=True)]  # fmt: skip
        return fn(kb, *jax.tree.unflatten(tree, rebuilt))

    xs = (chunked(jnp.asarray(k0)), [c for c in split if c is not None])
    out = jax.lax.map(body, xs)
    return jax.tree.map(lambda x: x.reshape((n * batch_size,) + x.shape[2:])[:k], out)
