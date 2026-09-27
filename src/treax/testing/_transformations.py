"""Transformation consistency checks for kernels (jit, vmap, K axis, grad)."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from treax.testing import ATOL_ZERO, RTOL_TIGHT, assert_allclose_c


def _as_tuple(x) -> tuple[int, ...]:
    if x is None:
        return ()
    if isinstance(x, int):
        return (x,)
    return tuple(x)


def _is_inexact(x) -> bool:
    return hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.inexact)


def _assert_trees_close(actual, desired, rtol, atol, what):
    a_leaves, a_def = jax.tree_util.tree_flatten(actual)
    d_leaves, d_def = jax.tree_util.tree_flatten(desired)
    if a_def != d_def:
        raise AssertionError(f"{what}: output structure {a_def} != {d_def}")
    for i, (a, d) in enumerate(zip(a_leaves, d_leaves, strict=True)):
        assert_allclose_c(a, d, rtol=rtol, atol=atol, err_msg=f"{what} (leaf {i})")


def _real_loss(out):
    """Real scalar from an arbitrary (complex) output pytree: sum(Re) + sum(Im)."""
    total = 0.0
    for leaf in jax.tree_util.tree_leaves(out):
        leaf = jnp.asarray(leaf)
        if not jnp.issubdtype(leaf.dtype, jnp.inexact):
            continue
        if jnp.issubdtype(leaf.dtype, jnp.complexfloating):
            total = total + jnp.sum(leaf.real) + jnp.sum(leaf.imag)
        else:
            total = total + jnp.sum(leaf)
    return total


def check_transformations(
    fn: Callable,
    args: Sequence,
    *,
    static_argnums: int | Sequence[int] = (),
    k_axis_arg: int | None = None,
    k_keepdims: bool = False,
    vmap_argnums: int | Sequence[int] | None = None,
    grad_argnums: int | Sequence[int] | None = None,
    jit: bool = True,
    vmap: bool = True,
    grad: bool = True,
    check_grads_order: int = 0,
    rtol: float = RTOL_TIGHT,
    atol: float = ATOL_ZERO,
):
    """Assert that ``fn`` behaves consistently under JAX transformations.

    Evaluates ``out = fn(*args)`` without transformations and checks:

    1. **jit**: ``jax.jit(fn)(*args) == out`` (static args are closed over).
    2. **vmap**: ``jax.vmap(fn)`` over the leading axis of the arguments in
       ``vmap_argnums`` equals ``out``, i.e. the function broadcasts over leading axes
       and has no cross-talk between batch entries.
    3. **K axis** (if ``k_axis_arg`` is given): ``out[i] == fn(..., k[i], ...)`` for
       every ``i`` along the leading axis of ``args[k_axis_arg]`` (ADR-001).
    4. **grad**: ``jax.grad`` of ``sum(Re out) + sum(Im out)`` with respect to every
       argument in ``grad_argnums`` is finite. Complex arguments are allowed (JAX
       returns the conjugate cotangent). Only use smooth inputs away from poles and
       branch cuts here. With ``check_grads_order > 0`` the gradients are also
       compared with finite differences (``jax.test_util.check_grads``, reverse mode).

    Args:
        fn: The function under test. May return an array or a pytree of arrays.
        args: Positional arguments of ``fn``.
        static_argnums: Indices of static arguments (Python ints, host NumPy index
            arrays, ``lmax`` ...). They are never traced, batched or differentiated.
        k_axis_arg: Index of the argument that carries the leading ``K`` axis.
        k_keepdims: If true, the K loop passes ``k[i:i+1]`` and compares with
            ``out[i:i+1]`` (for kernels that require ``k.ndim >= 1``); otherwise it
            passes ``k[i]``.
        vmap_argnums: Arguments batched by the vmap check (their leading axes must
            agree). Defaults to all non-static arguments with ``ndim >= 1``.
        grad_argnums: Arguments to differentiate. Defaults to all non-static
            floating/complex arguments. The check is skipped if there are none or if
            the output has no floating leaves.
        jit: Run the jit check.
        vmap: Run the vmap check.
        grad: Run the gradient check.
        check_grads_order: Order for ``jax.test_util.check_grads`` (0 disables).
        rtol: Relative tolerance for the comparisons.
        atol: Absolute tolerance for the comparisons.

    Returns:
        The untransformed output ``fn(*args)``, for further assertions.

    Raises:
        AssertionError: If any check fails.
    """
    args = tuple(args)
    static = set(_as_tuple(static_argnums))
    for i in static:
        if not 0 <= i < len(args):
            raise ValueError(f"static_argnums index {i} out of range")
    dyn_idx = [i for i in range(len(args)) if i not in static]
    dyn_args = [
        args[i] if isinstance(args[i], jax.Array) else jnp.asarray(args[i])
        for i in dyn_idx
    ]

    def call(*dyn):
        full = list(args)
        for i, a in zip(dyn_idx, dyn, strict=True):
            full[i] = a
        return fn(*full)

    ref = call(*dyn_args)

    if jit:
        _assert_trees_close(jax.jit(call)(*dyn_args), ref, rtol, atol, "jit vs no-jit")

    if vmap:
        if vmap_argnums is None:
            batched = [i for i in dyn_idx if np.ndim(args[i]) >= 1]
        else:
            batched = list(_as_tuple(vmap_argnums))
            bad = [i for i in batched if i in static]
            if bad:
                raise ValueError(f"vmap_argnums {bad} are static")
        if batched:
            sizes = {np.shape(args[i])[0] for i in batched}
            if len(sizes) != 1:
                raise ValueError(
                    f"vmap arguments {batched} have different leading sizes {sizes}"
                )
            in_axes = [0 if i in batched else None for i in dyn_idx]
            out_v = jax.vmap(call, in_axes=in_axes)(*dyn_args)
            _assert_trees_close(out_v, ref, rtol, atol, "vmap vs broadcasting")

    if k_axis_arg is not None:
        if k_axis_arg in static:
            raise ValueError("k_axis_arg must not be static")
        pos = dyn_idx.index(k_axis_arg)
        k = dyn_args[pos]
        if k.ndim < 1:
            raise ValueError("args[k_axis_arg] needs a leading K axis")
        for i in range(k.shape[0]):
            dyn_i = list(dyn_args)
            dyn_i[pos] = k[i : i + 1] if k_keepdims else k[i]
            out_i = call(*dyn_i)
            sl = slice(i, i + 1) if k_keepdims else i
            ref_i = jax.tree_util.tree_map(lambda x, sl=sl: x[sl], ref)
            _assert_trees_close(out_i, ref_i, rtol, atol, f"K axis: out[{i}] vs loop")

    if grad:
        if grad_argnums is None:
            g_idx = [i for i in dyn_idx if _is_inexact(dyn_args[dyn_idx.index(i)])]
        else:
            g_idx = list(_as_tuple(grad_argnums))
        has_float_out = any(_is_inexact(x) for x in jax.tree_util.tree_leaves(ref))
        if g_idx and has_float_out:
            g_pos = tuple(dyn_idx.index(i) for i in g_idx)

            def loss(*dyn):
                return _real_loss(call(*dyn))

            grads = jax.grad(loss, argnums=g_pos)(*dyn_args)
            for i, g in zip(g_idx, grads, strict=True):
                if not np.all(np.isfinite(np.asarray(g))):
                    raise AssertionError(
                        f"non-finite gradient with respect to argument {i}: {g}"
                    )
            if check_grads_order > 0:
                from jax.test_util import check_grads

                def partial_loss(*gargs):
                    dyn = list(dyn_args)
                    for p, a in zip(g_pos, gargs, strict=True):
                        dyn[p] = a
                    return loss(*dyn)

                check_grads(
                    partial_loss,
                    tuple(dyn_args[p] for p in g_pos),
                    order=check_grads_order,
                    modes=("rev",),
                )
    return ref
