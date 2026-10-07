"""Ewald lattice sums: assembly and treams-compatible API (issue #41 [4.5]).

``lsum* = realsum* + recsum*`` (the zero-point terms are part of ``recsum*``, as in
treams), for all eight variants, in two forms:

* **tables** ``{lsum,realsum,recsum}<variant>_table(lmax, k, kpar, a, r, eta=0, *,
  nshells=None)``: all modes at once (see :mod:`treax.lattice._real`), the form the
  wave kernels use;
* **treams signatures** ``{lsum,realsum,recsum}<variant>(l, [m,] k, kpar, a, r,
  eta=0)`` (``treams/lattice/_gufuncs.pyx:1042-1845``): static degrees/orders ``l``
  (``m``) broadcast with the wave number and the leading axes of ``kpar``/``r``;
  NaN for ``l < |m|`` (``l < 0``), as treams.

The dispatchers ``lsumsw``/``lsumcw`` (and ``realsum*``/``recsum*``, plus their
``_table`` versions) select the variant from the lattice dimension like
``treams.lattice.lsumsw`` (``treams/lattice/__init__.py:145-222``): 1d and 2d use the
shifted variants.
"""

import jax
import jax.numpy as jnp
import numpy as np

from . import _real, _reciprocal

#: variant -> mode layout: "lm" ``[l, m + lmax]``, "l" ``[l]``, "cw" ``[l + lmax]``
LAYOUT = {
    "sw3d": "lm",
    "sw2d": "lm",
    "sw2d_shift": "lm",
    "sw1d": "l",
    "sw1d_shift": "lm",
    "cw2d": "cw",
    "cw1d": "cw",
    "cw1d_shift": "cw",
}
SW_DIM = {1: "sw1d_shift", 2: "sw2d_shift", 3: "sw3d"}
CW_DIM = {1: "cw1d_shift", 2: "cw2d"}


def _table(kind, variant):
    if kind == "real":
        return getattr(_real, f"realsum{variant}_table")
    if kind == "rec":
        return getattr(_reciprocal, f"recsum{variant}_table")

    real, rec = _table("real", variant), _table("rec", variant)

    def lsum_table(lmax, k, kpar, a, r, eta=0, *, nshells=None):
        n_real, n_rec = split_nshells(nshells)
        return real(lmax, k, kpar, a, r, eta, nshells=n_real) + rec(
            lmax, k, kpar, a, r, eta, nshells=n_rec
        )

    lsum_table.__name__ = f"lsum{variant}_table"
    lsum_table.__doc__ = f"""Ewald lattice sum ``{variant}``: real + reciprocal part.

    ``lsum{variant}`` of treams for all modes: :func:`realsum{variant}_table` +
    :func:`recsum{variant}_table` (arguments and shape as there). ``nshells`` is
    ``(n_real, n_rec)`` or one count for both parts; None: host pre-pass (see
    :func:`estimate_nshells` for traced inputs).
    """
    return lsum_table


def split_nshells(nshells):
    """``(n_real, n_rec)`` from None, one shell count or a pair (#131)."""
    if nshells is None:
        return None, None
    if isinstance(nshells, tuple | list):
        if len(nshells) != 2:
            raise ValueError(f"nshells must be (n_real, n_rec), got {nshells!r}")
        return tuple(nshells)
    return nshells, nshells


def estimate_nshells(fn, *args, **kwargs):
    """Shell counts ``(n_real, n_rec)`` that the lattice sums of ``fn`` would use.

    Evaluates the host pre-pass of every lattice sum that ``fn(*args, **kwargs)``
    evaluates and returns the maximum over all sums, rounded up to the ADR-005
    buckets. Pass it as ``nshells`` to the traced version of the computation, so that
    it uses a sufficient truncation instead of treams' fixed cap and compiles once::

        def solve(pitch, kx, nshells=None):
            lattice = treax.Lattice.square(pitch)
            return tm.latticeinteraction.solve(lattice, [kx, 0], nshells=nshells)

        nshells = treax.lattice.estimate_nshells(
            lambda: [solve(p, kx) for p in (450.0, 550.0) for kx in (0.0, 0.004)]
        )
        grad = jax.jit(jax.grad(lambda p, kx: loss(solve(p, kx, nshells))))

    ``fn`` is traced once with its array arguments abstract and its result discarded,
    so the compiled program only computes the inputs of the pre-passes (wave numbers,
    ``kpar``, lattice vectors, shifts): the lattice sums, Mie coefficients, solves and
    the rest of ``fn`` are neither evaluated nor compiled. A function that needs
    concrete values (Python control flow on array values, or array arguments that
    select static choices such as the diffraction orders) is evaluated eagerly
    instead, with the lattice sums skipped.

    The counts must cover the whole parameter range of the traced computation:
    evaluate the extremes (largest ``k0``, largest ``kpar``, smallest and largest
    lattice) and add a margin if in doubt. The real-space count grows with the
    distance of the origins, the reciprocal one with ``k0`` and ``|kpar|``.

    Args:
        fn: Function that evaluates lattice sums (for example a lattice interaction
            or a whole simulation) with concrete inputs; not jitted.
        *args: Arguments of ``fn``.
        **kwargs: Keyword arguments of ``fn``.

    Returns:
        ``(n_real, n_rec)``.

    Raises:
        ValueError: If ``fn`` evaluates no lattice sum.
    """
    rec = {}
    token = _real._RECORD.set(rec)
    try:
        # pre-pass inputs as program outputs; inside vmap or loops (they cannot leave
        # the trace) through a host callback, which needs a CPU device
        for outputs in (True, False) if _real._has_cpu() else (True,):
            try:
                _record_traced(fn, args, kwargs, outputs)
                break
            except Exception:  # noqa: BLE001 - next way, finally the eager run
                rec.clear()
        else:
            fn(*args, **kwargs)
    finally:
        _real._RECORD.reset(token)
    if not rec:
        raise ValueError("the function evaluated no lattice sum")
    return rec.get("real", 0), rec.get("rec", 0)


def _record_traced(fn, args, kwargs, outputs=True):
    """Run the pre-passes of ``fn`` in one jitted program without its result.

    Array leaves of the arguments are traced, other leaves (Python numbers, strings,
    static fields) stay as they are. The result of ``fn`` is dropped, so XLA keeps
    only the computation of the pre-pass inputs: the outputs of the program
    (``outputs``) or the arguments of the pre-pass callbacks.
    """
    leaves, tree = jax.tree.flatten((args, kwargs))
    dyn = [i for i, x in enumerate(leaves) if isinstance(x, jax.Array | np.ndarray)]
    sink = [] if outputs else None

    def run(*vals):
        full = list(leaves)
        for i, v in zip(dyn, vals, strict=True):
            full[i] = v
        a, kw = jax.tree.unflatten(tree, full)
        fn(*a, **kw)
        return [vals for _, _, vals in sink] if outputs else None

    token = _real._SINK.set(sink)
    try:
        out = jax.jit(run)(*(leaves[i] for i in dyn))
    finally:
        _real._SINK.reset(token)
    jax.effects_barrier()
    for (part, prepass, _), vals in zip(sink or (), out or (), strict=True):
        _real._record(part, prepass(*(np.asarray(v) for v in vals)))


def _gather(table, layout, l, m):  # noqa: E741
    """``table[..., l, m]`` (or ``[..., l]``) broadcast with static ``l``, ``m``."""
    lmax = table.shape[-1] // 2 if layout != "l" else table.shape[-1] - 1
    if layout == "lm":
        flat = table.reshape(table.shape[:-2] + (-1,))
        idx = np.clip(l, 0, lmax) * (2 * lmax + 1) + np.clip(m + lmax, 0, 2 * lmax)
        bad = (l < np.abs(m)) | (l < 0)
    elif layout == "l":
        flat, idx, bad = table, np.clip(l, 0, lmax), l < 0
    else:
        flat, idx, bad = table, l + lmax, np.zeros(np.shape(l), bool)
    shape = jnp.broadcast_shapes(flat.shape[:-1], np.shape(idx))
    flat = jnp.broadcast_to(flat, shape + flat.shape[-1:])
    idx = np.broadcast_to(idx, shape)
    out = jnp.take_along_axis(flat, jnp.asarray(idx)[..., None], axis=-1)[..., 0]
    return jnp.where(np.broadcast_to(bad, shape), jnp.nan, out)


def _lmax_bucket(lmax):
    """Round ``lmax`` up to 4, 8, 16, ...: calls with different ``l`` share a table.

    The extra modes cost little compared with another compilation.
    """
    b = 4
    while b < lmax:
        b *= 2
    return b


def _static(x, name):
    x = np.asarray(x)
    if not np.issubdtype(x.dtype, np.integer):
        if np.any(x != np.round(x)):
            raise ValueError(f"{name} must be integer")
        x = x.astype(np.int64)
    return x


def _scalar_api(kind, variant):
    table = _table(kind, variant) if kind != "lsum" else TABLES[f"lsum{variant}_table"]
    layout = LAYOUT[variant]

    def run(l, m, k, kpar, a, r, eta):  # noqa: E741
        l = _static(l, "l")  # noqa: E741
        m = _static(m, "m") if m is not None else np.zeros_like(l)
        lmax = _lmax_bucket(int(np.max(np.abs(l))) if l.size else 0)
        return _gather(table(lmax, k, kpar, a, r, eta), layout, l, m)

    name = f"{kind}{variant}"
    if layout == "lm":

        def f(l, m, k, kpar, a, r, eta=0):  # noqa: E741
            return run(l, m, k, kpar, a, r, eta)

        sig = "(l, m, k, kpar, a, r, eta=0)"
    else:

        def f(l, k, kpar, a, r, eta=0):  # noqa: E741
            return run(l, None, k, kpar, a, r, eta)

        sig = "(l, k, kpar, a, r, eta=0)"
    f.__name__ = name
    f.__doc__ = f"""treams-compatible ``{name}{sig}``.

    Static integer ``l`` (and ``m``) broadcast with ``k``/``eta`` and the leading axes
    of ``kpar``/``r``; evaluated through :func:`{name}_table` with ``lmax`` =
    ``max |l|`` rounded up to 4, 8, 16, ... (fewer compilations; the pre-pass picks
    the shells). NaN for invalid modes, as treams.
    """
    return f


TABLES = {}
for _v in LAYOUT:
    TABLES[f"lsum{_v}_table"] = _table("lsum", _v)
SCALAR = {
    f"{kind}{v}": _scalar_api(kind, v)
    for kind in ("lsum", "realsum", "recsum")
    for v in LAYOUT
}


def _dispatch(kind, family, dim, table):
    variants = SW_DIM if family == "sw" else CW_DIM
    if dim not in variants:
        raise ValueError(f"invalid dimension '{dim}'")
    name = f"{kind}{variants[dim]}"
    if table:
        return (
            TABLES[f"{name}_table"] if kind == "lsum" else _table(kind, variants[dim])
        )
    return SCALAR[name]


def _make_dispatcher(kind, family, table):
    def f(dim: int, *args, **kwargs):
        return _dispatch(kind, family, dim, table)(*args, **kwargs)

    suffix = "_table" if table else ""
    f.__name__ = f"{kind}{family}{suffix}"
    names = SW_DIM if family == "sw" else CW_DIM
    f.__doc__ = f"""``{kind}{family}{
        suffix
    }(dim, ...)``: dispatch on the lattice dimension.

    As ``treams.lattice.{kind}{family}``: {
        ", ".join(f"{d} -> ``{kind}{v}{suffix}``" for d, v in names.items())
    }; the remaining arguments are passed on.

    Raises:
        ValueError: For another ``dim`` (as treams).
    """
    return f


DISPATCH = {
    f"{kind}{family}{'_table' if table else ''}": _make_dispatcher(kind, family, table)
    for kind in ("lsum", "realsum", "recsum")
    for family in ("sw", "cw")
    for table in (False, True)
}

__all__ = sorted([*TABLES, *SCALAR, *DISPATCH, "estimate_nshells"])

globals().update(TABLES)
globals().update(SCALAR)
globals().update(DISPATCH)
