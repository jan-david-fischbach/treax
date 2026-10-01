"""Vectorised high-precision references with mpmath, cached as ``mp_*.npz``."""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
from collections.abc import Callable
from pathlib import Path

import numpy as np

from treax.testing import golden_dir

MP_DPS_DEFAULT = 30


def _mp_name(fn_mp: Callable, name: str | None) -> str:
    if name is None:
        module = getattr(fn_mp, "__module__", "") or ""
        if module.startswith("mpmath"):
            # mpmath functions are generated wrappers; their __name__ is the
            # public name (``exp``, ``besselj`` ...)
            name = getattr(fn_mp, "__name__", "")
        else:
            name = getattr(fn_mp, "__qualname__", "") or getattr(fn_mp, "__name__", "")
            name = name.replace("<locals>", "")
        if not name or "<lambda>" in name:
            raise ValueError(
                "mp_reference needs an explicit `name=` for lambdas "
                "(the cache key must be stable and unique)"
            )
    safe = re.sub(r"[^A-Za-z0-9_]+", "_", name).strip("_")
    if not safe:
        raise ValueError(f"invalid mp_reference name {name!r}")
    return safe


def mp_cache_key(name: str, arrays, dps: int) -> str:
    """Deterministic cache key from function name, dps and the exact input bytes."""
    h = hashlib.sha256()
    h.update(f"{name}|dps={dps}".encode())
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(f"|{a.dtype.str}|{a.shape}|".encode())
        h.update(a.tobytes())
    return h.hexdigest()[:16]


def _to_mp(mp, x):
    if isinstance(x, np.bool_ | bool):
        return bool(x)
    if isinstance(x, np.integer | int):
        return int(x)
    if isinstance(x, np.floating | float):
        return mp.mpf(float(x))
    return mp.mpc(complex(x))


def _to_complex(v) -> complex:
    return complex(v)


def _evaluate(fn_mp, arrays, dps):
    import mpmath

    bcast = np.broadcast_arrays(*arrays) if arrays else []
    shape = bcast[0].shape if bcast else ()
    flat = [b.reshape(-1) for b in bcast]
    n = int(np.prod(shape, dtype=np.int64))
    results = []
    with mpmath.workdps(dps):
        for j in range(n):
            vals = fn_mp(*(_to_mp(mpmath, f[j]) for f in flat))
            if isinstance(vals, tuple | list):
                results.append([_to_complex(v) for v in vals])
            else:
                results.append(_to_complex(vals))
    out = np.asarray(results, dtype=np.complex128)
    return out.reshape(shape + out.shape[1:])


def mp_reference(
    fn_mp: Callable,
    *arrays,
    dps: int = MP_DPS_DEFAULT,
    name: str | None = None,
    cache: bool = True,
    cache_dir: str | os.PathLike | None = None,
) -> np.ndarray:
    """Evaluate an mpmath function elementwise over broadcast NumPy arrays.

    ``fn_mp`` receives one mpmath scalar per input array: Python ``int`` for integer
    dtypes (orders, degrees), ``mpf`` for real and ``mpc`` for complex dtypes. It may
    return a scalar or a tuple of scalars (stacked along a new last axis). Results are
    returned as ``complex128`` with the broadcast shape of the inputs.

    With ``cache=True`` the result is stored in ``<cache_dir>/mp_<name>_<hash>.npz``
    (default ``tests/golden``), where the hash covers ``name``, ``dps`` and the exact
    bytes, dtypes and shapes of the inputs. A later call with identical inputs loads the
    file instead of calling mpmath. Commit these files like golden data (< 1 MB).
    Writes are atomic, so concurrent pytest-xdist workers are safe.

    Note:
        mpmath has no signed zero: ``-0.0`` imaginary parts are treated as ``+0.0``
        (the upper side of a branch cut). For the lower side use a tiny negative
        imaginary part instead.

    Args:
        fn_mp: Scalar mpmath function, for example ``mpmath.besselj``.
        *arrays: Input arrays (anything ``np.asarray`` accepts), broadcast together.
        dps: Decimal digits of working precision.
        name: Cache name. Defaults to ``fn_mp.__name__`` for mpmath functions and
            ``fn_mp.__qualname__`` otherwise; required for lambdas.
        cache: Read and write the ``.npz`` cache.
        cache_dir: Cache directory (default ``treax.testing.golden_dir()``).

    Returns:
        ``complex128`` array of shape ``broadcast(*arrays).shape (+ (n,) for tuples)``.
    """
    arrays = [np.asarray(a) for a in arrays]
    if not cache:
        return _evaluate(fn_mp, arrays, dps)

    safe = _mp_name(fn_mp, name)
    key = mp_cache_key(safe, arrays, dps)
    cdir = Path(cache_dir) if cache_dir is not None else golden_dir()
    path = cdir / f"mp_{safe}_{key}.npz"
    if path.exists():
        with np.load(path) as data:
            inputs_ok = len(arrays) == int(data["n_inputs"]) and all(
                np.array_equal(a, data[f"in{i}"], equal_nan=a.dtype.kind in "fc")
                for i, a in enumerate(arrays)
            )
            if inputs_ok and int(data["dps"]) == dps:
                return data["out"]

    out = _evaluate(fn_mp, arrays, dps)
    import mpmath

    cdir.mkdir(parents=True, exist_ok=True)
    payload = {f"in{i}": a for i, a in enumerate(arrays)}
    payload.update(
        out=out,
        n_inputs=np.array(len(arrays)),
        dps=np.array(dps),
        name=np.array(safe),
        mpmath_version=np.array(mpmath.__version__),
    )
    fd, tmp = tempfile.mkstemp(dir=cdir, prefix=f".{path.stem}.", suffix=".npz")
    try:
        with os.fdopen(fd, "wb") as fh:
            np.savez_compressed(fh, **payload)
        os.chmod(tmp, 0o644)  # mkstemp creates 0600 files
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return out
