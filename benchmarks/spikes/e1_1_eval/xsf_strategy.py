"""Strategy (d): XLA FFI custom call into scipy's xsf (CPU only).

Build `xsf_ffi/` first (`xsf_ffi/build.sh`).
"""

import ctypes
from pathlib import Path

import jax
import jax.numpy as jnp

_LIB = Path(__file__).parent / "xsf_ffi" / "libxsf_hankel.so"
_REGISTERED = False


def available() -> bool:
    return _LIB.exists()


def _register():
    global _REGISTERED
    if not _REGISTERED:
        lib = ctypes.cdll.LoadLibrary(str(_LIB))
        jax.ffi.register_ffi_target(
            "xsf_hankel_table", jax.ffi.pycapsule(lib.HankelTable), platform="cpu"
        )
        _REGISTERED = True


def _table(nmax, z, spherical):
    _register()
    z = jnp.asarray(z, dtype=jnp.complex128)
    out = jax.ShapeDtypeStruct((*z.shape, nmax + 1), jnp.complex128)
    call = jax.ffi.ffi_call("xsf_hankel_table", out, vmap_method="broadcast_all")
    return call(z, nmax=int(nmax), spherical=bool(spherical))


def spherical_hankel1_xsf(nmax, z):
    return _table(nmax, z, True)


def hankel1_xsf(mmax, z):
    return _table(mmax, z, False)
