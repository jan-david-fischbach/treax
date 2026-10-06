"""treax: JAX port of treams.

T-matrix based scattering computations in JAX with GPU support, automatic
differentiation and a low-level wavenumber batch axis (see docs/ARCHITECTURE.md).

Importing treax enables 64-bit precision in JAX (``jax_enable_x64``), because all
kernels are validated against treams in float64/complex128 (see ADR-004).
"""

from importlib.metadata import PackageNotFoundError, version

import jax

try:
    __version__ = version("treax")
except PackageNotFoundError:  # pragma: no cover - running from a source tree
    __version__ = "0.0.0"

jax.config.update("jax_enable_x64", True)

from treax import _config as config  # noqa: E402
from treax import (  # noqa: E402
    core,  # noqa: E402
    misc,
    special,
)
from treax._batch import map_k  # noqa: E402

globals().update({name: getattr(core, name) for name in core.__all__})

__all__ = [*core.__all__, "__version__", "config", "core", "map_k", "misc", "special"]
