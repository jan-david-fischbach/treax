"""Testing utilities: tolerance policy, complex comparisons and golden data.

Tolerance policy (ADR-004, docs/adr/004-precision-numerics.md):

* ``RTOL_TIGHT = 1e-12``: default when comparing against treams for smooth regions.
* ``RTOL_DEFAULT = 1e-9``: the tolerance treams itself uses in most tests
  (``isclose(..., rel_tol=1e-9)`` in tests/unit/test_{special,sw,cw,pw,tmatrix}.py);
  use when treams' own accuracy is the limit.
* ``RTOL_LATTICE = 1e-6``: lattice sums (tests/unit/test_lattice_module.py; treams
  stops the shell loops at an absolute 1e-10 change).
* ``ATOL_ZERO = 4e-14``: absolute floor for values that should vanish (treams' EPSSQ).
* ``ATOL_DIRECT_SUM = 2e-7``: Ewald vs direct sums (treams' EPS,
  tests/integration/test_compare_direct_sum.py).

Per-module defaults are in ``TOLERANCES``; use ``tol("<module>")``. Use the tightest
tolerance that passes and document any loosening in the test. Never go looser than the
module's ``TOLERANCES`` entry without an entry in docs/treams_discrepancies.md.

Further helpers (see CONTRIBUTING.md, "Writing a kernel test"):

* :func:`check_transformations`: jit == no-jit, vmap == broadcasting, K axis == loop
  over k, finite gradients (``treax.testing._transformations``).
* :func:`mp_reference`: vectorised mpmath references with caching into
  ``tests/golden/mp_*.npz`` (``treax.testing._mpmath``).
* :mod:`treax.testing.strategies`: hypothesis strategies for complex arguments in the
  numerically delicate regions (imported lazily; needs the ``test`` extra).
* :data:`MAX_GOLDEN_BYTES`: size limit of a single golden file.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import NamedTuple

import numpy as np

RTOL_TIGHT = 1e-12
RTOL_DEFAULT = 1e-9
RTOL_LATTICE = 1e-6
ATOL_ZERO = 4e-14
ATOL_DIRECT_SUM = 2e-7


class Tol(NamedTuple):
    """Relative and absolute tolerance for ``assert_allclose_c``."""

    rtol: float
    atol: float


#: Loosest tolerance allowed per module when comparing against treams or mpmath
#: (ADR-004). Keys are treax module names; ``tol`` falls back to the parent package.
TOLERANCES: dict[str, Tol] = {
    # layer 0: elementwise, closed forms or short recurrences
    "special": Tol(RTOL_TIGHT, ATOL_ZERO),
    # erfc/wofz (#19): 1e-15 against mpmath; scipy/treams itself is good to 4e-14
    # for |z| <= 30 (it loses up to 7e-11 near the diagonals at |z| ~ 1e3, D16)
    "special.erf": Tol(RTOL_TIGHT, ATOL_ZERO),
    # order recurrences (Bessel, Legendre, incgamma tables) lose digits with order;
    # treams' own tests use 1e-9
    "special.bessel": Tol(RTOL_DEFAULT, ATOL_ZERO),
    "special.legendre": Tol(RTOL_DEFAULT, ATOL_ZERO),
    "special.integrals": Tol(RTOL_DEFAULT, ATOL_ZERO),
    # layer 1: sums over 3j tensors / products of tables
    "special.waves": Tol(RTOL_DEFAULT, ATOL_ZERO),
    "special.translation": Tol(RTOL_DEFAULT, ATOL_ZERO),
    "lattice": Tol(RTOL_LATTICE, ATOL_ZERO),
    # layer 2 and 3: treams' own kernel tests use 1e-9
    "sw": Tol(RTOL_DEFAULT, ATOL_ZERO),
    "cw": Tol(RTOL_DEFAULT, ATOL_ZERO),
    "pw": Tol(RTOL_DEFAULT, ATOL_ZERO),
    "coeffs": Tol(RTOL_DEFAULT, ATOL_ZERO),
    "core": Tol(RTOL_DEFAULT, ATOL_ZERO),
}


def tol(module: str) -> dict[str, float]:
    """Return ``{"rtol": ..., "atol": ...}`` for ``module`` (ADR-004).

    Looks up ``module`` in ``TOLERANCES`` and falls back to parent packages, so
    ``tol("special.bessel.sph")`` uses the ``"special.bessel"`` entry.

    Usage::

        assert_allclose_c(actual, expected, **tol("special.bessel"))
    """
    key = module.removeprefix("treax.")
    while key:
        if key in TOLERANCES:
            return TOLERANCES[key]._asdict()
        key = key.rpartition(".")[0]
    raise KeyError(f"no tolerance defined for module {module!r}")


def golden_dir() -> Path:
    """Directory of the golden data.

    ``$TREAX_GOLDEN_DIR`` if set, else ``tests/golden`` of the source tree. The test
    suite's conftest sets the variable, so the tests also run against a wheel.
    """
    env = os.environ.get("TREAX_GOLDEN_DIR")
    return (
        Path(env) if env else Path(__file__).resolve().parents[3] / "tests" / "golden"
    )


GOLDEN_DIR = golden_dir()
#: Golden-data size policy: every file in ``tests/golden`` must stay below 1 MB
#: (enforced by ``tests/unit/test_golden_policy.py`` and ``scripts/gen_golden.py``).
MAX_GOLDEN_BYTES = 1_000_000


def assert_allclose_c(actual, desired, rtol=RTOL_TIGHT, atol=ATOL_ZERO, err_msg=""):
    """Assert elementwise closeness for real or complex arrays.

    NaNs must coincide, infinities must coincide (including sign of real and
    imaginary parts). Finite entries satisfy ``|a - d| <= atol + rtol * |d|``.
    """
    a = np.asarray(actual)
    d = np.asarray(desired)
    np.testing.assert_equal(a.shape, d.shape, err_msg=f"shape mismatch {err_msg}")
    np.testing.assert_allclose(
        a, d, rtol=rtol, atol=atol, equal_nan=True, err_msg=err_msg
    )


def load_golden(name: str) -> dict[str, np.ndarray]:
    """Load golden reference data ``tests/golden/<name>.npz`` generated from treams.

    Golden files are produced by ``scripts/gen_golden.py`` (requires the ``oracle``
    extra) so CI does not need treams installed.
    """
    with np.load(golden_dir() / f"{name}.npz") as data:
        return dict(data)


def _identity(f):
    return f


def _jit(f):
    import jax

    return jax.jit(f)


def jit_variants(fn):
    """Parametrize a pytest test over ``variant`` in {no-jit, jit}.

    Usage::

        @jit_variants
        def test_x(variant):
            out = variant(special.car2sph)(r)

    (``chex.variants`` requires ``chex.TestCase``/absltest; this is the pytest
    equivalent.)
    """
    import pytest

    return pytest.mark.parametrize("variant", [_identity, _jit], ids=["nojit", "jit"])(
        fn
    )


from treax.testing._mpmath import mp_reference  # noqa: E402
from treax.testing._transformations import check_transformations  # noqa: E402

__all__ = [
    "ATOL_DIRECT_SUM",
    "ATOL_ZERO",
    "GOLDEN_DIR",
    "MAX_GOLDEN_BYTES",
    "RTOL_DEFAULT",
    "RTOL_LATTICE",
    "RTOL_TIGHT",
    "TOLERANCES",
    "Tol",
    "assert_allclose_c",
    "check_transformations",
    "jit_variants",
    "load_golden",
    "mp_reference",
    "tol",
]
