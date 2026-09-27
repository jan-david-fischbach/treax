"""Testing utilities: tolerance policy, complex comparisons and golden data.

Tolerance policy (ADR-004, draft):

* ``RTOL_TIGHT = 1e-12``: default when comparing against treams for smooth regions.
* ``RTOL_DEFAULT = 1e-9``: the tolerance treams itself uses in most special-function
  tests (tests/unit/test_special.py); use when treams' own accuracy is the limit.
* ``RTOL_LATTICE = 1e-6``: lattice sums (treams stops at an absolute 1e-10 change).
* ``ATOL_ZERO = 4e-14``: absolute floor for values that should vanish (treams' EPSSQ).

Use the tightest tolerance that passes and document any loosening in the test.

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

from pathlib import Path

import numpy as np

RTOL_TIGHT = 1e-12
RTOL_DEFAULT = 1e-9
RTOL_LATTICE = 1e-6
ATOL_ZERO = 4e-14

GOLDEN_DIR = Path(__file__).resolve().parents[3] / "tests" / "golden"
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
    with np.load(GOLDEN_DIR / f"{name}.npz") as data:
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
    "ATOL_ZERO",
    "GOLDEN_DIR",
    "MAX_GOLDEN_BYTES",
    "RTOL_DEFAULT",
    "RTOL_LATTICE",
    "RTOL_TIGHT",
    "assert_allclose_c",
    "check_transformations",
    "jit_variants",
    "load_golden",
    "mp_reference",
]
