r"""Global configuration (port of treams/config.pyx, with the treaaams branch cuts).

The branch cuts and the regularization of the reduced incomplete gamma function follow
`treaaams <https://github.com/jan-david-fischbach/treaaams>`_ (``config.pyx``), the
derivative of treams for complex frequencies. The defaults reproduce treams;
:func:`complex_frequency` selects the values of treaaams, which continue the T-matrices
analytically from the real axis into the lower half of the complex frequency plane
(resonances). Angles are in radians.

The values are read when a function is traced: in your own jitted programs set them
before the first call (or clear the caches with ``jax.clear_caches()``). treax's own
jitted kernels take them (:func:`snapshot`) as static arguments, so a change takes
effect at their next call.

Two angle conventions are in use, as in treaaams:

* ``BRANCH_CUT_SQRT_KZ`` (:func:`treax.misc.angled_sqrt`, treaaams ``misc.py``): the
  cut of :math:`\sqrt{k^2 - k_x^2 - k_y^2}` lies along ``arg = -BRANCH_CUT_SQRT_KZ``
  of the radicand; ``None`` is treams' principal root, negated to ``Im >= 0``.
* the others (:func:`treax.special.angled_cpow`, treaaams ``special/_misc.pyx``): the
  cut lies along ``arg = angle`` of the argument. ``-pi`` is the principal branch of
  the powers and roots, ``pi`` the principal branch of the incomplete gamma function.
"""

import math

POLTYPE = "helicity"
"""Default polarization type: ``"helicity"`` or ``"parity"``."""

BRANCH_CUT_SQRT_KZ = None
"""Cut of ``misc.wave_vec_z`` (``Material.kzs``/``krhos``); treaaams: ``pi / 2``."""

BRANCH_CUT_INCGAMMA = math.pi
"""Cut of ``special.incgamma`` (half-integer orders); treaaams: ``pi / 2``."""

BRANCH_CUT_CPOW = -math.pi
"""Cut of ``(-z)^n`` in the reduced incomplete gamma function of the Ewald sums;
treaaams: ``-pi / 2``."""

BRANCH_CUT_SQRT_MIE_N = -math.pi
"""Cut of the refractive index ``sqrt(eps mu)`` in the sphere Mie coefficients and of
``k_rho`` in the cylinder Mie coefficients; treaaams: ``-pi``."""

BRANCH_CUT_SQRT_MIE_Z = -math.pi
"""Cut of the impedance ``sqrt(mu / eps)`` in the sphere Mie coefficients; treaaams:
``-pi``."""

SINGULARITY_REDINCGAMMA = 1e-7
"""Value of the regularized singularity of the reduced incomplete gamma function at
``z = 0`` (treams' ``singularity``; smaller is stronger)."""

SINGULARITY_THRESH_REDINCGAMMA = 1e-12
"""``|z|^2`` below which the reduced incomplete gamma function takes its regularized
value at ``z = 0``."""

_TREAMS = {
    "BRANCH_CUT_SQRT_KZ": None,
    "BRANCH_CUT_INCGAMMA": math.pi,
    "BRANCH_CUT_CPOW": -math.pi,
    "BRANCH_CUT_SQRT_MIE_N": -math.pi,
    "BRANCH_CUT_SQRT_MIE_Z": -math.pi,
}
_TREAAAMS = {
    "BRANCH_CUT_SQRT_KZ": 0.5 * math.pi,
    "BRANCH_CUT_INCGAMMA": 0.5 * math.pi,
    "BRANCH_CUT_CPOW": -0.5 * math.pi,
    "BRANCH_CUT_SQRT_MIE_N": -math.pi,
    "BRANCH_CUT_SQRT_MIE_Z": -math.pi,
}


def snapshot() -> tuple:
    """All branch cut settings, hashable (a static argument of jitted kernels)."""
    return (
        BRANCH_CUT_SQRT_KZ, BRANCH_CUT_INCGAMMA, BRANCH_CUT_CPOW, BRANCH_CUT_SQRT_MIE_N,
        BRANCH_CUT_SQRT_MIE_Z, SINGULARITY_REDINCGAMMA, SINGULARITY_THRESH_REDINCGAMMA,
    )  # fmt: skip


def complex_frequency(enable: bool = True) -> None:
    """Select the branch cuts of treaaams (``True``) or restore treams' (``False``)."""
    globals().update(_TREAAAMS if enable else _TREAMS)


# setters with the names of treaaams' config module


def set_BRANCH_CUT_SQRT_KZ(val):  # noqa: N802
    global BRANCH_CUT_SQRT_KZ
    BRANCH_CUT_SQRT_KZ = val


def set_BRANCH_CUT_INCGAMMA(val):  # noqa: N802
    global BRANCH_CUT_INCGAMMA
    BRANCH_CUT_INCGAMMA = val


def set_BRANCH_CUT_CPOW(val):  # noqa: N802
    global BRANCH_CUT_CPOW
    BRANCH_CUT_CPOW = val


def set_BRANCH_CUT_SQRT_MIE_N(val):  # noqa: N802
    global BRANCH_CUT_SQRT_MIE_N
    BRANCH_CUT_SQRT_MIE_N = val


def set_BRANCH_CUT_SQRT_MIE_Z(val):  # noqa: N802
    global BRANCH_CUT_SQRT_MIE_Z
    BRANCH_CUT_SQRT_MIE_Z = val


def set_SINGULARITY_REDINCGAMMA(val):  # noqa: N802
    global SINGULARITY_REDINCGAMMA
    SINGULARITY_REDINCGAMMA = val


def set_SINGULARITY_THRESH_REDINCGAMMA(val):  # noqa: N802
    global SINGULARITY_THRESH_REDINCGAMMA
    SINGULARITY_THRESH_REDINCGAMMA = val
