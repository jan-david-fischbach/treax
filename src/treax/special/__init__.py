"""Special functions (layer 0 and layer 1 of the port).

Port of ``treams.special``. See ``docs/PORTING_MAP.md`` for the mapping of each
function to its treams source and GitHub issue.

Conventions (ADR-001):

* The wavenumber-carrying argument (``k``, ``kr``, ``x`` ...) may carry a leading batch
  axis ``K``; all functions broadcast elementwise over leading axes.
* Order-dependent functions are provided as *order tables*: ``f_table(nmax, z)``
  returns shape ``(*z.shape, nmax + 1)`` (see ADR-002, pending spike #E1.1).
* Integer orders/degrees (l, m, ...) that determine shapes are static Python ints or
  host NumPy arrays; continuous arguments are JAX arrays.
"""

from treax.special._bessel_cyl import (
    hankel1,
    hankel1_d,
    hankel1_d_table,
    hankel1_table,
    hankel2,
    hankel2_d,
    hankel2_d_table,
    hankel2_table,
    jv,
    jv_d,
    jv_d_table,
    jv_table,
    yv,
    yv_d,
    yv_d_table,
    yv_table,
)
from treax.special._bessel_sph import (
    spherical_hankel1,
    spherical_hankel1_d,
    spherical_hankel1_d_table,
    spherical_hankel1_table,
    spherical_hankel2,
    spherical_hankel2_d,
    spherical_hankel2_d_table,
    spherical_hankel2_table,
    spherical_jn,
    spherical_jn_d,
    spherical_jn_d_table,
    spherical_jn_table,
    spherical_yn,
    spherical_yn_d,
    spherical_yn_d_table,
    spherical_yn_table,
)
from treax.special._coord import car2sph, sph2car
from treax.special._erf import erfc, wofz
from treax.special._expint import exp1
from treax.special._integrals import incgamma, incgamma_table
from treax.special._legendre import (
    lpmv,
    lpmv_table,
    pi_fun,
    pi_fun_table,
    sph_harm,
    sph_harm_table,
    tau_fun,
    tau_fun_table,
)
from treax.special._misc import (
    csqrt,
    factorial_ratio_sqrt,
    ipow,
    minusonepow,
    safe_div,
    safe_where,
)
from treax.special._wigner3j import (
    Wigner3jCOO,
    wigner3j,
    wigner3j_j3,
    wigner3j_sparse,
    wigner3j_table,
)
from treax.special._wignerd import (
    wignerd,
    wignerd_table,
    wignersmalld,
    wignersmalld_table,
)

__all__ = [
    "car2sph",
    "csqrt",
    "erfc",
    "exp1",
    "factorial_ratio_sqrt",
    "hankel1",
    "hankel1_d",
    "hankel1_d_table",
    "hankel1_table",
    "hankel2",
    "hankel2_d",
    "hankel2_d_table",
    "hankel2_table",
    "incgamma",
    "incgamma_table",
    "ipow",
    "jv",
    "jv_d",
    "jv_d_table",
    "jv_table",
    "lpmv",
    "lpmv_table",
    "minusonepow",
    "pi_fun",
    "pi_fun_table",
    "safe_div",
    "safe_where",
    "sph2car",
    "sph_harm",
    "sph_harm_table",
    "spherical_hankel1",
    "spherical_hankel1_d",
    "spherical_hankel1_d_table",
    "spherical_hankel1_table",
    "spherical_hankel2",
    "spherical_hankel2_d",
    "spherical_hankel2_d_table",
    "spherical_hankel2_table",
    "spherical_jn",
    "spherical_jn_d",
    "spherical_jn_d_table",
    "spherical_jn_table",
    "spherical_yn",
    "spherical_yn_d",
    "spherical_yn_d_table",
    "spherical_yn_table",
    "tau_fun",
    "tau_fun_table",
    "wigner3j",
    "wigner3j_j3",
    "wigner3j_sparse",
    "wigner3j_table",
    "Wigner3jCOO",
    "wignerd",
    "wignerd_table",
    "wignersmalld",
    "wignersmalld_table",
    "wofz",
    "yv",
    "yv_d",
    "yv_d_table",
    "yv_table",
]
