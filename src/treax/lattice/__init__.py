"""Lattice sums (port of treams.lattice). Epic E4.

Planned public API (see docs/PORTING_MAP.md): ``lsumsw``, ``lsumcw`` dispatchers and
``lsumsw{1d,1d_shift,2d,2d_shift,3d}``, ``lsumcw{1d,1d_shift,2d}``, the corresponding
``realsum*``/``recsum*``/``dsum*`` variants.

Available: lattice geometry helpers (``area``, ``volume``, ``reciprocal``, ``cube``,
``cubeedge``, ``diffr_orders_circle``, #37), the Ewald splitting parameter
``ewald_eta`` and the zero-point terms ``zero2d``, ``zero3d`` (#38), the real-space
sums ``realsum*_table`` (#39), the reciprocal-space sums ``recsum*_table`` (#40),
and their assembly ``lsum*`` with treams' signatures and dispatchers (#41).

Design (ADR-005): the adaptive shell loops of treams are replaced by a static,
host-precomputed point set with masking; all (l, m) and the leading ``K`` axis are
evaluated in one vectorised pass.
"""

from ._ewald import ewald_eta, zero2d, zero3d
from ._geometry import (
    area,
    cube,
    cubeedge,
    diffr_orders_circle,
    reciprocal,
    volume,
)
from ._real import (
    realsumcw1d_shift_table,
    realsumcw1d_table,
    realsumcw2d_table,
    realsumsw1d_shift_table,
    realsumsw1d_table,
    realsumsw2d_shift_table,
    realsumsw2d_table,
    realsumsw3d_table,
)
from ._reciprocal import (
    recsumcw1d_shift_table,
    recsumcw1d_table,
    recsumcw2d_table,
    recsumsw1d_shift_table,
    recsumsw1d_table,
    recsumsw2d_shift_table,
    recsumsw2d_table,
    recsumsw3d_table,
)

__all__ = [
    "area",
    "cube",
    "cubeedge",
    "diffr_orders_circle",
    "ewald_eta",
    "realsumcw1d_shift_table",
    "realsumcw1d_table",
    "realsumcw2d_table",
    "realsumsw1d_shift_table",
    "realsumsw1d_table",
    "realsumsw2d_shift_table",
    "realsumsw2d_table",
    "realsumsw3d_table",
    "reciprocal",
    "recsumcw1d_shift_table",
    "recsumcw1d_table",
    "recsumcw2d_table",
    "recsumsw1d_shift_table",
    "recsumsw1d_table",
    "recsumsw2d_shift_table",
    "recsumsw2d_table",
    "recsumsw3d_table",
    "volume",
    "zero2d",
    "zero3d",
]

# lsum tables, treams-compatible scalar functions and dispatchers (#41), generated in
# _lsum.py
from . import _lsum  # noqa: E402

globals().update({_n: getattr(_lsum, _n) for _n in _lsum.__all__})
__all__ = sorted({*__all__, *_lsum.__all__})

# direct shell sums dsum* (#42), the test oracle of the Ewald sums
from . import _direct  # noqa: E402

globals().update({_n: getattr(_direct, _n) for _n in _direct.__all__})
__all__ = sorted({*__all__, *_direct.__all__})
