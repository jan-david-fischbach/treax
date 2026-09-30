"""Lattice sums (port of treams.lattice). Epic E4.

Planned public API (see docs/PORTING_MAP.md): ``lsumsw``, ``lsumcw`` dispatchers and
``lsumsw{1d,1d_shift,2d,2d_shift,3d}``, ``lsumcw{1d,1d_shift,2d}``, the corresponding
``realsum*``/``recsum*``/``dsum*`` variants.

Available: lattice geometry helpers (``area``, ``volume``, ``reciprocal``, ``cube``,
``cubeedge``, ``diffr_orders_circle``, #37), the Ewald splitting parameter
``ewald_eta`` and the zero-point terms ``zero2d``, ``zero3d`` (#38).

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

__all__ = [
    "area",
    "cube",
    "cubeedge",
    "diffr_orders_circle",
    "ewald_eta",
    "reciprocal",
    "volume",
    "zero2d",
    "zero3d",
]
