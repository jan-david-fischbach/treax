"""Lattice sums (port of treams.lattice). Epic E4.

Planned public API (see docs/PORTING_MAP.md): ``lsumsw``, ``lsumcw`` dispatchers and
``lsumsw{1d,1d_shift,2d,2d_shift,3d}``, ``lsumcw{1d,1d_shift,2d}``, the corresponding
``realsum*``/``recsum*``/``dsum*`` variants, and lattice geometry helpers (``area``,
``volume``, ``reciprocal``, ``cube``, ``cubeedge``, ``diffr_orders_circle``).

Design (ADR-005, pending spike E1.4): the adaptive shell loops of treams are replaced
by a static, host-precomputed point set with masking; all (l, m) and the leading ``K``
axis are evaluated in one vectorised pass.
"""
