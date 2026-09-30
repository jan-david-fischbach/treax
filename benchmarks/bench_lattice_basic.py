"""Benchmarks for the lattice helpers (#37 [4.1]) and Ewald zero terms (#38 [4.2]).

* ``lattice.reciprocal``: one evaluation is one 3x3 lattice; baseline treams' gufunc.
* ``lattice.zero3d``: one evaluation is one ``eta``. treams' ``zero3d`` is cdef, so the
  baseline is its formula with ``treams.special.incgamma``.
"""

import numpy as np

from run import Case
from treax import lattice


def _lattices(k, n):
    return (np.random.default_rng(0).normal(size=(k, n, 3, 3)),)


def _reciprocal_treams(a):
    import treams.lattice

    return treams.lattice.reciprocal(a)


def _etas(k, n):
    rng = np.random.default_rng(1)
    return (rng.uniform(0.2, 3, (k, n)) + 1j * rng.uniform(-0.5, 0.5, (k, n)),)


def _zero3d_treams(eta):
    import treams.special

    return treams.special.incgamma(-0.5, -0.5 / (eta * eta)) / (4 * np.pi)


CASES = [
    Case(
        name="lattice.reciprocal",
        make_inputs=_lattices,
        treax_fn=lattice.reciprocal,
        treams_fn=_reciprocal_treams,
        grid=dict(k=[1, 64], n=[1_000, 100_000]),
        quick_grid=dict(k=[1], n=[1_000]),
        evals=lambda k, n: k * n,
    ),
    Case(
        name="lattice.zero3d",
        make_inputs=_etas,
        treax_fn=lattice.zero3d,
        treams_fn=_zero3d_treams,
        grid=dict(k=[1, 64], n=[1_000, 100_000]),
        quick_grid=dict(k=[1], n=[1_000]),
        evals=lambda k, n: k * n,
    ),
]
