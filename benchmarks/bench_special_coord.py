"""Benchmarks for the vector-basis transforms (#29 [2.12]).

One evaluation is one transformed 3-vector. The treams baseline is its gufunc.
"""

import numpy as np

from run import Case
from treax import special


def _args(k, n):
    rng = np.random.default_rng(0)
    vec = rng.normal(size=(k, n, 3)) + 1j * rng.normal(size=(k, n, 3))
    return (vec, rng.normal(size=(n, 3)))


def _treams(vec, pos):
    import treams.special

    return treams.special.vcar2sph(vec, pos)


CASES = [
    Case(
        name="special.vcar2sph",
        make_inputs=_args,
        treax_fn=special.vcar2sph,
        treams_fn=_treams,
        grid=dict(k=[1, 64], n=[1_000, 100_000]),
        quick_grid=dict(k=[1], n=[10_000]),
        evals=lambda k, n: k * n,
    )
]
