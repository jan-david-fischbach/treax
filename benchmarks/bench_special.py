import numpy as np

from run import Case
from treax import special


def _points(k, n):
    """`k` batches of `n` random Cartesian points, shape (k, n, 3)."""
    return (np.random.default_rng(0).normal(size=(k, n, 3)),)


def _treams_car2sph(r):
    import treams

    return treams.special.car2sph(r)


def _treams_sph2car(r):
    import treams

    return treams.special.sph2car(r)


def _evals(k, n):
    return k * n  # one coordinate transform per point


_GRID = dict(k=[1, 64], n=[1_000, 100_000])
_QUICK = dict(k=[1, 64], n=[1_000])

CASES = [
    Case(
        name="special.car2sph",
        make_inputs=_points,
        treax_fn=special.car2sph,
        treams_fn=_treams_car2sph,
        grid=_GRID,
        quick_grid=_QUICK,
        evals=_evals,
    ),
    Case(
        name="special.sph2car",
        make_inputs=_points,
        treax_fn=special.sph2car,
        treams_fn=_treams_sph2car,
        grid=_GRID,
        quick_grid=_QUICK,
        evals=_evals,
    ),
]
