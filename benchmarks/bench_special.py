import numpy as np

from run import Case
from treax import special


def _car(n):
    return (np.random.default_rng(0).normal(size=(n, 3)),)


def _treams_car2sph(r):
    import treams

    return treams.special.car2sph(r)


CASES = [
    Case(
        name="special.car2sph",
        make_inputs=_car,
        treax_fn=special.car2sph,
        treams_fn=_treams_car2sph,
        sizes=[1_000, 1_000_000],
        quick_sizes=[1_000],
    ),
]
