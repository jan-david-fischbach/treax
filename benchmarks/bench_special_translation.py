"""Benchmarks for the VSW translation tables (#34 [3.5]).

One evaluation is one matrix element: a call with ``k`` wave numbers, ``p`` particle
pairs and ``lmax`` gives ``k * p * N^2`` elements, ``N = lmax (lmax + 2)``. The treams
baseline broadcasts its ``tl_vsw_A`` ufunc over the same mode grid.
"""

import numpy as np

from run import Case
from treax import special


def _args(k, p, lmax):
    rng = np.random.default_rng(0)
    kr = rng.uniform(1, 20, (k, p)) + 0.01j
    return (lmax, kr, rng.uniform(0, np.pi, p), rng.uniform(-np.pi, np.pi, p))


def _treams(lmax, kr, theta, phi):
    import treams.special

    lv, mv = special.vsw_modes(lmax)
    b = (..., None, None)
    return treams.special.tl_vsw_A(
        lv[:, None], mv[:, None], lv[None, :], mv[None, :], kr[b], theta[b], phi[b]
    )


def _evals(k, p, lmax):
    return k * p * (lmax * (lmax + 2)) ** 2


CASES = [
    Case(
        name="special.tl_vsw_A_table",
        make_inputs=_args,
        treax_fn=special.tl_vsw_A_table,
        treams_fn=_treams,
        grid=dict(k=[1, 100], p=[1, 100], lmax=[3, 6, 10]),
        quick_grid=dict(k=[1], p=[10], lmax=[3]),
        static_argnums=(0,),
        evals=_evals,
        treams_max_evals=2_000_000,
    )
]
