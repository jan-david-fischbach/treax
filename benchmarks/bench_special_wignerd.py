"""Benchmarks for the Wigner small-d order table (#26 [2.9]).

Evaluations are counted as full table entries: a table call with `n` angles and
`lmax` produces `n * (lmax + 1) * (2 lmax + 1)^2` values (including the zeros for
`|m|, |k| > l`, as treams' ufunc broadcast over the same grid).
"""

import numpy as np

from run import Case
from treax import special


def _args(k, n, lmax):
    rng = np.random.default_rng(0)
    return (lmax, rng.uniform(-np.pi, np.pi, (k, n)))


def _treams(lmax, theta):
    import treams.special

    l = np.arange(lmax + 1)[:, None, None]  # noqa: E741
    m = np.arange(-lmax, lmax + 1)[:, None]
    return treams.special.wignersmalld(l, m, m.T, theta[..., None, None, None])


def _evals(k, n, lmax):
    return k * n * (lmax + 1) * (2 * lmax + 1) ** 2


CASES = [
    Case(
        name="special.wignersmalld_table",
        make_inputs=_args,
        treax_fn=special.wignersmalld_table,
        treams_fn=_treams,
        grid=dict(k=[1, 16], n=[10, 1_000], lmax=[6, 20]),
        quick_grid=dict(k=[1], n=[100], lmax=[6]),
        static_argnums=(0,),
        evals=_evals,
        treams_max_evals=10_000_000,
    )
]
