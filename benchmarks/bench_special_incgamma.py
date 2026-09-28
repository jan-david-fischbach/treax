"""Benchmarks for the incomplete gamma order table (#21 [2.4]).

Evaluations are counted per (element, order): a table call over `n` arguments and
orders `nmin..nmax` produces `n * (nmax - nmin + 1)` values. The treams baseline
evaluates the same values with its ufunc (per-element recursion from n = 0 or 1/2).
"""

import numpy as np

from run import Case
from treax import special

_NMIN, _NMAX = -12, 3  # matches the lattice sums' range (n in [-lmax-1, 1])


def _args(k, n):
    """`k` batches of `n` complex arguments, |z| log-uniform in [1e-2, 1e2], all
    quadrants, mixing the series, continued fraction and top-series regions.
    """
    rng = np.random.default_rng(0)
    r = np.exp(rng.uniform(np.log(1e-2), np.log(1e2), (k, n)))
    return (r * np.exp(1j * rng.uniform(-np.pi, np.pi, (k, n))),)


def _treams(half):
    def f(z):
        import treams.special

        orders = np.arange(_NMIN, _NMAX + 1) + (0.5 if half else 0.0)
        return treams.special.incgamma(orders, z[..., None])

    return f


def _evals(k, n):
    return k * n * (_NMAX - _NMIN + 1)


_GRID = dict(k=[1, 64], n=[1_000, 100_000])
_QUICK = dict(k=[1, 64], n=[1_000])

CASES = [
    Case(
        name=f"special.incgamma_table[{'half' if half else 'int'}]",
        make_inputs=_args,
        treax_fn=lambda z, half=half: special.incgamma_table(
            _NMIN, _NMAX, z, half=half
        ),
        treams_fn=_treams(half),
        grid=_GRID,
        quick_grid=_QUICK,
        evals=_evals,
        treams_max_evals=5_000_000,
    )
    for half in (False, True)
]
