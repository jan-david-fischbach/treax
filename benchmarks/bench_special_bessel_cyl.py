"""Benchmarks for the cylindrical Bessel/Hankel order tables (#23 [2.6]).

Evaluations are counted per (element, order): a table call with `n` arguments and
`mmax` produces `n * (2 * mmax + 1)` values (orders -mmax .. mmax). The treams
baseline evaluates the same values with its ufuncs (AMOS), broadcasting the orders
against the arguments.
"""

import numpy as np

from run import Case
from treax import special


def _args(k, n, mmax):
    """`k` batches of `n` complex arguments with |z| in [0.1, 100], |Im z| <= 10."""
    rng = np.random.default_rng(0)
    z = rng.uniform(0.1, 100, (k, n)) + 1j * rng.uniform(-10, 10, (k, n))
    return (mmax, z)


def _treams(fname):
    def f(mmax, z):
        import treams.special

        m = np.arange(-mmax, mmax + 1)
        return getattr(treams.special, fname)(m, z[..., None])

    return f


def _evals(k, n, mmax):
    return k * n * (2 * mmax + 1)


_GRID = dict(k=[1, 64], n=[100, 10_000], mmax=[10, 50])
_QUICK = dict(k=[1, 64], n=[1_000], mmax=[10])

CASES = [
    Case(
        name=f"special.{name}_table",
        make_inputs=_args,
        treax_fn=getattr(special, f"{name}_table"),
        treams_fn=_treams(name),
        grid=_GRID,
        quick_grid=_QUICK,
        static_argnums=(0,),
        evals=_evals,
        treams_max_evals=5_000_000,
    )
    for name in ["jv", "hankel1", "hankel1_d"]
]
