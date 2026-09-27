"""Benchmarks for the spherical Bessel/Hankel order tables (#22 [2.5]).

Evaluations are counted per (element, order): a table call with `n` arguments and
`lmax` produces `n * (lmax + 1)` values. The treams baseline evaluates the same values
with its ufuncs (AMOS), broadcasting the orders against the arguments.
"""

import numpy as np

from run import Case
from treax import special


def _args(k, n, lmax):
    """`k` batches of `n` complex arguments with |z| in [0.1, 100], |Im z| <= 10."""
    rng = np.random.default_rng(0)
    z = rng.uniform(0.1, 100, (k, n)) + 1j * rng.uniform(-10, 10, (k, n))
    return (lmax, z)


def _treams(fname):
    def f(lmax, z):
        import treams.special

        return getattr(treams.special, fname)(np.arange(lmax + 1), z[..., None])

    return f


def _evals(k, n, lmax):
    return k * n * (lmax + 1)


_GRID = dict(k=[1, 64], n=[100, 10_000], lmax=[10, 50])
_QUICK = dict(k=[1, 64], n=[1_000], lmax=[10])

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
    for name in ["spherical_jn", "spherical_hankel1", "spherical_hankel1_d"]
]
