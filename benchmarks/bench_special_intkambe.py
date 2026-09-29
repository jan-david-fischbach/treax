"""Benchmarks for the Kambe integral order table (#27 [2.10]).

Evaluations are counted per (element, order): a table call with `n` arguments and
orders `-nord .. nord` produces `n * (2 nord + 1)` values. The treams baseline
broadcasts its `intkambe` ufunc over the same orders. The arguments stay where treams
is accurate (Re(z eta) >= 0, 0.45 <= |eta| <= 0.9, docs/treams_discrepancies.md D4,
D23, D24).
"""

import numpy as np

from run import Case
from treax import special


def _args(k, n, nord):
    rng = np.random.default_rng(0)
    z = rng.uniform(0.1, 8, (k, n)) * np.exp(1j * rng.uniform(-1.2, 1.2, (k, n)))
    eta = rng.uniform(0.45, 0.9, (k, n)) * np.exp(1j * rng.uniform(-0.3, 0.3, (k, n)))
    eta = np.where(np.real(z * eta) >= 0, eta, np.abs(eta))
    return (nord, z, eta)


def _treax(nord, z, eta):
    return special.intkambe_table(-nord, nord, z, eta)


def _treams(nord, z, eta):
    import treams.special

    n = np.arange(-nord, nord + 1)
    return treams.special.intkambe(n, z[..., None], eta[..., None])


def _evals(k, n, nord):
    return k * n * (2 * nord + 1)


CASES = [
    Case(
        name="special.intkambe_table",
        make_inputs=_args,
        treax_fn=_treax,
        treams_fn=_treams,
        grid=dict(k=[1, 64], n=[100, 10_000], nord=[5, 20]),
        quick_grid=dict(k=[1], n=[1_000], nord=[10]),
        static_argnums=(0,),
        evals=_evals,
        treams_max_evals=5_000_000,
    )
]
