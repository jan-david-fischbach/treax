"""Benchmarks for associated Legendre / spherical harmonic tables (#24 [2.7]).

Evaluations are counted as full table entries: a table call with `n` arguments and
`lmax` produces `n * (lmax + 1) * (2 lmax + 1)` values (most of them 0 for `|m| > l`,
same convention as treams' own ufuncs, which are evaluated at every `(l, m)` pair
too). The treams baseline broadcasts its `lpmv`/`sph_harm`/`pi_fun`/`tau_fun` ufuncs
over the same `(l, m)` grid.
"""

import numpy as np

from run import Case
from treax import special


def _args(k, n, lmax):
    """`k` batches of `n` complex arguments, |Re x|, |Im x| <= 3 (well off the unit
    circle branch cut, exercising the general recurrence)."""
    rng = np.random.default_rng(0)
    return (lmax, rng.uniform(-3, 3, (k, n)) + 1j * rng.uniform(-3, 3, (k, n)))


def _args_sph(k, n, lmax):
    rng = np.random.default_rng(0)
    phi = rng.uniform(-np.pi, np.pi, (k, n))
    theta = rng.uniform(0, np.pi, (k, n))
    return (lmax, phi, theta)


def _treams_x_fn(fname, arg_order):
    def f(lmax, x):
        import treams.special as sp

        l = np.arange(lmax + 1)[:, None]  # noqa: E741
        m = np.arange(-lmax, lmax + 1)[None, :]
        a = x[..., None, None]
        args = (m, l, a) if arg_order == "mlx" else (l, m, a)
        return getattr(sp, fname)(*args)

    return f


def _treams_sph_harm(lmax, phi, theta):
    import treams.special as sp

    l = np.arange(lmax + 1)[:, None]  # noqa: E741
    m = np.arange(-lmax, lmax + 1)[None, :]
    return sp.sph_harm(m, l, phi[..., None, None], theta[..., None, None])


def _evals(k, n, lmax):
    return k * n * (lmax + 1) * (2 * lmax + 1)


# Table size is O(k * n * lmax^2) (both l and m axes), unlike the O(k * n * lmax)
# spherical Bessel tables, so lmax and n are kept smaller to stay under ~1 GiB per
# grid point (k=16, n=4000, lmax=20 -> 16 * 4000 * 21 * 41 * 16 B ~= 0.9 GiB).
_GRID = dict(k=[1, 16], n=[100, 4_000], lmax=[5, 20])
_QUICK = dict(k=[1, 16], n=[1_000], lmax=[5])

CASES = [
    Case(
        name="special.lpmv_table",
        make_inputs=_args,
        treax_fn=special.lpmv_table,
        treams_fn=_treams_x_fn("lpmv", "mlx"),
        grid=_GRID,
        quick_grid=_QUICK,
        static_argnums=(0,),
        evals=_evals,
        treams_max_evals=5_000_000,
    ),
    Case(
        name="special.pi_fun_table",
        make_inputs=_args,
        treax_fn=special.pi_fun_table,
        treams_fn=_treams_x_fn("pi_fun", "lmx"),
        grid=_GRID,
        quick_grid=_QUICK,
        static_argnums=(0,),
        evals=_evals,
        treams_max_evals=5_000_000,
    ),
    Case(
        name="special.tau_fun_table",
        make_inputs=_args,
        treax_fn=special.tau_fun_table,
        treams_fn=_treams_x_fn("tau_fun", "lmx"),
        grid=_GRID,
        quick_grid=_QUICK,
        static_argnums=(0,),
        evals=_evals,
        treams_max_evals=5_000_000,
    ),
    Case(
        name="special.sph_harm_table",
        make_inputs=_args_sph,
        treax_fn=special.sph_harm_table,
        treams_fn=_treams_sph_harm,
        grid=_GRID,
        quick_grid=_QUICK,
        static_argnums=(0,),
        evals=_evals,
        treams_max_evals=5_000_000,
    ),
]
