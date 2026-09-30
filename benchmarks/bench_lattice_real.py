"""Benchmarks for the real- and reciprocal-space Ewald sums (#39 [4.3], #40 [4.4]).

One evaluation is one wave number with all modes up to ``lmax``. The treams baseline
is its gufunc broadcast over the modes and wave numbers (automatic ``eta``, adaptive
shells). treax uses the host pre-pass for the shell count: it runs in ``make_inputs``
(under ``jit`` a traced ``k`` would fall back to treams' maximal cube) and the shell
count is a static argument, so the compile and run columns are the kernel alone.
"""

import numpy as np

from run import Case
from treax import lattice

A3 = np.array([[1.0, 0.2, 0], [0.1, 1.3, 0], [0, 0.3, 0.9]])
A2 = A3[:2, :2]


def _nshells(dim, lmax, ks, a, r, order0):
    eta = lattice.ewald_eta(0, ks, a, dim)
    return lattice._real._real_nshells(dim, lmax, ks, a, r, eta, order0)


def _args3(k, lmax):
    ks = np.linspace(0.5, 5, k)
    kpar, r = np.array([0.1, 0.2, 0.3]), np.array([0.2, 0.1, 0.35])
    return (lmax, _nshells(3, lmax, ks, A3, r, 0), ks, kpar, A3, r)


def _args2(k, lmax):
    ks = np.linspace(0.5, 5, k)
    kpar, r = np.array([0.1, 0.2]), np.array([0.2, 0.1])
    return (lmax, _nshells(2, lmax, ks, A2, r, -1), ks, kpar, A2, r)


def _treax3(lmax, n, ks, kpar, a, r):
    return lattice.realsumsw3d_table(lmax, ks, kpar, a, r, nshells=n)


def _treax2(lmax, n, ks, kpar, a, r):
    return lattice.realsumcw2d_table(lmax, ks, kpar, a, r, nshells=n)


def _rec_args3(k, lmax):
    from treax.lattice import _reciprocal

    ks = np.linspace(0.5, 5, k)
    kpar, r = np.array([0.1, 0.2, 0.3]), np.array([0.2, 0.1, 0.35])
    eta = lattice.ewald_eta(0, ks, A3, 3)
    return (lmax, _reciprocal._rec_nshells(3, lmax, ks, kpar, A3, eta), ks, kpar, A3, r)


def _rec_treax3(lmax, n, ks, kpar, a, r):
    return lattice.recsumsw3d_table(lmax, ks, kpar, a, r, nshells=n)


def _rec_treams3(lmax, n, ks, kpar, a, r):
    import treams.lattice as la

    ls = np.arange(lmax + 1)[:, None]
    ms = np.arange(-lmax, lmax + 1)[None, :]
    ok = np.abs(ms) <= ls
    return la.recsumsw3d(ls, np.where(ok, ms, 0), ks[:, None, None], kpar, a, r, 0)


def _shift_args2(k, lmax):
    from treax.lattice import _reciprocal

    ks = np.linspace(0.5, 5, k)
    kpar, r = np.array([0.1, 0.2]), np.array([0.2, 0.1, 0.3])
    eta = lattice.ewald_eta(0, ks, A2, 2)
    return (lmax, _reciprocal._rec_nshells(2, lmax, ks, kpar, A2, eta), ks, kpar, A2, r)


def _shift_treax2(lmax, n, ks, kpar, a, r):
    return lattice.recsumsw2d_shift_table(lmax, ks, kpar, a, r, nshells=n)


def _shift_treams2(lmax, n, ks, kpar, a, r):
    import treams.lattice as la

    ls = np.arange(lmax + 1)[:, None]
    ms = np.arange(-lmax, lmax + 1)[None, :]
    ok = np.abs(ms) <= ls
    m = np.where(ok, ms, 0)
    return la.recsumsw2d_shift(ls, m, ks[:, None, None], kpar, a, r, 0)


def _lsum_args(k, lmax):
    from treax.lattice import _reciprocal

    ks = np.linspace(0.5, 5, k)
    kpar, r = np.array([0.1, 0.2, 0.3]), np.array([0.2, 0.1, 0.35])
    eta = lattice.ewald_eta(0, ks, A3, 3)
    n_real = lattice._real._real_nshells(3, lmax, ks, A3, r[None], eta, 0)
    n_rec = _reciprocal._rec_nshells(3, lmax, ks, kpar, A3, eta)
    return (lmax, max(n_real, n_rec), ks, kpar, A3, r)


def _lsum_treax3(lmax, n, ks, kpar, a, r):
    return lattice.lsumsw3d_table(lmax, ks, kpar, a, r, nshells=n)


def _lsum_treams3(lmax, n, ks, kpar, a, r):
    import treams.lattice as la

    ls = np.arange(lmax + 1)[:, None]
    ms = np.arange(-lmax, lmax + 1)[None, :]
    m = np.where(np.abs(ms) <= ls, ms, 0)
    return la.lsumsw3d(ls, m, ks[:, None, None], kpar, a, r, 0)


def _treams3(lmax, n, ks, kpar, a, r):
    import treams.lattice as la

    ls = np.arange(lmax + 1)[:, None]
    ms = np.arange(-lmax, lmax + 1)[None, :]
    ok = np.abs(ms) <= ls
    return la.realsumsw3d(ls, np.where(ok, ms, 0), ks[:, None, None], kpar, a, r, 0)


def _treams2(lmax, n, ks, kpar, a, r):
    import treams.lattice as la

    ls = np.arange(-lmax, lmax + 1)
    return la.realsumcw2d(ls, ks[:, None], kpar, a, r, 0)


CASES = [
    Case(
        name="lattice.realsumsw3d_table",
        make_inputs=_args3,
        treax_fn=_treax3,
        treams_fn=_treams3,
        grid=dict(k=[1, 64], lmax=[3, 8]),
        quick_grid=dict(k=[1], lmax=[3]),
        static_argnums=(0, 1),
        evals=lambda k, lmax: k,
    ),
    Case(
        name="lattice.realsumcw2d_table",
        make_inputs=_args2,
        treax_fn=_treax2,
        treams_fn=_treams2,
        grid=dict(k=[1, 64], lmax=[3, 8]),
        quick_grid=dict(k=[1], lmax=[3]),
        static_argnums=(0, 1),
        evals=lambda k, lmax: k,
    ),
    Case(
        name="lattice.recsumsw3d_table",
        make_inputs=_rec_args3,
        treax_fn=_rec_treax3,
        treams_fn=_rec_treams3,
        grid=dict(k=[1, 64], lmax=[3, 8]),
        quick_grid=dict(k=[1], lmax=[3]),
        static_argnums=(0, 1),
        evals=lambda k, lmax: k,
    ),
    Case(
        name="lattice.recsumsw2d_shift_table",
        make_inputs=_shift_args2,
        treax_fn=_shift_treax2,
        treams_fn=_shift_treams2,
        grid=dict(k=[1, 64], lmax=[3, 8]),
        quick_grid=dict(k=[1], lmax=[3]),
        static_argnums=(0, 1),
        evals=lambda k, lmax: k,
    ),
    Case(
        name="lattice.lsumsw3d_table",
        make_inputs=_lsum_args,
        treax_fn=_lsum_treax3,
        treams_fn=_lsum_treams3,
        grid=dict(k=[1, 16, 256], lmax=[4]),
        quick_grid=dict(k=[1], lmax=[4]),
        static_argnums=(0, 1),
        evals=lambda k, lmax: k,
        treams_max_evals=256,
    ),
]
