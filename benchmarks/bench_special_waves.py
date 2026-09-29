"""Benchmarks for the vector spherical harmonic tables (#30 [3.1]).

Evaluations are counted as table entries: ``n * (lmax + 1) * (2 lmax + 1)`` vectors
per call. The treams baseline broadcasts its ``vsh_X`` gufunc over the same grid.
"""

import numpy as np

from run import Case
from treax import special


def _args(k, n, lmax):
    rng = np.random.default_rng(0)
    return (lmax, rng.uniform(0, np.pi, (k, n)), rng.uniform(-np.pi, np.pi, (k, n)))


def _treams(lmax, theta, phi):
    import treams.special

    l = np.arange(lmax + 1)[:, None]  # noqa: E741
    m = np.arange(-lmax, lmax + 1)[None, :]
    with np.errstate(all="ignore"):
        return treams.special.vsh_X(l, m, theta[..., None, None], phi[..., None, None])


CASES = [
    Case(
        name="special.vsh_X_table",
        make_inputs=_args,
        treax_fn=special.vsh_X_table,
        treams_fn=_treams,
        grid=dict(k=[1, 16], n=[100, 1_000], lmax=[6, 15]),
        quick_grid=dict(k=[1], n=[100], lmax=[6]),
        static_argnums=(0,),
        evals=lambda k, n, lmax: k * n * (lmax + 1) * (2 * lmax + 1),
        treams_max_evals=2_000_000,
    )
]


def _args_vsw(k, p, lmax):
    rng = np.random.default_rng(0)
    kr = rng.uniform(0.5, 20, (k, p)) + 0.1j
    return (lmax, kr, rng.uniform(0, np.pi, p), rng.uniform(-np.pi, np.pi, p))


def _treams_vsw(lmax, kr, theta, phi):
    import treams.special

    l = np.arange(lmax + 1)[:, None]  # noqa: E741
    m = np.arange(-lmax, lmax + 1)[None, :]
    b = (..., None, None)
    with np.errstate(all="ignore"):
        return treams.special.vsw_N(l, m, kr[b], theta[b], phi[b])


CASES.append(
    Case(
        name="special.vsw_N_table",
        make_inputs=_args_vsw,
        treax_fn=special.vsw_N_table,
        treams_fn=_treams_vsw,
        grid=dict(k=[1, 64], p=[100, 1_000], lmax=[6, 15]),
        quick_grid=dict(k=[1], p=[100], lmax=[6]),
        static_argnums=(0,),
        evals=lambda k, p, lmax: k * p * (lmax + 1) * (2 * lmax + 1),
        treams_max_evals=2_000_000,
    )
)


def _args_vcw(k, p, mmax):
    rng = np.random.default_rng(0)
    krr = rng.uniform(0.5, 20, (k, p)) + 0.1j
    kz, phi, z = (rng.uniform(-1, 1, p) for _ in range(3))
    return (mmax, kz, krr, phi, z, 2.0 + 0.01j)


def _treams_vcw(mmax, kz, krr, phi, z, k):
    import treams.special

    m = np.arange(-mmax, mmax + 1)
    b = (..., None)
    return treams.special.vcw_N(kz[b], m, krr[b], phi[b], z[b], k)


CASES.append(
    Case(
        name="special.vcw_N_table",
        make_inputs=_args_vcw,
        treax_fn=special.vcw_N_table,
        treams_fn=_treams_vcw,
        grid=dict(k=[1, 64], p=[100, 1_000], mmax=[6, 20]),
        quick_grid=dict(k=[1], p=[100], mmax=[6]),
        static_argnums=(0,),
        evals=lambda k, p, mmax: k * p * (2 * mmax + 1),
        treams_max_evals=2_000_000,
    )
)
