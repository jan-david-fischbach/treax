"""E5 kernel benchmarks (#51 [5.8]): sw, cw, pw and coeffs against treams.

One evaluation is one wave number (or one set of Euler angles / plane wave / particle)
with all modes up to ``lmax`` / ``mmax``. The treams baselines evaluate the same
quantities with its ufuncs (broadcast over the modes and the ``K`` axis).
``sw.translate_periodic`` and ``cw.translate_periodic`` assemble the lattice sums on
the host (benchmarked in E4, docs/benchmarks/e4.7.md) and are not cased here.
"""

import numpy as np

from run import Case
from treax import coeffs, cw, pw, special, sw

RNG = np.random.default_rng(51)


def _sw_modes(lmax):
    ls, ms = special.vsw_modes(lmax)
    return np.repeat(ls, 2), np.repeat(ms, 2), np.tile([0, 1], ls.size)


# ------------------------------------------------------------------ sw.translate


def _tl_args(k, lmax):
    return (lmax, np.linspace(0.5, 5, k) + 0.01j, np.array([0.3, -0.4, 0.8]))


def _tl_treax(lmax, ks, r):
    m = _sw_modes(lmax)
    return sw.translate_matrix(m, m, ks, r)


def _tl_treams(lmax, ks, r):
    import treams.sw as tsw

    l, m, p = _sw_modes(lmax)  # noqa: E741
    rr, th, ph = np.asarray(special.car2sph(r))
    b = (slice(None), None, None)
    out = (l[:, None], m[:, None], p[:, None])
    return tsw.translate(*out, l, m, p, ks[b] * rr, th, ph)


# -------------------------------------------------------------------- sw.rotate


def _rot_args(k, lmax):
    return (lmax, RNG.uniform(-3, 3, k), RNG.uniform(0, 3, k), RNG.uniform(-3, 3, k))


def _rot_treax(lmax, phi, theta, psi):
    m = _sw_modes(lmax)
    return sw.rotate_matrix(m, m, phi, theta, psi)


def _rot_treams(lmax, phi, theta, psi):
    import treams.sw as tsw

    l, m, p = _sw_modes(lmax)  # noqa: E741
    b = (slice(None), None, None)
    out = (l[:, None], m[:, None], p[:, None])
    return tsw.rotate(*out, l, m, p, phi[b], theta[b], psi[b])


# ------------------------------------------------------------------ cw.translate


def _cw_args(k, mmax):
    return (mmax, RNG.uniform(-0.5, 0.5, k), RNG.uniform(1, 8, k) + 0.01j, 0.7, 0.3)


def _cw_treax(mmax, kz, krr, phi, z):
    ms = np.arange(-mmax, mmax + 1)
    b = (slice(None), None, None)
    return cw.translate(kz[b], ms[:, None], 1, kz[b], ms, 1, krr[b], phi, z)


def _cw_treams(mmax, kz, krr, phi, z):
    import treams.cw as tcw

    ms = np.arange(-mmax, mmax + 1)
    b = (slice(None), None, None)
    return tcw.translate(kz[b], ms[:, None], 1, kz[b], ms, 1, krr[b], phi, z)


# -------------------------------------------------------------------- pw.to_sw


def _pw_args(k, lmax):
    kvec = RNG.normal(size=(3, k))
    return (lmax, kvec[0], kvec[1], kvec[2])


def _pw_treax(lmax, kx, ky, kz):
    ls, ms = special.vsw_modes(lmax)
    b = (slice(None), None)
    return pw.to_sw(ls, ms, 1, kx[b], ky[b], kz[b], 1)


def _pw_treams(lmax, kx, ky, kz):
    import treams.pw as tpw

    ls, ms = special.vsw_modes(lmax)
    b = (slice(None), None)
    return tpw.to_sw(ls, ms, 1, kx[b], ky[b], kz[b], 1)


# --------------------------------------------------------------------- coeffs


def _mie_args(k, lmax):
    x = np.sort(RNG.uniform(0.5, 4, (k, 2)), axis=-1)
    eps = np.stack([np.full(k, 4 + 0.1j), np.full(k, 2.25), np.ones(k)], -1)
    return (lmax, x, eps, np.ones((k, 3)), np.zeros((k, 3)))


def _mie_treams(lmax, x, eps, mu, kappa):
    import treams.coeffs as tc

    ls = np.arange(1, lmax + 1)[:, None]
    return tc.mie(ls, x[None], eps[None], mu[None], kappa[None])


def _mie_cyl_args(k, mmax):
    radii = np.sort(RNG.uniform(0.5, 3, (k, 2)), axis=-1)
    eps = np.stack([np.full(k, 4 + 0.1j), np.full(k, 2.25), np.ones(k)], -1)
    kz = RNG.uniform(-0.5, 0.5, k)
    mu, kappa = np.ones((k, 3)) + 0j, np.zeros((k, 3)) + 0j
    return (mmax, kz, np.ones(k), radii, eps, mu, kappa)


def _mie_cyl_treams(mmax, kz, k0, radii, eps, mu, kappa):
    import treams.coeffs as tc

    ms = np.arange(-mmax, mmax + 1)[:, None]
    b = (None,)
    return tc.mie_cyl(kz[b], ms, k0[b], radii[b], eps[b], mu[b], kappa[b])


def _fresnel_args(k):
    ks = RNG.uniform(1, 3, (k, 2, 2)) + 0.05j
    kzs = np.sqrt(ks**2 - RNG.uniform(0, 1, (k, 1, 1)) ** 2)
    return (ks, kzs, RNG.uniform(0.5, 2, (k, 2)) + 0j)


def _fresnel_treams(ks, kzs, zs):
    import treams.coeffs as tc

    return tc.fresnel(ks, kzs, zs)


GRID = dict(k=[1, 64], lmax=[4, 10])
MGRID = dict(k=[1, 64], mmax=[4, 20])
MQUICK = dict(k=[1], mmax=[4])
QUICK = dict(k=[1], lmax=[4])
CASES = [
    Case("e5.sw.translate_matrix", _tl_args, _tl_treax, _tl_treams, GRID, QUICK,
         static_argnums=(0,), evals=lambda k, lmax: k),
    Case("e5.sw.rotate_matrix", _rot_args, _rot_treax, _rot_treams, GRID, QUICK,
         static_argnums=(0,), evals=lambda k, lmax: k),
    Case("e5.pw.to_sw", _pw_args, _pw_treax, _pw_treams, GRID, QUICK,
         static_argnums=(0,), evals=lambda k, lmax: k),
    Case("e5.coeffs.mie_table", _mie_args, coeffs.mie_table, _mie_treams,
         dict(k=[1, 64], lmax=[4, 20]), QUICK, static_argnums=(0,),
         evals=lambda k, lmax: k),
    Case("e5.cw.translate", _cw_args, _cw_treax, _cw_treams, MGRID, MQUICK,
         static_argnums=(0,), evals=lambda k, mmax: k),
    Case("e5.coeffs.mie_cyl_table", _mie_cyl_args, coeffs.mie_cyl_table,
         _mie_cyl_treams, MGRID, MQUICK, static_argnums=(0,),
         evals=lambda k, mmax: k),
    Case("e5.coeffs.fresnel", _fresnel_args, coeffs.fresnel, _fresnel_treams,
         dict(k=[1, 64, 4096]), dict(k=[1]), evals=lambda k: k),
]  # fmt: skip
