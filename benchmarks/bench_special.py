import numpy as np

from run import Case
from treax import special


def _points(k, n):
    """`k` batches of `n` random Cartesian points, shape (k, n, 3)."""
    return (np.random.default_rng(0).normal(size=(k, n, 3)),)


def _treams_car2sph(r):
    import treams

    return treams.special.car2sph(r)


def _treams_sph2car(r):
    import treams

    return treams.special.sph2car(r)


def _complex_points(k, n):
    """`k` batches of `n` complex points in all quadrants, |z| in [1e-2, 30], (k, n).

    Mixes all regions of the Faddeeva algorithm (Maclaurin, Taylor strip, Weideman,
    continued fraction) and drops over/underflowing points like the tests.
    """
    rng = np.random.default_rng(0)
    z = 10 ** rng.uniform(-2, 1.5, (k, n)) * np.exp(
        1j * rng.uniform(-np.pi, np.pi, (k, n))
    )
    return (np.where(np.abs(z.imag**2 - z.real**2) < 650, z, 1 + 1j),)


def _scipy_erfc(z):
    # treams calls scipy's complex erfc (special/_integrals.pyx:49, 101-137)
    from scipy import special as sc

    return sc.erfc(z)


def _scipy_wofz(z):
    from scipy import special as sc

    return sc.wofz(z)


def _evals(k, n):
    return k * n  # one coordinate transform per point


_GRID = dict(k=[1, 64], n=[1_000, 100_000])
_QUICK = dict(k=[1, 64], n=[1_000])

CASES = [
    Case(
        name="special.car2sph",
        make_inputs=_points,
        treax_fn=special.car2sph,
        treams_fn=_treams_car2sph,
        grid=_GRID,
        quick_grid=_QUICK,
        evals=_evals,
    ),
    Case(
        name="special.sph2car",
        make_inputs=_points,
        treax_fn=special.sph2car,
        treams_fn=_treams_sph2car,
        grid=_GRID,
        quick_grid=_QUICK,
        evals=_evals,
    ),
    Case(
        name="special.erfc",
        make_inputs=_complex_points,
        treax_fn=special.erfc,
        treams_fn=_scipy_erfc,
        grid=_GRID,
        quick_grid=_QUICK,
        evals=_evals,
    ),
    Case(
        name="special.wofz",
        make_inputs=_complex_points,
        treax_fn=special.wofz,
        treams_fn=_scipy_wofz,
        grid=_GRID,
        quick_grid=_QUICK,
        evals=_evals,
    ),
]
