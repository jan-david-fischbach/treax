"""Reference values from treaaams, evaluated in a separate process.

treaaams (treams for complex frequencies) is the live oracle of
``tests/unit/test_complex_frequency.py``. Its compiled extension writes past a static
array (``sw.pyx``: ``ufunc_pw_types[2 * 9]`` receives 20 entries), and running it in
the test process corrupted memory there: later XLA compilations aborted or
segfaulted. The test fixture therefore calls these functions in a spawned worker
process; they only exchange NumPy arrays and Python numbers.
"""

from __future__ import annotations

import concurrent.futures
import multiprocessing

import numpy as np


def _resolve(path):
    import treaaams

    obj = treaaams
    for name in path.split("."):
        obj = getattr(obj, name)
    return obj


def attr(path):
    """A value of treaaams, e.g. ``attr("config.BRANCH_CUT_SQRT_KZ")``."""
    return _resolve(path)


def call(path, *args, **kwargs):
    """``treaaams.<path>(*args, **kwargs)`` as an array."""
    return np.asarray(_resolve(path)(*args, **kwargs))


def _materials(eps):
    import treaaams

    return [treaaams.Material(e) for e in eps]


def sphere(lmax, k0, radii, eps):
    """``TMatrix.sphere`` (materials given by their permittivities)."""
    import treaaams

    return np.asarray(treaaams.TMatrix.sphere(lmax, k0, radii, _materials(eps)))


def cylinder(kzs, mmax, k0, radii, eps):
    """``TMatrixC.cylinder`` (materials given by their permittivities)."""
    import treaaams

    return np.asarray(treaaams.TMatrixC.cylinder(kzs, mmax, k0, radii, _materials(eps)))


def sphere_cluster(lmax, k0, radius, eps, positions):
    """Coupled T-matrix of equal spheres at ``positions``."""
    import treaaams

    sph = treaaams.TMatrix.sphere(lmax, k0, radius, _materials(eps))
    tm = treaaams.TMatrix.cluster([sph] * len(positions), positions)
    return np.asarray(tm.interaction.solve())


def cylinder_cluster(mmax, k0, radius, eps, positions):
    """Coupled T-matrix of equal cylinders (``kz = 0``) at ``positions``."""
    import treaaams

    cyl = treaaams.TMatrixC.cylinder([0], mmax, k0, radius, _materials(eps))
    tm = treaaams.TMatrixC.cluster([cyl] * len(positions), positions)
    return np.asarray(tm.interaction.solve())


class Oracle:
    """Runs the functions of this module in one spawned worker process."""

    def __init__(self):
        ctx = multiprocessing.get_context("spawn")
        self._pool = concurrent.futures.ProcessPoolExecutor(1, mp_context=ctx)

    def __getattr__(self, name):
        fn = globals()[name]

        def run(*args, **kwargs):
            return self._pool.submit(fn, *args, **kwargs).result()

        return run

    def close(self):
        """Stop the worker process."""
        self._pool.shutdown()
