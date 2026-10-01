"""Timings of the spectrum examples (#63): treams loop vs treax loop vs treax K-batched.

Run: ``JAX_PLATFORMS=cpu uv run --extra oracle python benchmarks/examples_timing.py``.
Each treax variant is run twice; the first (cold: tracing + compilation, or a hit of
the persistent cache) and the second (warm) time are reported.
"""

import importlib.util
import pathlib
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parents[1] / "examples"
sys.path.insert(0, str(ROOT))


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def timed(f, *args, **kw):
    t = time.perf_counter()
    f(*args, **kw)
    return time.perf_counter() - t


def treams_sphere(k0s):
    import treams

    mats = [treams.Material(16 + 0.5j), treams.Material()]
    for k0 in k0s:
        tm = treams.TMatrix.sphere(4, k0, 75, mats)
        _ = tm.xs_sca_avg, tm.xs_ext_avg


def treams_cylinder(k0s):
    import treams

    mats = [treams.Material(16 + 0.5j), treams.Material()]
    for k0 in k0s:
        tm = treams.TMatrixC.cylinder([0], 4, k0, 75, mats)
        _ = tm.xw_sca_avg, tm.xw_ext_avg


def treams_crystal(k0s):
    import treams

    mats = [treams.Material(12.4), treams.Material()]
    for k0 in k0s:
        s = treams.TMatrix.sphere(3, k0, 0.2, mats)
        np.linalg.svd(s.latticeinteraction(treams.Lattice.cubic(0.5), [0, 0, 0]))


def treams_slab(k0s):
    import treams

    mats = [(), (12.4 + 1j, 1 + 0.1j, 0.5 + 0.05j), (2, 2)]
    for k0 in k0s:
        pwb = treams.PlaneWaveBasisByComp.default([0, 0.5 * k0])
        slab = treams.SMatrices.slab(50, pwb, k0, mats)
        slab.tr([1, 0]), slab.tr([0, 1])


CASES = [
    ("sphere", 2 * np.pi * np.linspace(1 / 700, 1 / 300, 200), treams_sphere, {}),
    ("cylinder_tmatrixc", 2 * np.pi * np.linspace(1 / 6000, 1 / 300, 200),
     treams_cylinder, {}),
    ("crystal", 2 * np.pi * np.linspace(0.01, 1, 200), treams_crystal, {}),
    ("slab", 2 * np.pi * np.linspace(1 / 1000, 1 / 300, 50), treams_slab, {}),
]  # fmt: skip


def main():
    print("| example | K | treams loop [s] | treax loop cold/warm [s] "
          "| treax batched cold/warm [s] |")  # fmt: skip
    print("|---|---|---|---|---|")
    for name, k0s, ref, kw in CASES:
        ex = load(name)
        t_ref = timed(ref, k0s)
        loop_kw = {"npts": 3} if name in ("sphere", "cylinder_tmatrixc") else {}
        t_loop = [timed(ex.compute, k0s, **loop_kw, **kw) for _ in range(2)]
        t_bat = [timed(ex.compute_batched, k0s, **kw) for _ in range(2)]
        loop = f"{t_loop[0]:.2f} / {t_loop[1]:.2f}"
        bat = f"{t_bat[0]:.2f} / {t_bat[1]:.2f}"
        print(f"| {name} | {len(k0s)} | {t_ref:.2f} | {loop} | {bat} |", flush=True)


if __name__ == "__main__":
    main()
