"""treams reference times for the large examples (#63).

Run: ``JAX_PLATFORMS=cpu uv run --extra oracle python \
benchmarks/large_examples_treams.py``.
"""

import pathlib
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "examples"))

import inverse_design  # noqa: E402
import large_cluster_spectrum  # noqa: E402
import metasurface_map  # noqa: E402


def timed(f, *args, **kw):
    t = time.perf_counter()
    f(*args, **kw)
    return time.perf_counter() - t


if __name__ == "__main__":
    print(
        "large_cluster_spectrum",
        round(timed(large_cluster_spectrum.treams_reference), 2),
    )
    p = inverse_design.initial()
    t = timed(
        inverse_design.treams_fd_gradient, np.asarray(p["pos"]), np.asarray(p["radii"])
    )
    print("inverse_design (one FD gradient)", round(t, 2))
    print("metasurface_map", round(timed(metasurface_map.treams_reference), 2))
