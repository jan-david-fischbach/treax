"""Generate golden reference data from treams into tests/golden/*.npz.

Requires the `oracle` extra (`uv sync --extra oracle`). Each kernel issue adds a
generator function here and commits the resulting .npz (keep files small, < 1 MB).

Usage: uv run --extra oracle python scripts/gen_golden.py [name ...]
"""

import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import treams

OUT = Path(__file__).resolve().parents[1] / "tests" / "golden"
GENERATORS = {}


def generator(fn):
    GENERATORS[fn.__name__] = fn
    return fn


@generator
def coord():
    car = np.random.default_rng(42).normal(size=(64, 3))
    car[0] = 0.0
    car[1] = [0.0, 0.0, -1.0]
    return {"car": car, "car2sph": treams.special.car2sph(car)}


def main(names):
    OUT.mkdir(exist_ok=True)
    for name in names or GENERATORS:
        data = GENERATORS[name]()
        data["treams_version"] = np.array(version("treams"))
        np.savez_compressed(OUT / f"{name}.npz", **data)
        print(f"wrote {name}.npz ({', '.join(data)})")


if __name__ == "__main__":
    main(sys.argv[1:])
