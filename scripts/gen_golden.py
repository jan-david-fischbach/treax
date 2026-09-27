"""Generate golden reference data from treams into tests/golden/*.npz.

Requires the `oracle` extra (`uv sync --extra oracle`). Each kernel issue adds a
generator function here and commits the resulting .npz. Size policy: every file must
stay below 1 MB (`treax.testing.MAX_GOLDEN_BYTES`); writing a larger file fails.
Generators must be deterministic (fixed seeds).

Usage:
    uv run python scripts/gen_golden.py [name ...]          # (re)generate
    uv run python scripts/gen_golden.py --check [name ...]  # verify committed data

`--check` regenerates the data in memory with the installed treams and compares it with
the committed files (`treax.testing.RTOL_TIGHT`); it exits nonzero on any mismatch,
missing file or unknown generator. Files named `mp_*.npz` are mpmath caches written by
`treax.testing.mp_reference` and are not handled here.
"""

import argparse
import io
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import treams

from treax.testing import ATOL_ZERO, MAX_GOLDEN_BYTES, RTOL_TIGHT, assert_allclose_c

OUT = Path(__file__).resolve().parents[1] / "tests" / "golden"
GENERATORS = {}
META_KEYS = {"treams_version"}


def generator(fn):
    GENERATORS[fn.__name__] = fn
    return fn


@generator
def coord():
    car = np.random.default_rng(42).normal(size=(64, 3))
    car[0] = 0.0
    car[1] = [0.0, 0.0, -1.0]
    return {"car": car, "car2sph": treams.special.car2sph(car)}


def exp1_edge_inputs():
    """Edge inputs for E1 (#20): pole, both sides of the cut, large |z|, overflow."""
    return np.array(
        [
            0j,
            complex(-0.0, 0.0),
            1e-300 + 0j,
            2 + 4j,  # treams tests/unit/test_special.py:34
            -3 + 0j,  # incgamma(0, ...) 'zero_negreal', test_special.py:23-24
            complex(-3, -0.0),
            complex(-3, 1e-300),
            complex(-3, -1e-300),
            -39.9 + 0j,
            complex(-39.9, -0.0),
            -45 + 0j,
            4.855 + 0j,  # scipy's worst point (D12)
            5.0 + 0j,
            40.0 + 0j,
            700 + 0j,
            800 + 0j,
            -700 + 0j,
            -800 + 0j,  # overflow: -inf + nan j
            1e5j,
            -1e5j,
            1e300 + 1e300j,
            complex(np.inf, 0),
            complex(-np.inf, 0),
            complex(np.nan, 0),
            complex(0, np.inf),
        ]
    )


@generator
def exp1():
    rng = np.random.default_rng(20)
    n = 1500
    r = np.exp(rng.uniform(np.log(1e-4), np.log(1e3), n))
    z = r * np.exp(1j * rng.uniform(-np.pi, np.pi, n))
    # close to the negative real axis (branch cut), both sides
    m = 300
    zc = -np.exp(rng.uniform(np.log(1e-2), np.log(1e2), m)) + 1j * rng.choice(
        [-1, 1], m
    ) * np.exp(rng.uniform(np.log(1e-12), np.log(1.0), m))
    z = np.concatenate([z, zc, exp1_edge_inputs()])
    x = np.concatenate(
        [np.exp(rng.uniform(np.log(1e-4), np.log(700), 200)), [0.0, -3.0, np.inf]]
    )
    with np.errstate(invalid="ignore"):
        # E1(z) = incgamma(0, z): treams calls scipy's exp1 (_integrals.pyx:45)
        return {
            "z": z,
            "exp1_z": treams.special.incgamma(0, z),
            "x": x,
            "exp1_x": treams.special.incgamma(0, x),
        }


def _serialize(data):
    buf = io.BytesIO()
    np.savez_compressed(buf, **data)
    return buf.getvalue()


def generate(name):
    data = GENERATORS[name]()
    data["treams_version"] = np.array(version("treams"))
    return data


def write(names, out=OUT):
    out.mkdir(exist_ok=True)
    for name in names:
        blob = _serialize(generate(name))
        if len(blob) >= MAX_GOLDEN_BYTES:
            raise SystemExit(
                f"{name}.npz would be {len(blob)} bytes (limit {MAX_GOLDEN_BYTES}); "
                "reduce the sample size"
            )
        (out / f"{name}.npz").write_bytes(blob)
        print(f"wrote {name}.npz ({len(blob)} bytes)")


def check(names, out=OUT):
    """Return a list of problems (empty if all golden files match treams)."""
    problems = []
    for name in names:
        n_before = len(problems)
        path = out / f"{name}.npz"
        if not path.exists():
            problems.append(f"{name}: {path} missing")
            continue
        if path.stat().st_size >= MAX_GOLDEN_BYTES:
            problems.append(f"{name}: {path.stat().st_size} bytes exceeds the limit")
        with np.load(path) as f:
            committed = dict(f)
        fresh = generate(name)
        keys_c = set(committed) - META_KEYS
        keys_f = set(fresh) - META_KEYS
        if keys_c != keys_f:
            problems.append(f"{name}: keys differ: {sorted(keys_c ^ keys_f)}")
        for key in sorted(keys_c & keys_f):
            try:
                assert_allclose_c(
                    fresh[key], committed[key], rtol=RTOL_TIGHT, atol=ATOL_ZERO
                )
            except AssertionError as err:
                problems.append(f"{name}[{key}]: mismatch\n{err}")
        v_old = str(committed.get("treams_version", "?"))
        v_new = str(fresh["treams_version"])
        status = "FAIL" if len(problems) > n_before else "ok"
        note = (
            f" (generated with treams {v_old}, now {v_new})" if v_old != v_new else ""
        )
        print(f"{status:4} {name}{note}")
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="*", help="generators (default: all)")
    parser.add_argument(
        "--check", action="store_true", help="verify instead of writing"
    )
    parser.add_argument("--out", type=Path, default=OUT, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    unknown = [n for n in args.names if n not in GENERATORS]
    if unknown:
        parser.error(f"unknown generator(s) {unknown}; known: {sorted(GENERATORS)}")
    names = args.names or list(GENERATORS)
    if not args.check:
        write(names, args.out)
        return 0
    problems = check(names, args.out)
    for p in problems:
        print(p, file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
