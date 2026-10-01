"""Timings of the examples (#63): treax on the current JAX platform, one process each.

Run on CPU: ``JAX_PLATFORMS=cpu uv run python benchmarks/examples_timing.py [names]``,
on GPU: ``JAX_PLATFORMS=cuda uv run --extra cuda python benchmarks/examples_timing.py``.
For each example a fresh Python process imports it and calls ``compute()`` twice:
"first" is the first call (tracing, lowering and loading from the persistent
compilation cache, which earlier runs populated), "warm" the second call. The treams
reference times are measured separately (docs/benchmarks/e7.2.md).
"""

import json
import subprocess
import sys

NAMES = [
    "sphere", "cluster", "chain", "grid", "crystal", "slab", "array_spheres",
    "band_structure", "cylinder_tmatrixc", "cluster_tmatrixc", "chain_tmatrixc",
    "grating_tmatrixc", "crystal_tmatrixc", "array_spheres_tmatrixc",
]  # fmt: skip

CHILD = """
import json, sys, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "examples")
t = time.perf_counter()
import importlib
m = importlib.import_module(sys.argv[1])
imp = time.perf_counter() - t
ts = []
for _ in range(2):
    t = time.perf_counter()
    m.compute()
    ts.append(time.perf_counter() - t)
print(json.dumps(dict(name=sys.argv[1], imp=imp, first=ts[0], warm=ts[1])))
"""


def main():
    names = sys.argv[1:] or NAMES
    print("| example | import [s] | first call [s] | warm [s] |")
    print("|---|---|---|---|")
    for name in names:
        out = subprocess.run([sys.executable, "-c", CHILD, name], capture_output=True,
                             text=True, check=True).stdout  # fmt: skip
        r = json.loads(out.strip().splitlines()[-1])
        print(f"| {name} | {r['imp']:.2f} | {r['first']:.2f} | {r['warm']:.2f} |",
              flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
