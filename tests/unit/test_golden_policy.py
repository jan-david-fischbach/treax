"""Golden-data policy: size limit, loadability and `gen_golden.py --check`."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from treax.testing import GOLDEN_DIR, MAX_GOLDEN_BYTES

ROOT = Path(__file__).resolve().parents[2]
GOLDEN_FILES = sorted(GOLDEN_DIR.glob("*.npz"))


def test_golden_dir_exists():
    assert GOLDEN_DIR == ROOT / "tests" / "golden"
    assert GOLDEN_FILES, "no golden files found"


@pytest.mark.parametrize("path", GOLDEN_FILES, ids=lambda p: p.name)
def test_size_limit(path):
    size = path.stat().st_size
    assert size < MAX_GOLDEN_BYTES, (
        f"{path.name} is {size} bytes; golden files must stay below "
        f"{MAX_GOLDEN_BYTES} bytes (reduce the sample size)"
    )


@pytest.mark.parametrize("path", GOLDEN_FILES, ids=lambda p: p.name)
def test_loadable_without_pickle(path):
    with np.load(path, allow_pickle=False) as data:
        keys = set(data)
        for key in keys:
            assert data[key].dtype != object
    if path.name.startswith("mp_"):
        assert {"out", "dps", "n_inputs"} <= keys
    else:
        assert "treams_version" in keys, "generate with scripts/gen_golden.py"


@pytest.mark.oracle
def test_gen_golden_check():
    res = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "gen_golden.py"), "--check"],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert res.returncode == 0, res.stdout + res.stderr


@pytest.mark.oracle
def test_gen_golden_check_detects_mismatch(tmp_path):
    script = ROOT / "scripts" / "gen_golden.py"
    np.savez(tmp_path / "coord.npz", car=np.zeros((2, 3)), car2sph=np.ones((2, 3)))
    res = subprocess.run(
        [sys.executable, str(script), "--check", "--out", str(tmp_path), "coord"],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert res.returncode == 1
    assert "coord" in res.stderr
