"""Helpers for the example parity tests (#63)."""

import importlib.util
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2] / "examples"
sys.path.insert(0, str(ROOT))  # the examples import their shared helpers (_common)


@pytest.fixture
def example():
    def load(name):
        spec = importlib.util.spec_from_file_location(f"ex_{name}", ROOT / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    return load
