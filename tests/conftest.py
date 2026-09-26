import importlib.util

import pytest

import treax  # noqa: F401  (enables x64 before any test runs)


def pytest_addoption(parser):
    parser.addoption("--runslow", action="store_true", help="run slow tests")


def pytest_collection_modifyitems(config, items):
    has_treams = importlib.util.find_spec("treams") is not None
    skip_slow = pytest.mark.skip(reason="needs --runslow")
    skip_oracle = pytest.mark.skip(
        reason="treams not installed (pip install .[oracle])"
    )
    try:
        import jax

        has_gpu = any(d.platform == "gpu" for d in jax.devices())
    except RuntimeError:
        has_gpu = False
    skip_gpu = pytest.mark.skip(reason="no GPU backend")
    for item in items:
        if "slow" in item.keywords and not config.getoption("--runslow"):
            item.add_marker(skip_slow)
        if "oracle" in item.keywords and not has_treams:
            item.add_marker(skip_oracle)
        if "gpu" in item.keywords and not has_gpu:
            item.add_marker(skip_gpu)


@pytest.fixture(scope="session")
def treams():
    """The treams package as live reference oracle (tests must be marked `oracle`)."""
    return pytest.importorskip("treams")


@pytest.fixture(scope="session")
def mpmath():
    """mpmath with 30 digits for high-precision special-function references."""
    mp = pytest.importorskip("mpmath")
    mp.mp.dps = 30
    return mp
