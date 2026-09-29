import importlib.util
import os

import pytest
from hypothesis import HealthCheck, settings

import treax  # noqa: F401  (enables x64 before any test runs)

# Hypothesis profiles. JIT compilation makes the first example slow, so there is no
# deadline. Select with HYPOTHESIS_PROFILE=thorough for a longer local search.
settings.register_profile(
    "treax",
    deadline=None,
    max_examples=50,
    suppress_health_check=[HealthCheck.too_slow],
)
settings.register_profile(
    "thorough", parent=settings.get_profile("treax"), max_examples=1000
)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "treax"))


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
    """mpmath with 30 digits for high-precision special-function references.

    For arrays prefer ``treax.testing.mp_reference`` (vectorised, cached).
    """
    mp = pytest.importorskip("mpmath")
    mp.mp.dps = 30
    return mp


@pytest.fixture(autouse=True, scope="module")
def _clear_jax_caches():
    """Drop JAX's compiled executables after each test module.

    One pytest(-xdist) worker runs many modules in one process. Keeping every
    module's jit cache alive grew a sequential run to 4.3 GB and crashed XLA's
    compiler late in the suite (segfault in ``backend_compile_and_load``); two CI
    workers exceeded the runner's memory (the runner is killed, exit code 143).
    Clearing per module: 2.3 GB peak, no crash.
    """
    yield
    import jax

    jax.clear_caches()
