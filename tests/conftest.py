import importlib.util
import os
import pathlib

# golden data of this checkout, also when testing an installed wheel (set before treax)
os.environ.setdefault(
    "TREAX_GOLDEN_DIR", str(pathlib.Path(__file__).resolve().parent / "golden")
)

import pytest  # noqa: E402
from hypothesis import HealthCheck, settings  # noqa: E402

import treax  # noqa: F401, E402  (enables x64 before any test runs)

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
    parser.addoption(
        "--no-jax-cache",
        action="store_true",
        help="do not use the persistent JAX compilation cache",
    )


def pytest_configure(config):
    """Persistent JAX compilation cache shared by all test modules and workers.

    ``_clear_jax_caches`` drops the in-memory executables after every module (memory,
    see there), and each module compiles the same kernels again (the Kambe, Bessel and
    incomplete gamma tables dominate the suite's run time). With the on-disk cache
    those recompilations, including those of the other xdist workers, are cache hits.
    The cache persists between runs; entries are keyed by the computation and the
    JAX/XLA version, so stale entries are never used. Location:
    ``$TREAX_JAX_CACHE_DIR`` or ``.pytest_cache/jax``; ``--no-jax-cache`` disables it.
    """
    if config.getoption("--no-jax-cache"):
        return
    import jax

    path = os.environ.get("TREAX_JAX_CACHE_DIR") or os.path.join(
        str(config.rootpath), ".pytest_cache", "jax"
    )
    jax.config.update("jax_compilation_cache_dir", path)
    # cache everything that takes noticeable time to compile
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.1)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)


def pytest_collection_modifyitems(config, items):
    has_treams = importlib.util.find_spec("treams") is not None
    has_treaaams = importlib.util.find_spec("treaaams") is not None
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
    skip_treaaams = pytest.mark.skip(
        reason="treaaams not installed (pip install .[oracle])"
    )
    for item in items:
        if "slow" in item.keywords and not config.getoption("--runslow"):
            item.add_marker(skip_slow)
        if "oracle" in item.keywords and not has_treams:
            item.add_marker(skip_oracle)
        if "gpu" in item.keywords and not has_gpu:
            item.add_marker(skip_gpu)
        if "treaaams" in item.keywords and not has_treaaams:
            item.add_marker(skip_treaaams)


@pytest.fixture(scope="session")
def treams():
    """The treams package as live reference oracle (tests must be marked `oracle`)."""
    return pytest.importorskip("treams")


@pytest.fixture(scope="session")
def treaaams():
    """treaaams (treams for complex frequencies) as live reference oracle.

    Runs in a separate process (:mod:`treax.testing.treaaams_oracle`: its compiled
    extension corrupts memory). Tests must be marked ``treaaams``.
    """
    if importlib.util.find_spec("treaaams") is None:
        pytest.skip("treaaams not installed")
    from treax.testing.treaaams_oracle import Oracle

    oracle = Oracle()
    yield oracle
    oracle.close()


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
    Clearing per module: 2.3 GB peak, no crash. Recompilations then hit the persistent
    compilation cache (``pytest_configure``).
    """
    yield
    import jax

    jax.clear_caches()
