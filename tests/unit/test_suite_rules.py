"""Rules of the test suite itself (adopted from treams-rs' tests/test_suite_rules.py).

They keep the suite cheap and reproducible: Hypothesis settings come from
tests/conftest.py only, oracle tests skip without treams, and test modules follow the
naming of the ownership table in AGENTS.md.
"""

import ast
import os
from pathlib import Path

import pytest
from hypothesis import settings

TESTS = Path(__file__).resolve().parents[1]
MODULES = sorted(p for p in TESTS.rglob("test_*.py") if p.is_file())


def _tree(path):
    return ast.parse(path.read_text(), filename=str(path))


def test_hypothesis_profile_is_owned_by_conftest():
    # runs after collection: a test module that loads a profile on import fails this
    expected = os.environ.get("HYPOTHESIS_PROFILE", "treax")
    assert settings.get_current_profile_name() == expected
    assert settings.default.deadline is None


@pytest.mark.parametrize("path", MODULES, ids=lambda p: str(p.relative_to(TESTS)))
def test_no_profile_loaded_in_test_modules(path):
    for node in ast.walk(_tree(path)):
        if isinstance(node, ast.Attribute) and node.attr in (
            "load_profile",
            "register_profile",
        ):
            pytest.fail(f"{path.name}: Hypothesis profiles belong in tests/conftest.py")


@pytest.mark.parametrize("path", MODULES, ids=lambda p: str(p.relative_to(TESTS)))
def test_oracle_tests_skip_without_treams(path):
    # the default suite runs without treams installed (CI on py3.11/3.12)
    text = path.read_text()
    if "mark.oracle" not in text:
        return
    names = []
    for node in _tree(path).body:  # module-level imports only
        if isinstance(node, ast.Import):
            names += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names.append(node.module or "")
    imports_treams = any(n.split(".")[0] == "treams" for n in names)
    assert not imports_treams, f"{path.name}: import treams inside oracle tests"
