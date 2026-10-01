"""Run the Python code blocks of the user guides (#66), so they stay correct."""

import pathlib
import re

import pytest

DOCS = pathlib.Path(__file__).resolve().parents[2] / "docs"
BLOCK = re.compile(r"^( *)```python\n(.*?)^\1```", re.S | re.M)


def _blocks(name):
    out = []
    for indent, code in BLOCK.findall((DOCS / name).read_text()):
        lines = [line[len(indent) :] for line in code.splitlines()]
        out.append("\n".join(lines))
    return out


@pytest.mark.parametrize("name", ["index.md", "getting-started.md"])
def test_guide_runs(name):
    namespace = {}
    for code in _blocks(name):
        exec(compile(code, name, "exec"), namespace)  # blocks build on each other


def test_migration_treax_side_runs():
    code = [c for c in _blocks("migration.md") if "import treax" in c]
    assert code
    for c in code:
        exec(compile(c, "migration.md", "exec"), {})
