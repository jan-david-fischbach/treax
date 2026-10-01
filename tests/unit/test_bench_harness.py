"""Fast tests for the benchmark harness logic in benchmarks/run.py."""

import importlib.util
import json
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

RUN_PY = Path(__file__).resolve().parents[2] / "benchmarks" / "run.py"


@pytest.fixture(scope="module")
def run():
    spec = importlib.util.spec_from_file_location("treax_bench_run", RUN_PY)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses resolve annotations via sys.modules
    spec.loader.exec_module(mod)
    yield mod
    sys.modules.pop(spec.name, None)


def _rec(case, size, t, compile_s=0.1):
    return dict(case=case, size=size, backend="cpu", treax_s=t, compile_s=compile_s)


def test_expand_grid_order(run):
    pts = run.expand_grid(dict(k=[1, 64], n=[10, 20, 30]))
    assert len(pts) == 6
    assert pts[0] == dict(k=1, n=10)
    assert pts[1] == dict(k=1, n=20)
    assert pts[-1] == dict(k=64, n=30)
    assert run.expand_grid({}) == [{}]


def test_parse_grid_args(run):
    g = run.parse_grid_args(["n=1e2,1e4", "lmax=5", "mode=fast", "x=0.5"])
    assert g == dict(n=[100, 10_000], lmax=[5], mode=["fast"], x=[0.5])
    assert isinstance(g["n"][0], int)
    with pytest.raises(ValueError):
        run.parse_grid_args(["n"])


def test_case_points_quick_and_override(run):
    case = run.Case(
        name="x",
        make_inputs=lambda k, n: (np.zeros((k, n)),),
        treax_fn=lambda x: x,
        grid=dict(k=[1, 64], n=[10, 100]),
    )
    assert len(case.points()) == 4
    # default quick grid: first value of every axis
    assert case.points(quick=True) == [dict(k=1, n=10)]
    # overrides replace declared axes and ignore unknown ones
    pts = case.points(quick=True, override=dict(n=[5, 6], lmax=[3]))
    assert pts == [dict(k=1, n=5), dict(k=1, n=6)]
    case.quick_grid = dict(k=[2], n=[3])
    assert case.points(quick=True) == [dict(k=2, n=3)]
    case.skip = lambda k, n: k * n > 100
    assert case.points() == [dict(k=1, n=10), dict(k=1, n=100)]


def test_run_case_survives_failures(run):
    def f(x):
        if x.shape[0] == 2:
            raise MemoryError("pretend OOM")
        return x

    case = run.Case(
        name="t.fail",
        make_inputs=lambda n: (np.ones(n),),
        treax_fn=f,
        grid=dict(n=[1, 2, 3]),
    )
    recs = run.run_case(case, case.points(), repeat=1, treams=False)
    assert [r["size"] for r in recs] == ["n=1", "n=3"]


def test_run_point_record(run):
    case = run.Case(
        name="t.sin",
        make_inputs=lambda k, n: (np.ones((k, n)),),
        treax_fn=jnp.sin,
        treams_fn=np.sin,  # stands in for the treams baseline
        grid=dict(k=[2], n=[3]),
    )
    rec = run.run_point(case, dict(k=2, n=3), repeat=2)
    assert rec["size"] == "k=2,n=3"
    assert rec["evals"] == 6  # default: output elements
    assert rec["throughput"] > 0
    assert rec["treams_s"] is not None and rec["treams_s"] > 0
    assert rec["compile_s"] > 0
    json.dumps(rec)  # serialisable
    assert "t.sin" in run.format_table([rec])


def test_run_point_static_and_evals(run):
    def f(lmax, x):
        return jnp.stack([x**i for i in range(lmax + 1)], axis=-1)

    case = run.Case(
        name="t.powers",
        make_inputs=lambda n, lmax: (lmax, np.ones(n)),
        treax_fn=f,
        grid=dict(n=[4], lmax=[2]),
        static_argnums=(0,),
        evals=lambda n, lmax: n,
    )
    rec = run.run_point(case, dict(n=4, lmax=2), repeat=1, treams=False)
    assert rec["evals"] == 4
    assert rec["treams_s"] is None
    # baseline skipped above treams_max_evals
    case.treams_fn = lambda lmax, x: x
    case.treams_max_evals = 3
    assert run.run_point(case, dict(n=4, lmax=2), repeat=1)["treams_s"] is None
    case.treams_max_evals = 4
    assert run.run_point(case, dict(n=4, lmax=2), repeat=1)["treams_s"] is not None


def test_compare_records(run):
    old = [_rec("a", "n=1", 1.0), _rec("a", "n=2", 1.0), _rec("b", "n=1", 1.0)]
    new = [_rec("a", "n=1", 1.5), _rec("a", "n=2", 0.5), _rec("c", "n=1", 1.0)]
    rows = run.compare_records(old, new, threshold=1.1)
    status = {(r["case"], r["size"]): r["status"] for r in rows}
    assert status == {
        ("a", "n=1"): "regression",
        ("a", "n=2"): "improvement",
        ("b", "n=1"): "removed",
        ("c", "n=1"): "new",
    }
    assert rows[0]["ratio"] == pytest.approx(1.5)
    table = run.format_compare(rows, 1.1)
    assert "REGRESSION" in table
    assert "1 regression(s)" in table
    # within threshold is ok
    rows = run.compare_records([_rec("a", "", 1.0)], [_rec("a", "", 1.05)], 1.1)
    assert rows[0]["status"] == "ok"


def test_compare_cli_exit_code(run, tmp_path):
    old, new = tmp_path / "old.json", tmp_path / "new.json"
    old.write_text(json.dumps(dict(meta={}, records=[_rec("a", "n=1", 1.0)])))
    new.write_text(json.dumps(dict(meta={}, records=[_rec("a", "n=1", 2.0)])))
    args = ["--compare", str(old), str(new)]
    assert run.main(args) == 0
    assert run.main([*args, "--fail-on-regression"]) == 1
    assert run.main([*args, "--fail-on-regression", "--threshold", "3"]) == 0


def test_selected_filters(run):
    assert run.selected("special.erfc", [])
    assert run.selected("special.erfc", ["wofz", "erfc"])
    assert not run.selected("special.erfc", ["wofz"])


def test_report_appends_section(run, tmp_path):
    meta = dict(date="2026-10-02", devices=["cpu"], jax="0.11", python="3.13")
    rec = []
    path = tmp_path / "x.md"
    run.write_report(path, meta, rec, "Benchmarks: x", "run.py --filter a")
    run.write_report(
        path, {**meta, "date": "2026-10-03"}, rec, "ignored", "run.py --filter b"
    )
    text = path.read_text()
    assert text.startswith("# Benchmarks: x\n") and "ignored" not in text
    assert text.count("\n## ") == 2
    assert "--filter a" in text and "--filter b" in text
