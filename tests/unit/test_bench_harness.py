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


# ------------------------------------------------- benchmarks/compare_treams_rs.py

COMPARE_PY = RUN_PY.parent / "compare_treams_rs.py"


@pytest.fixture(scope="module")
def compare():
    spec = importlib.util.spec_from_file_location("treax_bench_compare", COMPARE_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_compare_ncpus(compare):
    assert compare._ncpus("0-7") == 8
    assert compare._ncpus("0,2,4-5") == 4


def test_compare_rel_diff(compare, tmp_path):
    a, b, c = (tmp_path / f"{n}.npz" for n in "abc")
    np.savez(a, x=np.array([1.0, 2.0]), y=np.array([1j]))
    np.savez(b, x=np.array([1.0, 2.0 + 2e-12]), y=np.array([1j]))
    np.savez(c, x=np.array([1.0]), y=np.array([1j]))
    assert compare._rel_diff(a, b) == pytest.approx(1e-12)
    assert np.isnan(compare._rel_diff(a, c))  # different shapes never agree
    d = tmp_path / "d.npz"
    np.savez(d, x=np.array([1.0, np.nan]), y=np.array([1j]))
    assert np.isnan(compare._rel_diff(d, a))  # a NaN is never agreement
    assert np.isnan(compare._rel_diff(a, d))


def test_compare_table(compare):
    rec = dict(case="c", params=dict(n=8), rel_diff=1e-15,
               treax=dict(median_s=0.01, first_s=2.0),
               treams_rs=dict(median_s=0.03))  # fmt: skip
    missing = dict(case="c", params=dict(n=9), rel_diff=float("nan"), treax=None,
                   treams_rs=dict(median_s=0.03))  # fmt: skip
    rows = compare.format_table([rec, missing]).splitlines()
    assert rows[2] == "| c | n=8 | 10 ms | 2 s | — | 30 ms | 3.00x | 1.0e-15 |"
    assert rows[3].startswith("| c | n=9 | — | — | — | 30 ms | — |")


def test_compare_cases_are_complete(compare):
    for name, (grid, tx, rs) in compare.CASES.items():
        assert grid and callable(tx) and callable(rs), name


def test_compare_treax_case_agrees_with_itself(compare):
    # the cheapest case end to end in-process, treax side only (treams-rs optional)
    out = compare.child("sw.translate_matrix", "treax", dict(k=1, lmax=2),
                        str(Path(pytest.importorskip("tempfile").mkdtemp()) / "o.npz"),
                        min_time=0, repeat=1)  # fmt: skip
    assert out["samples"] >= 1 and out["median_s"] > 0


def test_compare_reused(compare, tmp_path):
    path = tmp_path / "old.json"
    rec = dict(case="c", params=dict(n=8, k=1), treams_rs=dict(median_s=0.5))
    path.write_text(json.dumps(dict(meta=dict(cpu="x"), records=[rec])))
    recs, meta = compare._reused(path)
    assert meta == dict(cpu="x")
    # keys do not depend on the order of the parameters
    key = ("c", json.dumps(dict(k=1, n=8), sort_keys=True))
    assert recs[key]["treams_rs"]["median_s"] == 0.5
