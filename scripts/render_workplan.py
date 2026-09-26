"""Render planning/workplan.yaml into planning/WORKPLAN.md (tables + mermaid graph).

Usage: uv run python scripts/render_workplan.py [--issue-map planning/issue_map.json]

With --issue-map (written by create_issues.py) the tables link to GitHub issues.
Also validates the workplan: unknown blockers, cycles.
"""

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load():
    wp = yaml.safe_load((ROOT / "planning" / "workplan.yaml").read_text())
    epics = {e["id"]: e for e in wp["epics"]}
    issues = {i["id"]: i for i in wp["issues"]}
    return wp, epics, issues


def expand_blockers(issue, epics, issues):
    """Blockers with epic ids expanded to all issues of that epic."""
    out = []
    for b in issue.get("blocked_by", []) or []:
        if b in epics:
            out += [i for i, x in issues.items() if x["epic"] == b]
        elif b in issues:
            out.append(b)
        else:
            raise SystemExit(f"[{issue['id']}] unknown blocker {b!r}")
    return out


def validate(epics, issues):
    graph = {i: expand_blockers(x, epics, issues) for i, x in issues.items()}
    state = {}

    def visit(n, stack):
        if state.get(n) == 1:
            raise SystemExit(f"dependency cycle: {' -> '.join([*stack, n])}")
        if state.get(n) == 2:
            return
        state[n] = 1
        for b in graph[n]:
            visit(b, [*stack, n])
        state[n] = 2

    for n in graph:
        visit(n, [])
    for i, x in issues.items():
        if x["epic"] not in epics:
            raise SystemExit(f"[{i}] unknown epic {x['epic']}")
    return graph


def is_ready(i, graph, issues):
    return not issues[i].get("done") and all(issues[b].get("done") for b in graph[i])


def render(wp, epics, issues, graph, issue_map):
    def ref(i):
        n = issue_map.get(i)
        return f"[#{n}]({issue_map['_repo_url']}/issues/{n})" if n else ""

    lines = [
        "# treax workplan",
        "",
        "> Generated from `planning/workplan.yaml` by `scripts/render_workplan.py`.",
        "> Do not edit by hand. GitHub issues hold the live state;"
        " this file is the plan.",
        "",
        "Legend: ✅ done · 🟢 ready (all blockers done) · ⏳ blocked",
        "",
        "## Dependency graph",
        "",
        "```mermaid",
        "flowchart LR",
    ]
    for eid, e in epics.items():
        lines.append(f'  subgraph {eid}["{eid} {e["title"].split(":")[0]}"]')
        for i, x in issues.items():
            if x["epic"] == eid:
                short = x["title"].split(":", 1)[-1].strip()[:38].replace('"', "'")
                nid = "i" + i.replace(".", "_")
                lines.append(f'    {nid}["{i} {short}"]')
        lines.append("  end")
    for i, bs in graph.items():
        for b in bs:
            lines.append(f"  i{b.replace('.', '_')} --> i{i.replace('.', '_')}")
    lines += [
        "  classDef done fill:#c2e0c6,stroke:#0e8a16",
        "  classDef ready fill:#fff5b1,stroke:#b08800",
    ]
    done = [f"i{i.replace('.', '_')}" for i, x in issues.items() if x.get("done")]
    ready = [f"i{i.replace('.', '_')}" for i in issues if is_ready(i, graph, issues)]
    if done:
        lines.append(f"  class {','.join(done)} done")
    if ready:
        lines.append(f"  class {','.join(ready)} ready")
    lines += ["```", ""]

    ms = {m["id"]: m for m in wp["milestones"]}
    for eid, e in epics.items():
        lines += [
            f"## {eid}: {e['title']} {ref(eid)}",
            "",
            f"Milestone: {ms[e['milestone']]['title']}",
            "",
            e["body"].strip(),
            "",
            "| id | issue | status | blocked by | labels |",
            "|---|---|---|---|---|",
        ]
        for i, x in issues.items():
            if x["epic"] != eid:
                continue
            st = (
                "✅"
                if x.get("done")
                else ("🟢" if is_ready(i, graph, issues) else "⏳")
            )
            bl = ", ".join(x.get("blocked_by") or []) or "–"
            lab = " ".join(f"`{lb}`" for lb in x.get("labels", []))
            lines.append(f"| {i} {ref(i)} | {x['title']} | {st} | {bl} | {lab} |")
        lines.append("")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--issue-map", default=ROOT / "planning" / "issue_map.json")
    args = p.parse_args(argv)
    wp, epics, issues = load()
    graph = validate(epics, issues)
    path = Path(args.issue_map)
    issue_map = json.loads(path.read_text()) if path.exists() else {}
    (ROOT / "planning" / "WORKPLAN.md").write_text(
        render(wp, epics, issues, graph, issue_map) + "\n"
    )
    n_ready = sum(is_ready(i, graph, issues) for i in issues)
    print(f"{len(epics)} epics, {len(issues)} issues, {n_ready} ready", file=sys.stderr)


if __name__ == "__main__":
    main()
