"""Create/update GitHub milestones, labels, epics, issues, sub-issues and dependencies
from planning/workplan.yaml. Idempotent: issues are matched by their "[<id>]" title
prefix, so re-running only creates what is missing (use --update to refresh bodies and
labels of existing issues).

Requires an authenticated `gh` (scopes: repo, project for --project).

Usage:
    uv run python scripts/create_issues.py [--repo owner/name] [--update] [--project]
                                           [--dry-run]
Writes planning/issue_map.json ({id: number}); then run scripts/render_workplan.py.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_workplan import load, validate  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TREAMS_URL = "https://github.com/tfp-photonics/treams/blob/main/src/treams"

DOD = """
---
### Definition of Done (see AGENTS.md)
- [ ] Implementation in `src/treax/...` follows docs/ARCHITECTURE.md (leading `K` axis,
      static indices, no Python control flow on traced values)
- [ ] Tests: golden data from treams (`scripts/gen_golden.py`),
      `@pytest.mark.oracle` live comparison, edge cases, jit/no-jit
      (`treax.testing.jit_variants`), vmap/K-axis consistency, finite gradients
- [ ] Benchmark case in `benchmarks/` (kernels only), numbers in the PR description
- [ ] Docs: docstrings (google style, cite treams source), PORTING_MAP.md status,
      discrepancies documented in docs/treams_discrepancies.md
- [ ] `uv run ruff check . && uv run ruff format --check . && uv run pytest` pass
- [ ] PR body contains `Closes #<this issue>`
"""

DRY = False


def gh(*args, input=None, check=True):
    if DRY and args[0] == "api" and "-X" in args:
        print("DRY:", " ".join(args), file=sys.stderr)
        return {"number": 0, "id": 0}
    res = subprocess.run(
        ["gh", *args],
        input=json.dumps(input) if input is not None else None,
        capture_output=True,
        text=True,
    )
    if check and res.returncode != 0:
        raise RuntimeError(f"gh {' '.join(args)} failed: {res.stderr.strip()}")
    if res.returncode != 0:
        return None
    out = res.stdout.strip()
    return json.loads(out) if out.startswith(("{", "[")) else out


def api(method, path, body=None, check=True):
    args = ["api", "-X", method, path, "-H", "X-GitHub-Api-Version: 2022-11-28"]
    if body is not None:
        args += ["--input", "-"]
    return gh(*args, input=body, check=check)


def paginate(path):
    res = subprocess.run(
        ["gh", "api", "--paginate", "--slurp", path], capture_output=True, text=True
    )
    if res.returncode != 0:
        raise RuntimeError(res.stderr)
    return [x for page in json.loads(res.stdout) for x in page]


def title_id(title):
    if title.startswith("[") and "]" in title:
        return title[1 : title.index("]")]
    return None


def issue_body(x, epics, issues, graph, nums, epic_num):
    parts = [f"**Epic:** #{epic_num}" if epic_num else f"**Epic:** {x['epic']}", ""]
    if x.get("treams"):
        parts.append("**treams source to port:**")
        for t in x["treams"]:
            path = t.split(":")[0].split(" ")[0]
            parts.append(f"- [`{t}`]({TREAMS_URL}/{path})")
        parts.append("")
    parts += [x["body"].strip(), ""]
    raw = x.get("blocked_by") or []
    if raw:
        refs = []
        for b in raw:
            if b in epics:
                refs.append(f"epic {b} (#{nums.get(b, '?')}, all sub-issues)")
            else:
                refs.append(f"#{nums.get(b, '?')} [{b}]")
        parts.append("**Blocked by:** " + ", ".join(refs))
    else:
        parts.append("**Blocked by:** nothing, ready to start")
    return "\n".join(parts) + "\n" + DOD


def epic_body(e, issues, nums):
    lines = [e["body"].strip(), "", "### Issues", ""]
    for i, x in issues.items():
        if x["epic"] == e["id"]:
            lines.append(f"- [ ] #{nums.get(i, '?')} [{i}] {x['title']}")
    lines += ["", "See planning/WORKPLAN.md for the dependency graph."]
    return "\n".join(lines)


def topo(graph):
    order, seen = [], set()

    def visit(n):
        if n in seen:
            return
        seen.add(n)
        for b in graph[n]:
            visit(b)
        order.append(n)

    for n in graph:
        visit(n)
    return order


def main(argv=None):
    global DRY
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default=None)
    p.add_argument("--update", action="store_true", help="refresh existing bodies")
    p.add_argument("--project", action="store_true", help="create/fill Projects board")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    DRY = args.dry_run

    wp, epics, issues = load()
    graph = validate(epics, issues)
    repo = args.repo or gh("repo", "view", "--json", "nameWithOwner")["nameWithOwner"]
    print(f"repo: {repo}", file=sys.stderr)

    # labels
    for lb in wp["labels"]:
        gh(
            "label", "create", lb["name"], "--repo", repo, "--force",
            "--color", lb["color"], "--description", lb["description"],
        )  # fmt: skip
    print(f"labels: {len(wp['labels'])}", file=sys.stderr)

    # milestones
    existing_ms = {m["title"]: m["number"] for m in paginate(
        f"repos/{repo}/milestones?state=all&per_page=100")}  # fmt: skip
    ms = {}
    for m in wp["milestones"]:
        if m["title"] not in existing_ms:
            r = api("POST", f"repos/{repo}/milestones",
                    {"title": m["title"], "description": m["description"]})  # fmt: skip
            existing_ms[m["title"]] = r["number"]
        ms[m["id"]] = existing_ms[m["title"]]
    print(f"milestones: {len(ms)}", file=sys.stderr)

    # existing issues
    existing = {}
    for it in paginate(f"repos/{repo}/issues?state=all&per_page=100"):
        if "pull_request" not in it and title_id(it["title"]):
            existing[title_id(it["title"])] = it
    nums = {k: v["number"] for k, v in existing.items()}
    ids = {k: v["id"] for k, v in existing.items()}

    def upsert(key, title, body, labels, milestone, state="open"):
        payload = {"title": title, "body": body, "labels": labels,
                   "milestone": milestone}  # fmt: skip
        if key in existing:
            if args.update:
                api("PATCH", f"repos/{repo}/issues/{nums[key]}", payload)
            return False
        r = api("POST", f"repos/{repo}/issues", payload)
        nums[key], ids[key] = r["number"], r["id"]
        if state == "closed":
            api("PATCH", f"repos/{repo}/issues/{r['number']}",
                {"state": "closed", "state_reason": "completed"})  # fmt: skip
        print(f"  created #{r['number']} {title}", file=sys.stderr)
        return True

    # epics first (bodies refreshed at the end once issue numbers are known)
    for eid, e in epics.items():
        upsert(eid, f"[{eid}] {e['title']}", e["body"], ["epic"], ms[e["milestone"]])

    # issues in topological order so blocker numbers are known
    created = []
    for i in topo(graph):
        x = issues[i]
        done = bool(x.get("done"))
        ready = all(issues[b].get("done") for b in graph[i])
        status = [] if done else ["status:ready" if ready else "status:blocked"]
        body = issue_body(x, epics, issues, graph, nums, nums.get(x["epic"]))
        if upsert(i, f"[{i}] {x['title']}", body, x.get("labels", []) + status,
                  ms[epics[x["epic"]]["milestone"]],
                  "closed" if done else "open"):  # fmt: skip
            created.append(i)

    # epic bodies with task lists
    for eid, e in epics.items():
        if eid in existing and not args.update and not created:
            continue
        api("PATCH", f"repos/{repo}/issues/{nums[eid]}",
            {"body": epic_body(e, issues, nums)})  # fmt: skip

    # sub-issues + dependencies (only for newly created issues unless --update)
    todo = list(issues) if args.update else created
    dep_fail = 0
    for i in todo:
        x = issues[i]
        api("POST", f"repos/{repo}/issues/{nums[x['epic']]}/sub_issues",
            {"sub_issue_id": ids[i]}, check=False)  # fmt: skip
        for b in graph[i]:
            r = api("POST", f"repos/{repo}/issues/{nums[i]}/dependencies/blocked_by",
                    {"issue_id": ids[b]}, check=False)  # fmt: skip
            dep_fail += r is None
    if dep_fail:
        print(f"WARNING: {dep_fail} dependency links failed (already exist or API "
              "unavailable); 'Blocked by' in bodies is authoritative.",
              file=sys.stderr)  # fmt: skip

    # project board
    if args.project and not DRY:
        owner = repo.split("/")[0]
        projects = gh("project", "list", "--owner", owner, "--format", "json")
        proj = next((q for q in projects["projects"] if q["title"] == "treax"), None)
        if proj is None:
            proj = gh("project", "create", "--owner", owner, "--title", "treax",
                      "--format", "json")  # fmt: skip
            gh("project", "link", str(proj["number"]), "--owner", owner,
               "--repo", repo, check=False)  # fmt: skip
        for key in [*epics, *issues]:
            gh("project", "item-add", str(proj["number"]), "--owner", owner,
               "--url", f"https://github.com/{repo}/issues/{nums[key]}",
               check=False)  # fmt: skip
        print(f"project: {proj.get('url', proj['number'])}", file=sys.stderr)

    nums["_repo_url"] = f"https://github.com/{repo}"
    (ROOT / "planning" / "issue_map.json").write_text(json.dumps(nums, indent=1))
    print(f"done: {len(created)} issues created", file=sys.stderr)


if __name__ == "__main__":
    main()
