"""Swap `status:blocked` -> `status:ready` on issues whose blockers are all closed.

Called by `.github/workflows/unblock.yml` when an issue is closed, and runnable
locally (needs an authenticated `gh` CLI, standard library only):

    uv run python scripts/unblock.py 42                 # issue #42 was just closed
    uv run python scripts/unblock.py 42 --dry-run       # only report what would change
    uv run python scripts/unblock.py 42 --repo owner/name

For every issue that the closed issue blocks (GitHub issue dependencies API,
`issues/<n>/dependencies/blocking`), the script checks all of that issue's
blockers (`issues/<m>/dependencies/blocked_by`). If none is open, the issue is
open and carries `status:blocked`, the label is replaced by `status:ready` and a
comment is posted. Issues without `status:blocked` (e.g. already
`status:in-progress`) are left alone.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

BLOCKED = "status:blocked"
READY = "status:ready"


def gh(*args: str) -> str:
    return subprocess.run(
        ["gh", *args], check=True, capture_output=True, text=True
    ).stdout


def gh_api_list(path: str) -> list[dict]:
    # --paginate --slurp yields a list of pages; flatten it.
    pages = json.loads(gh("api", "--paginate", "--slurp", path))
    return [item for page in pages for item in page]


def default_repo() -> str:
    repo = os.environ.get("GITHUB_REPOSITORY")
    if repo:
        return repo
    return gh(
        "repo", "view", "--json", "nameWithOwner", "--jq", ".nameWithOwner"
    ).strip()


def unblock(repo: str, closed: int, dry_run: bool = False) -> list[int]:
    """Relabel issues unblocked by closing `closed`; return their numbers."""
    changed = []
    for dep in gh_api_list(f"repos/{repo}/issues/{closed}/dependencies/blocking"):
        n = dep["number"]
        issue = json.loads(gh("api", f"repos/{repo}/issues/{n}"))
        labels = {lab["name"] for lab in issue["labels"]}
        blockers = gh_api_list(f"repos/{repo}/issues/{n}/dependencies/blocked_by")
        still_open = [b["number"] for b in blockers if b["state"] == "open"]
        if issue["state"] != "open":
            print(f"#{n}: closed, skipping")
        elif still_open:
            print(f"#{n}: still blocked by {', '.join(f'#{b}' for b in still_open)}")
        elif BLOCKED not in labels:
            print(f"#{n}: all blockers closed but no {BLOCKED} label, leaving as is")
        else:
            print(f"#{n}: all blockers closed -> {READY}")
            changed.append(n)
            if dry_run:
                continue
            gh("issue", "edit", str(n), "--repo", repo,
               "--add-label", READY, "--remove-label", BLOCKED)  # fmt: skip
            body = (
                f"All blockers are closed (last: #{closed}). "
                f"This issue is now `{READY}`."
            )
            gh("issue", "comment", str(n), "--repo", repo, "--body", body)
    return changed


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("closed", type=int, help="number of the issue that was closed")
    p.add_argument("--repo", default=None, help="owner/name (default: current repo)")
    p.add_argument("--dry-run", action="store_true", help="do not modify issues")
    a = p.parse_args()
    unblock(a.repo or default_repo(), a.closed, a.dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
