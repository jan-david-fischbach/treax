# AGENTS.md: working on treax

This file is for coding agents (and humans) picking up work in this repository. Read it
fully before starting. Read `docs/ARCHITECTURE.md` next.

## What treax is

treax is a JAX port of [treams](https://github.com/tfp-photonics/treams). treams is the
**reference oracle**: every kernel must match it numerically (complex128, typically
rel 1e-12, never looser than treams' own test tolerances unless documented). The
wavenumber `k` is a **leading batch axis `K`** (ADR-001).

## Picking up an issue

The **GitHub issues are the single source of truth** for the workplan: epics are parent
issues (with sub-issues), milestones M0–M5 group phases, and dependencies are GitHub
"blocked by" relationships. Titles carry a stable id, for example `[2.5]`; ids starting
with `E` are epics.

1. Find a ready issue:
   `gh issue list --label status:ready --label agent-ready --search "no:assignee"`.
   Prefer `priority:P0`, then lower milestone numbers (M0 before M1 ...).
2. Check that its blockers are all closed:
   `gh api repos/{owner}/{repo}/issues/<n>/dependencies/blocked_by --jq '.[] | [.number, .state, .title]'`.
   The `status:*` labels are maintained by `.github/workflows/unblock.yml`, but verify.
3. Claim it. Assign yourself if possible, comment "Claimed by <agent/session>",
   and swap the label: `gh issue edit <n> --add-label status:in-progress --remove-label status:ready`.
4. Branch: `git switch -c issue-<n>-<short-slug>`.
5. Read the treams source named in the issue. The treams sources are in the treams repo, or
   in the installed package, which ships the Cython `.pyx` only in the sdist. Clone
   https://github.com/tfp-photonics/treams for reading. Read treams' tests for that
   function in `tests/unit/`.
6. If the issue is too big (size:L), split it into new issues (see "Managing issues"
   below) and note the split in the original issue.
7. Open a PR with `Closes #<n>`, the benchmark numbers, and any decisions made. Keep PRs
   focused on one issue.
8. If you find a problem outside your scope, open a new issue (see "Managing issues")
   instead of widening the PR.

Spikes (`type:spike`) end with an accepted ADR in `docs/adr/` and comments on the
affected downstream issues. Put prototype code in `benchmarks/spikes/`.

## Definition of Done (every feature issue)

- Implementation follows the conventions below and lives in the module named in
  `docs/PORTING_MAP.md`. Update the status column there.
- Tests in `tests/unit/test_<module>.py`:
  - golden data: add a generator to `scripts/gen_golden.py`, run it, and commit the `.npz`
    (< 1 MB);
  - live oracle tests marked `@pytest.mark.oracle` (random plus edge inputs);
  - edge cases (zeros, poles, branch cuts with ±0j, large orders), ported from treams'
    tests;
  - `treax.testing.jit_variants` (jit and no-jit), vmap and K-axis consistency;
  - finite gradients where the function is differentiable.
- Kernels get a benchmark case in `benchmarks/bench_<module>.py` (a `Case` with a
  parameter `grid`, see docs/benchmarks/README.md), and the numbers go in the PR.
  Reference results go in `docs/benchmarks/<issue id>.md` (for example `0.4.md`),
  written by `benchmarks/run.py --report`.
- Docstrings in google style that cite the treams source (`file.pyx:line`).
- Any deviation from treams goes in `docs/treams_discrepancies.md`, with a test.
- CI is green.

## Where things live (ownership table)

Files in one row change together. The focused check is what to run while iterating
(always with `timeout`, see "Commands"); CI runs everything.

| Area | Source (`src/treax/`) | Tests | Benchmarks | Focused check |
|---|---|---|---|---|
| Bessel, Hankel | `special/_bessel_sph.py`, `_bessel_cyl.py`, `_recurrence.py` | `test_special_bessel_{sph,cyl}.py`, `test_special_gradients.py` | `bench_special_bessel_{sph,cyl}.py` | `uv run pytest tests/unit/test_special_bessel_sph.py` |
| Legendre, harmonics, Wigner | `special/_legendre.py`, `_wigner3j.py`, `_wignerd.py` | `test_special_legendre.py`, `test_special_wigner*.py` | `bench_special_legendre.py`, `bench_special_wignerd.py` | `uv run pytest tests/unit/test_special_legendre.py` |
| Vector waves | `special/_waves.py`, `_coord.py` | `test_special_waves.py`, `test_special_coord.py` | `bench_special_waves.py`, `bench_waves.py` | `uv run pytest tests/unit/test_special_waves.py` |
| Translation coefficients | `special/_translation.py`, `sw.py`, `cw.py`, `pw.py` | `test_special_translation.py`, `test_sw.py`, `test_cw.py`, `test_pw.py` | `bench_special_translation.py`, `bench_e5.py` | `uv run pytest tests/unit/test_sw.py` |
| Other special functions | `special/_erf.py`, `_expint.py`, `_integrals.py`, `_misc.py` | `test_special_{erf,expint,integrals,intkambe,misc}.py` | `bench_special*.py` | `uv run pytest tests/unit/test_special_integrals.py` |
| Lattice sums | `lattice/` | `test_lattice_*.py`, `tests/integration/test_compare_direct_sum.py` | `bench_lattice_*.py` | `uv run pytest tests/unit/test_lattice_lsum.py` |
| Mie, Fresnel | `coeffs.py` | `test_coeffs_*.py` | `bench_e5.py` | `uv run pytest tests/unit/test_coeffs_mie.py` |
| Bases, PhysicsArray, operators, fields | `core/_bases.py`, `_physicsarray.py`, `_operators.py`, `_fields.py` | `test_core_{bases,physicsarray,operators,fields}.py` | | `uv run pytest tests/unit/test_core_fields.py` |
| T-matrices, S-matrices, lattices, materials | `core/_tmatrix.py`, `_smatrix.py`, `_lattice.py`, `_material.py` | `test_core_{tmatrix,tmatrixc,smatrix,lattice,material}.py`, `tests/examples/` | `examples_timing.py`, `compare_treams_rs.py` | `uv run pytest tests/unit/test_core_tmatrix.py` |
| Test helpers | `testing/` | `test_testing.py`, `test_tolerances.py`, `test_suite_rules.py` | | `uv run pytest tests/unit/test_suite_rules.py` |
| Benchmark harness | | `test_bench_harness.py` | `run.py`, `compare_treams_rs.py` | `uv run pytest tests/unit/test_bench_harness.py` |

## Rules that are easy to break

- **Never loosen a tolerance or weaken a check to make a test pass.** Find out which
  side is wrong (treax, treams, the reference or the test) and state the reason for
  every tolerance that is not a `treax.testing` constant.
- **Agreement before speed.** A performance change keeps the oracle and golden tests
  green, and a benchmark that compares two implementations checks that their results
  agree before it reports a time (`benchmarks/compare_treams_rs.py` does).
- **Keep every measurement.** Slower cases and failed runs stay in the report with a
  note; do not rerun a case until it looks better. Benchmark on an idle machine with
  the same CPU set for both sides (`taskset`); see "Comparing implementations" in
  `docs/benchmarks/README.md`.
- **Watch the compile time.** XLA compiles every copy of a kernel separately: a Python
  loop over particles inside `jit` multiplies the compile time (batch them, e.g.
  `TMatrix.spheres`), and `lax.cond` compiles both branches. Report the first-call
  time next to the warm time when a change touches a kernel.

## Commands

```bash
uv sync --extra test --extra bench     # minimal dev env (CPU JAX)
uv sync --extra dev                    # + treams oracle, h5py, ruff
uv run pytest                          # all tests (oracle tests auto-skip without treams)
uv run pytest -m oracle                # live comparison with treams
uv run pytest --runslow                # include slow tests
uv run ruff check . && uv run ruff format --check .
uv run python scripts/gen_golden.py [name]           # regenerate golden data
uv run python benchmarks/run.py --quick [--filter x] # benchmarks
uv run python benchmarks/run.py --grid k=1,64 n=1e2,1e4 --out new.json  # grid sweep
uv run python benchmarks/run.py --report docs/benchmarks/<id>.md       # reference file
uv run python benchmarks/run.py --compare old.json new.json            # regressions
uv sync --extra bench --extra cuda  # then run.py --report: GPU benchmarks (local only, no GPU CI)
uv run python scripts/unblock.py <closed issue> [--dry-run] # relabel unblocked issues (gh CLI)
```

**Always go through `uv run`.** Run every Python command, test, linter and script as
`uv run <cmd>` (`uv run pytest`, `uv run ruff ...`, `uv run python script.py`). Do not call
`.venv/bin/python`, a system `python`/`python3` or a hard-coded uv binary path, and do not
activate a venv or set `PYTHONPATH`. uv resolves the locked environment of the checkout
it runs in, which also works inside git worktrees. Write commands in docs, docstrings, PR
descriptions and agent prompts the same way. `uv.lock` needs a recent uv: if uv fails to
parse it, run `uv self update` (uv 0.5.4 is too old). Install the git hook through uv as
well: `uv tool install pre-commit && pre-commit install`. Do not commit with `--no-verify`.

If `VIRTUAL_ENV` points at another project, prefix uv commands with `env -u VIRTUAL_ENV`.
Run long commands with a `timeout`. The first `uv sync` downloads jaxlib (~90 MB).

**Run only the relevant tests locally.** While iterating, run a single test
(`timeout 600 uv run pytest tests/unit/test_<module>.py -x -k <name>`), and before
pushing run your own test file(s). Do not run the full suite locally; CI runs it on every
push. Always wrap test runs in `timeout`, and use `--durations=10` to find slow tests.
If a single test file needs more than a few minutes, the usual cause is XLA compile time
(for example a large unrolled `fori_loop`, or a no-jit call that recompiles for every
shape). Fix the compile cost; do not wait it out.

**Keep the default suite fast.** Compiled executables are reused across test modules,
xdist workers and runs through JAX's persistent compilation cache
(`.pytest_cache/jax`, set up in `tests/conftest.py`; `--no-jax-cache` disables it). Write
tests that reuse compilations: batch several cases into one call instead of one call
per case, and prefer one `check_transformations` battery per code path. Order-2
gradients belong in `tests/unit/test_special_gradients.py`, not in every battery. Mark a
test `@pytest.mark.slow` only if it cannot be made cheaper and cheaper tests cover the
same code. CI does not run slow tests; run them locally (`uv run pytest --runslow -m
slow tests/unit/test_<module>.py`) after larger changes to the code they cover.

## Multi-agent workflow

When a coordinator agent hands issues to worker agents:

- **One fresh worker per task.** Give each new issue to a newly spawned worker, not to a
  worker that is resumed with the previous task's context. That context wastes tokens and
  the worker carries stale assumptions into the new task. If a worker has to stop in the
  middle of an issue, it commits its WIP and posts a handoff comment on the issue (findings,
  decisions, next steps). The next worker starts from that comment.
- A worker resumed for the *same* task (after an interruption, or to fix CI) keeps its
  context.
- Each worker uses its own git worktree, and keeps new benchmark cases in their own
  `benchmarks/bench_<module>.py` so that parallel PRs don't conflict.
- Workers open PRs and wait for green CI. The coordinator reviews and merges them.

## Conventions (summary; details in docs/ARCHITECTURE.md)

- **Shapes:** `k` has shape `(K,)` → outputs `(K, ...)`. Layer-0 functions are elementwise
  and broadcast over all leading axes.
- **Static vs dynamic:** mode indices, lmax, 3j tensors and lattice point sets are host
  NumPy and static (they fix shapes). k, positions, radii and materials are JAX arrays.
- **Order tables:** `f_table(nmax, z) -> (*z.shape, nmax+1)`. Scalar treams-style
  `f(n, z)` wrappers gather from the table.
- **No data-dependent Python control flow.** Use `jnp.where` with the double-where
  pattern for singular branches. Never raise inside kernels: return NaN or 0 like treams.
- **dtype:** x64 is enabled on import. Derive dtypes from the inputs
  (`jnp.result_type`) and never hard-code float64.
- **API names and argument order follow treams** unless an ADR says otherwise.
- **Data structures:** `equinox.Module` for layer 3 (ADR-003). chex for shape asserts in
  tests.
- **Tolerances:** use the constants in `treax.testing` and justify any loosening in a
  comment.

## Layout

```
src/treax/special/   layer 0/1: special functions, vector waves   (epics E2, E3)
src/treax/lattice/   layer 1: lattice sums                        (E4)
src/treax/{sw,cw,pw,coeffs}.py  layer 2 kernels                   (E5)
src/treax/core/      layer 3 API                                  (E6)
src/treax/testing/  tolerances, golden loading, jit_variants, check_transformations
tests/unit, tests/golden   tests and treams golden data
benchmarks/          run.py harness, bench_*.py cases, spikes/
docs/                ARCHITECTURE, adr/, PORTING_MAP, treams_discrepancies, benchmarks/
scripts/             gen_golden (treams golden data)
```

## Managing issues (the workplan lives on GitHub only)

Do not keep plans, task lists or dependency graphs in the repository. Put them in issues.

- **New issue:** use a template (task, spike or epic). The title is `[<id>] <area>: <what>`,
  with the next free id in the epic (for example `[2.13]`). Add labels (`type:*`, `layer:*`,
  `priority:*`, `size:*`, `status:ready|blocked`, and `agent-ready` if it is fully
  specified) and the epic's milestone.
- **Parent epic** (sub-issue link):
  `gh api -X POST repos/{owner}/{repo}/issues/<epic>/sub_issues -F sub_issue_id=<issue database id>`.
  Get the database id with `gh api repos/{owner}/{repo}/issues/<n> --jq .id`.
- **Dependencies:**
  `gh api -X POST repos/{owner}/{repo}/issues/<n>/dependencies/blocked_by -F issue_id=<blocker database id>`.
  Also write "Blocked by #x" in the body for readability.
- **Overview:** the milestones page, the epic issues (sub-issue progress), and the
  "treax" GitHub Project board.
