Closes #

## What
<!-- the functions/classes ported, treams source (file:line) -->

## Validation
- [ ] golden data added or updated (`scripts/gen_golden.py`)
- [ ] oracle tests (`pytest -m oracle`) pass, with the max rel. error reported below
- [ ] jit/no-jit, vmap and K-axis consistency; grads finite where applicable
- [ ] discrepancies with treams documented in docs/treams_discrepancies.md

| function | max rel err vs treams | tolerance |
|---|---|---|

## Benchmarks
<!-- paste the benchmarks/run.py table (CPU; GPU if available) -->

## Docs
- [ ] docs/PORTING_MAP.md status updated
- [ ] ADR updated or added (if a decision was made)
