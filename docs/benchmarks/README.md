# Benchmark reports

One file per spike or benchmark issue (`e1.1.md`, `e3.7.md`, ...). Each file records the
hardware, the JAX version and the markdown table printed by `benchmarks/run.py`.

## Bootstrap baseline (2026-09-26)

CPU (local workstation), JAX 0.10.1, treams 0.4.7:

| case | size | backend | compile [s] | treax [s] | treams [s] | speedup |
|---|---|---|---|---|---|---|
| special.car2sph | 1000 | cpu | 0.10 | 1.204e-04 | 2.200e-04 | 1.83x |
| special.car2sph | 1000000 | cpu | 0.10 | 1.996e-02 | 2.082e-01 | 10.43x |
