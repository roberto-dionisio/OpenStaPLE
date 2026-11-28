# BENCHMARKS

Owner: validator. Every SLURM job of the project is logged here.

## Job log

| date (UTC) | job id | nodes×GPUs | wall | QOS | purpose | result |
|------------|--------|-----------|------|-----|---------|--------|

## Pre-existing data (not from this project's jobs)

`hex_discr/perf` (user, 2026-11-22, jobs 65125939 old / 65125940 new), 4HEX 24^3x48 n_f=3,
from an equilibrated conf, MD time per trajectory:

| stack | 1 GPU | 2 GPU | 4 GPU | 8 GPU (2 nodes) | correct? |
|-------|-------|-------|-------|-----------------|----------|
| nvhpc 20.9 + OpenMPI 3.1.5 | 45.4 s | 26.7 s | — | 74.6 s | yes (ΔH ~ 0.05, plaq 0.607) |
| nvhpc 24.5 + HPC-X 2.19    | 44.3 s | 23.4 s | — | 11.8 s | **no** (ΔH ~ 1e7, plaq -5e-4) |

Same file, stout 1 GPU (old stack): 36.1 s/traj MD.

## Phase 0 baseline

(todo)
