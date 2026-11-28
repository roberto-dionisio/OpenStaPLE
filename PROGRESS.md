# PROGRESS — OpenStaPLE → QUDA

Lead-owned handoff file. Newest session on top.

## Session 1 — 2026-11-28 (start 11:15 UTC; window ends 2026-11-29 20:00 UTC)

### Done
- Consolidated the uncommitted work found in the user's scratch onto `quda-port`, so the port
  is built on top of it (no merge conflicts later). Branch `local-features` = imports only
  (can be fast-forwarded into `master` independently of the QUDA work):
  - `dc4aaf9` fermion gradient-flow measurement (`fermion_flow_meas`, `fftest`) — from
    `ferm_flow_test/OpenStaPLE` (2026-11-08) + `ffval_claude/src_copy/src/tools/fftest.c`
  - `94b2139` 4HEX (HEX fermion smearing + force chain rule, `hex_smearing_test`) and
    `ACTION_TYPE DBW2` — from `hex_discr/OpenStaPLE` (2026-11-21)
  - `af99ac2` MPI conf send/recv count fix (MPI_DOUBLE, avoids int overflow) — from `pt_scaling/OpenStaPLE`
  - `67fe97f` PT dS/dc Fisher-metric measurement (`OPENSTAPLE_DSDC_EVERY`) — from `pt_scaling/OpenStaPLE`
  - `98cbfb6` build script for nvhpc 24.5 + HPC-X 2.19 — from `hex_discr/perf`
  - Not imported: `*.bak_*`, generated `sp_*` files, `fermion_flow.pdf` (doc/ ignores PDFs; it
    is at `ferm_flow_test/OpenStaPLE/fermion_flow.pdf`), run data, `LineaFisica.txt`, `1k`.
  - The imports were not yet compiled in this tree: first task of the validator.
- QUDA cloned to `/leonardo_work/INF26_npqcd/rdionisi/quda/src`, pinned at develop `af7e150`
  (2026-11-10), local branch `openstaple-pin`.

### Key facts found (pre-existing data, `hex_discr/perf`, jobs 65125939/65125940, 2026-11-22)
- **nvhpc 24.5 + HPC-X build of OpenStaPLE gives WRONG physics** (hex_smearing_test fails,
  ΔH ~ 1e7, plaquette ~ -5e-4 on a conf with plaquette 0.607). nvhpc 20.9 build is correct.
  QUDA needs a modern CUDA/MPI, so finding this miscompile is on the critical path.
- **Old stack scales badly off-node**: 4HEX 24^3x48, 1 GPU 45.4 s/traj MD, 2 GPU 26.7 s,
  8 GPU (2 nodes) 74.6 s (efficiency 8%). New stack (wrong results) 8 GPU 11.8 s.

### Task list
| # | Task | Owner | Status |
|---|------|-------|--------|
| 0.1 | Build quda-port HEAD (imports) with the old stack; regression suite; hex_smearing_test | validator | todo |
| 0.2 | Baseline 24^4 2+1 stout (new_LCP setup) on 1 node / 4 GPU: s/traj, breakdown, acc, ΔH, plaq; nsys | validator | todo |
| 0.3 | Find and fix why nvhpc 24.5 / 25.11 builds give wrong results | quda-build | todo |
| 1.1 | Build QUDA (sm_80, MPI, staggered) + staggered tests on 1 GPU and 4 GPU | quda-build | todo |
| A.1 | ARCHITECTURE.md: hot path, data layouts, phases, halos, MD/RHMC structure | architect | todo |
| A.2 | QUDA_NOTES.md: mapping of each layout/kernel to QUDA API (develop af7e150) | architect | todo |
| 2.x | Solver port | — | after 0.x, 1.1, A.x |

### Jobs
See `BENCHMARKS.md` job log.

### Open questions for the user
- Reference setup: `new_LCP/L24_T24_b3.750` is 24^4 (nt=24) although its sbatch job name says
  L24_T32. We use 24^4 as the Phase 0 reference unless told otherwise.
