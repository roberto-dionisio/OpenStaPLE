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
| 0.1 | Build quda-port HEAD (imports) with the old stack; regression suite; hex_smearing_test | validator | **done**: all targets build in 6 geometries; hex test PASSED; `tests/regression/` (replaces the unusable `tools/test`): HEAD bit-identical to master (1-traj DP/SP, multishift, Deo/Doe, 1 & 2 ranks) (a7f3570, d520b4c) |
| 0.2 | Baseline 24^4 2+1 stout (new_LCP setup) on 1 node / 4 GPU | validator | **done** (f99074f, bb41544, 43dee0f, b1ba099): 43.9 s/traj (prod. meas), MD 37.7 s, acc 8/8, <dH> +0.012; multishift CG = 85% of wall, GPU busy only ~44% (latency bound); 1/2/4 GPU 52.7/48.7/42.2 s; 24^3x32 2 nodes 3.2x SLOWER than 1 node (OpenMPI 3.1.5: openib fails -> TCP) |
| 0.4 | Toolchain-independent reference data (old stack): smeared conf + phases, Doe/Deo, multishift X_i, fermion & gauge force, 24^4 and 8^4 with charge/mu; `tests/reference/` | validator | **done** (`09ff7a8`, `77fcbc0`): `benchmark/reference_data/{L24_b3.750_conf7000, L8_b3.750_charged, L8_b3.750_charged_DBW2}/{1r,2r}`; 1r vs 2r agree (links/Doe/gauge force bitwise, solves/forces 1e-14..2e-13); numpy D_oe reproduces OSP to 2e-16 |
| 0.5 | Fix pre-existing master bugs: `DoRevTest` crash (`conf_acc_bkp` not on device) — needed for Phase 3 reversibility; `deo_doe_test` SIGFPE with NRANKS_D3>1 (`proc_per_node` = 0) | lead / validator | DoRevTest fix `36a8db5` **verified** (24^4 DP: conf err 7e-9, mom err 1.4e-8; SP 1e-3); deo_doe_test SIGFPE todo; also `MeasStout 1` aborts (`Meas/gauge_meas.c:34`, conf not present on device; production uses MeasStout 0) todo |
| 0.3 | Find and fix why nvhpc 24.5 / 25.11 builds give wrong results | quda-build (done) | **done**: two nvc front-end miscompiles (same on 24.5 and 25.11, any -gpu=cudaX.Y): `6e7c3a6` `2*mu + !parity` CSE (merged `a542844`); `9cb5a65` compute_loc_Lambda TMP scratch reuse; `ac59350` MPI_Finalize before acc shutdown (HPC-X exit segfault). Source scan: no other instances except PT-only `calc_S_*_defect` (HPT_utilities.c) — unchecked. nvhpc 24.5 + HPC-X, 24^4 4 GPU, 8 traj: dH to 1e-8, plaq 1e-14, CG ±1, Q 5e-8 vs old stack and **25.4 s/traj vs 42.2 (1.66x)**, CG 0.315 vs 0.551 ms/iter. Validator: 9cb5a65+ac59350 bit-identical on old stack (3f73ed4) -> **MERGED** (`d40074e`) |
| 0.6 | nvhpc 24.5 + HPC-X stack for PRODUCTION (no QUDA): independent validation (validator task (2a)), then 2-node / 8-GPU scaling (24^3x32, 1 vs 2 nodes; old stack was 3.2x slower off-node via TCP) and 1-GPU throughput; PT runs on the new stack need a PT check (calc_S_*_defect) | validator | todo after current validation |
| 1.1 | Build QUDA (sm_80, MPI, staggered) + staggered tests on 1 GPU and 4 GPU | quda-build | QUDA installed (`quda-install`, nvcc 12.4 + gcc 12.2 + HPC-X 2.19, `scripts/leonardo/quda_env.sh`); tests exit 0 on 1 and 4 GPU (job 65414135); docs/BUILD_LEONARDO.md pending |
| A.1 | ARCHITECTURE.md | architect | done (9c66c12, ff95536, 8ca147a) |
| A.2 | QUDA_NOTES.md incl. Phase 2 proposal §9 | architect | done (ca26c19, ff95536, 8ca147a) |
| 2.1 | QUDA multishift behind `UseQuda` switch at `inverter_multishift_wrapper`; host staging; `quda_solver_test`, `quda_ref_check` | solver (worktree `wt-solver`, branch `wip/quda-solver`, head `bcea833`, pushed) | **implemented, author-tested**: dslash vs 2·D_OSP 2.7e-16, MatQuda vs 4·M 3.4e-16, vs reference data incl. charged 8^4 (X agree 1.2e-12/3.4e-12 at tol 1e-12), 1/2/4 ranks + Wilson identical, every shift within tol in double/single/half sloppy; 1-traj HMC UseQuda 0 vs 1: dH diff 3e-5, plaq 3e-12. Speed only 1.1-1.8x on the solve (host staging, recon-18 DP, bandwidth bound). QUDA bug: true_res_offset read out of bounds after refinement (interface_quda.cpp:3946) -> residuals rechecked with OSP operator (~1%). **Validator independent validation running** (full 24^4 HMC, 1 & 4 GPU) -> then merge |
| 2.2 | Speed: whole-traj profile with UseQuda 1; device-pointer spinors / gauge (no host staging); mixed precision for MD solves; assess recon-12/8 for neutral flavours via the ε-transform; safe exit with QUDA | solver | started 13:25 UTC |
| 3.x | Forces/MD: outer product + stout/HEX chain rule stay custom (QUDA has no smearing-force backprop); gauge force via computeGaugeForceQuda needs a separate resident field (only one gaugePrecise) | — | design after 2.1 |

### Speed so far, 24^4 production setup (s/traj; QUDA_SOLVER.md §8, BENCHMARKS.md)
| | 1 GPU | 4 GPU (1 node) |
|---|---|---|
| old stack (Phase 0) | 52.7 | 42.2 |
| nvhpc 24.5 + HPC-X, OpenACC solver (toolchain fixes) | 49.5 | 25.4 |
| + QUDA multishift, double, host staging (wip/quda-solver) | 44.4 | 18.4 |
QUDA path: solver still 74% of the trajectory; next levers: mixed-precision MD solves, device
staging (~5%), gauge MD (11% on 1 GPU, Phase 3).

### Immediate production win found in Phase 0 (no code change)
Throughput test (job 65416156): 24^4 as four independent 1-GPU streams per node = **268 traj/node-h**
vs 82 traj/node-h for one 4-GPU stream (3.3x). Until the QUDA path lands, production with several
independent streams should run 1 GPU per stream. (Told the user 2026-11-28.)

### Jobs
See `BENCHMARKS.md` job log.

### Open questions for the user
- Reference setup: `new_LCP/L24_T24_b3.750` is 24^4 (nt=24) although its sbatch job name says
  L24_T32. We use 24^4 as the Phase 0 reference unless told otherwise.
- (answered 2026-11-28) PT is OUT OF SCOPE for the first QUDA milestone: plain RHMC only; PT
  builds keep the OpenACC path and are ported later.
- (answered 2026-11-28) `fermion_flow_meas` keeps OSP's two-link staggered flow operator (it may
  use QUDA for its inversions later).
