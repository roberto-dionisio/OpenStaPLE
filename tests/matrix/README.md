# G-bit gate (Phase 4 R0)

1. `tests/matrix/build_matrix.sh <git-ref> <label>` — exports the ref (git archive, no checkout) to
   `runs/matrix/<label>/src` and builds 9 geometries × 3 stacks (`old` nvhpc 20.9 + OpenMPI 3.1.5, `new` nvhpc 24.5 +
   HPC-X, `newq` new + `--with-quda`): TLSM 24^4 on 1/2/4 ranks, 24^3×32 on 4/8 ranks, 8^4 on 1/2 ranks, DBW2 8^4 2 ranks,
   Wilson 8^4 2 ranks (parity flip with NRANKS_D3 > 1). Build dirs `build_<stack>_<geom>`.
2. `REFM=runs/matrix/<A>/src NEWM=runs/matrix/<B>/src sbatch tests/matrix/job_gate.sh` — per stack and geometry:
   seed conf, no-random 1-trajectory `main` dp and sp, `inverter_multishift_test`, REF vs NEW compared byte by byte;
   plus `quda_ref_check` on `reference_data` (L8 charged, L24); prints one PASS/FAIL table and `G-BIT: PASS|FAIL`.

Status (2026-11-29 19:45 UTC): WORK IN PROGRESS. First self-check (old stack only, 8^4 geometries + 24^4 1r) submitted as job 65531577, result not yet read.
- Scripts written; matrix build of quda-port c3c9d11 started (`runs/matrix/c3c9d11/build.log`).
- Not yet validated: the self-check c3c9d11 vs c3c9d11 has not run; the per-geometry inputs (tools/test templates,
  imaginary mu + background fields, light mass 0.0018) may be slow on 24^4/24^3×32 within 30 min — next step: run it,
  then trim (fewer MD steps / heavier mass for the large geometries) or split into two jobs.
- Missing vs §1.5: deo_doe_test (broken with NRANKS_D3 > 1, pre-existing), DoRevTest, the 24^4 timing check (2 %).
- quda_ref_check PASS/FAIL is detected by grepping its output for FAIL/PASS (check the exact summary line).
- New-stack builds of the matrix were still compiling at 19:45; `newq` builds failed before fix 2026-11-29 19:41
  (`build_new_stack.sh` now passes `--with-quda-cuda`, required since Phase 3a) — rerun
  `ONLY=... PAR=1 tests/matrix/build_matrix.sh c3c9d11 c3c9d11` for the missing `newq_*` and remaining geometries.
- Subsets: `GEOMS=... STACKS=... REFCHECK=...` env vars of `job_gate.sh`; `ONLY=... PAR=1` of `build_matrix.sh`.
