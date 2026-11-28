# BENCHMARKS

Owner: validator. Every SLURM job of the project is logged here.

## Job log

| date (UTC) | job id | nodes×GPUs | wall | QOS | purpose | result |
|------------|--------|-----------|------|-----|---------|--------|
| 2026-11-28 11:37 | 65414300 | 1×4 | (running) | dbg | P0: hex_smearing_test; 24^4 baseline 4 GPU (meas / no meas / nsys) | hex test PASSED; see Phase 0 |

## Pre-existing data (not from this project's jobs)

`hex_discr/perf` (user, 2026-11-22, jobs 65125939 old / 65125940 new), 4HEX 24^3x48 n_f=3,
from an equilibrated conf, MD time per trajectory:

| stack | 1 GPU | 2 GPU | 4 GPU | 8 GPU (2 nodes) | correct? |
|-------|-------|-------|-------|-----------------|----------|
| nvhpc 20.9 + OpenMPI 3.1.5 | 45.4 s | 26.7 s | — | 74.6 s | yes (ΔH ~ 0.05, plaq 0.607) |
| nvhpc 24.5 + HPC-X 2.19    | 44.3 s | 23.4 s | — | 11.8 s | **no** (ΔH ~ 1e7, plaq -5e-4) |

Same file, stout 1 GPU (old stack): 36.1 s/traj MD.

## Phase 0 baseline

All Phase 0 numbers: old stack only (nvhpc 20.9 = pgcc 20.9-0, CUDA 11.0 bundled, OpenMPI 3.1.5 bundled),
git `5cf95b5` (quda-port HEAD = master + imports), driver 535.274.02, A100-SXM-64GB.

### 0.1 Build check of the imports (2026-11-28, login node)

`autoreconf -f -i` once, then `tests/baseline/build_old_stack.sh <name> <ACTION> <LOC_N0..2> <LOC_N3> <NRANKS_D3>`
(out-of-tree `build_<name>/`, flags identical to `build/script_compile_Open_StaPLE_leo.sh`:
`pgcc -acc=noautopar -O3 -Minfo=all -ta=tesla:cc80 -DUSE_MPI_CUDA_AWARE -U__GNUC__`, `pgc++ -O3`; all tiles 8;
configures serialised with flock). Every build: configure ~15-30 s, `make -j8` 25-60 s.

| build dir | action | LOC_N0×N1×N2×N3 | NRANKS_D3 | global | src/ programs (11) | tools/ (4) |
|-----------|--------|-----------------|-----------|--------|--------------------|------------|
| build_24c24_4r | TLSM | 24×24×24×6  | 4 | 24^4 | all built | all built |
| build_24c24_2r | TLSM | 24×24×24×12 | 2 | 24^4 | all built | all built |
| build_24c24_1r | TLSM | 24×24×24×24 | 1 | 24^4 | all built | all built |
| build_24c32_8r | TLSM | 24×24×24×4  | 8 | 24^3×32 | all built | all built |
| build_reg8_1r  | TLSM | 8×8×8×8     | 1 | 8^4 | all built | all built |
| build_reg8_2r  | TLSM | 8×8×8×4     | 2 | 8^4 | all built | all built |

src/ programs: main, deo_doe_test, inverter_multishift_test, hex_smearing_test, checkinput, confconverter,
confrestart, gradflow_test, topo_timeslice_meas, fermion_flow_meas, fftest; tools/: rgen, rgenfo, ratnormalizer,
eval_ratapprox. **No compile errors**; the only warnings are the usual `restrict qualifier is ignored`
(390×). The imports (fermion flow, 4HEX + DBW2, PT dS/dc, MPI count fix) compile cleanly with the old stack.

### 0.2 Unit test: hex_smearing_test (job 65414300, build_24c24_1r, 1 GPU)

`./hex_smearing_test 2 12345` on 24^4 (the reference log `hex_discr/perf/logs/bench_bench_old_65125939.out` used
24^3×48, so the analytic values differ; the error levels are the check):

| check | this run (24^4) | reference (24^3×48, job 65125939) |
|-------|-----------------|-----------------------------------|
| gauge covariance max\|HEX(U^G) - G HEX(U) G^dag\| | 4.750e-15 | 3.234e-15 |
| HEX(0,0,rho) vs stout: links / Sigma | 2.563e-15 / 5.815e-15 | 2.532e-15 / 5.897e-15 |
| stout rho=0.13, FD rel.diff extrapolated | 1.15e-12 | 4.06e-11 |
| HEX (0.22,0.15,0.12), extrapolated | 1.38e-11 | 1.49e-11 |
| HEX (0,0.25,0.2), extrapolated | 1.25e-11 | 1.60e-12 |
| HEX (0.45,0.4,0.3), extrapolated | 4.31e-12 | 7.84e-11 |
| verdict | **PASSED: 0 failure(s)** | PASSED |
