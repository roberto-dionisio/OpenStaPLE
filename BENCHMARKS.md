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


### 0.3 Reference production setup, 24^4, 1 node / 4 GPUs (job 65414300)

Setup: copy of `new_LCP/L24_T24_b3.750/run1` (input, `.REMEZ`, `stored_conf.07000` as `save_conf`) in
`runs/baseline_24c24/job_65414300/` (outside the repo). 24^4, N_f = 2+1 rooted staggered (am_l = 0.013399, 2 pseudofermions;
am_s = 0.050296, 1 pf), 2 stout steps rho = 0.15, **TLSM** gauge action (binary prints "COMPILED WITH TREE-LEVEL SYMANZIK"),
beta = 3.75, Omelyan 2MN, NmdSteps 14, GaugeSubSteps 5, tau = 1, residue_md 1e-7, residue_metro 1e-8, double-precision MD,
mixed-precision CG, NRanks 4 along z (LOC 24^3x6), build `build_24c24_4r`, `mpirun -np 4`, PGI_ACC_BUFFERSIZE as in
`new_LCP/sbatcher.sh`. Input changes only: Ntraj 8, ThermNtraj 0, MaxRunTimeS 540/480, Seed 12345, MeasCool 1/0.
Production measurement settings (meas run): cooling 120 steps with Q every 10 steps every trajectory, gauge obs,
conf saved every trajectory (191 MB, SaveConfInterval 1), no fermion measurements (MeasEvery 1e8).

Start conf check: plaquette/rectangle of `stored_conf.07000` read by this build = 0.539556750039362210 / 0.300662970593871148,
**bit-identical** to line 7000 of the production `gauge_obs1765291945`.

| run | traj | MD s/traj | update s/traj | total s/traj | acc | <dH> | rms dH | <exp(-dH)> | <plaq> | CG-M iters/traj (MD) | CG ms/iter |
|-----|------|-----------|---------------|--------------|-----|------|--------|------------|--------|----------------------|------------|
| meas (production settings) | 8 | 37.71 ± 0.07 | 41.34 | **43.88 ± 0.20** | 8/8 | +0.012 | 0.053 | 0.989 | 0.53984 | 67624 (62452) | 0.557 |
| no cooling/topology meas   | 8 | 37.31 ± 0.06 | 40.89 | **42.15 ± 0.23** | 8/8 | +0.012 | 0.053 | 0.989 | 0.53984 | 67624 (62452) | 0.551 |
| production history (run1, last 500 traj, commit 027185d) | 500 | 37.49 ± 0.06 | 41.03 | 43.70 ± 0.30 | 0.968 | +0.0013 | 0.080 | 1.002 | 0.540036 ± 0.000013 (last 2000) | 67646 (62469) | — |

- update = MD setup (stouting + first rational inversion, 1.8 s) + MD (37.3 s) + Metropolis (last inversion + action, 1.7 s);
  total adds gauge measurements, conf save (≈1.3 s) and, in the meas run, cooling/topology (≈1.7 s/traj).
- The two runs are **bit-identical trajectory by trajectory** (same seed; dH, plaquette, CG counts): cooling does not touch
  the RNG or the conf. Timings and CG counts agree with the production history (same algorithm, commit 027185d vs 5cf95b5).
- Per-trajectory values: `python3 tests/baseline/summarize_run.py <rundir>`.

| traj | dH | plaquette | MD s | total s (meas) | CG-M tot / MD / FI / LI |
|------|----|-----------|------|----------------|-------------------------|
| 7001 | +0.0474 | 0.5394057545 | 37.69 | 44.34 | 67626 / 62463 / 2630 / 2533 |
| 7002 | -0.0350 | 0.5396852835 | 37.71 | 43.79 | 67646 / 62479 / 2634 / 2533 |
| 7003 | +0.0031 | 0.5396150135 | 37.58 | 43.68 | 67329 / 62163 / 2617 / 2549 |
| 7004 | -0.0357 | 0.5398555640 | 37.76 | 43.85 | 67674 / 62509 / 2621 / 2544 |
| 7005 | +0.0104 | 0.5398955159 | 37.75 | 43.84 | 67676 / 62514 / 2630 / 2532 |
| 7006 | -0.0467 | 0.5401629693 | 37.72 | 43.83 | 67616 / 62437 / 2630 / 2549 |
| 7007 | +0.1214 | 0.5399625243 | 37.81 | 43.91 | 67800 / 62616 / 2632 / 2552 |
| 7008 | +0.0313 | 0.5401705461 | 37.70 | 43.80 | 67625 / 62436 / 2640 / 2549 |
