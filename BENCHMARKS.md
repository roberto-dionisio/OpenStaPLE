# BENCHMARKS

Owner: validator. Every SLURM job of the project is logged here.

## Job log

| date (UTC) | job id | nodes×GPUs | wall | QOS | purpose | result |
|------------|--------|-----------|------|-----|---------|--------|
| 2026-11-28 11:37 | 65414300 | 1×4 | 14:37 | dbg | P0: hex_smearing_test; 24^4 baseline 4 GPU (meas / no meas / nsys 2020.3) | hex test PASSED; 43.9 / 42.2 s/traj; SDK nsys 2020.3 recorded no CUDA data |
| 2026-11-28 11:52 | 65414476 | 1×4 | 0:03 | dbg | P0 regression suite (REF master vs NEW) | FAILED: tools/test inputs lack the now-mandatory TopoMeasuresSettings group (wrapper fixed) |
| 2026-11-28 11:53 | 65414899 | 1×4 | 0:42 | dbg | P0 regression suite, retry | FAILED: seed conf not saved (needs SaveAllAtEnd 1; wrapper fixed) |
| 2026-11-28 11:54 | 65414960 | 1×4 | 4:23 | dbg | P0 regression suite REF master 7aef349 vs NEW (8^4, 1r/2r) | PASSED (NEW == REF bit-for-bit); 2 pre-existing tool bugs, see 0.2b |
| 2026-11-28 12:02 | 65415171 | 2×4 | 14:07 | dbg | P0 scaling 24^4 1/2 GPU, 24^3x32 4/8 GPU; PGI_ACC_TIME + nsys 2023.2 profiles | done, see 0.4, 0.5 (nsys 2023.2 run: 1 rank segfault) |
| 2026-11-28 12:16 | 65416156 | 1×4 | 5:29 | dbg | P0 node throughput: 4 concurrent 1-GPU and 2 concurrent 2-GPU 24^4 streams | 3.3× more traj/node-h with 4×1 GPU, see 0.6 |
| 2026-11-28 12:27 | 65416571 | 1×4 | — | dbg | DoRevTest after d586940 (standalone) | cancelled before start, merged into 65416942 |
| 2026-11-28 12:29 | 65416670 | 1×1 | — | dbg | 8^4 thermalisation (standalone) | cancelled before start, merged into 65416942 |
| 2026-11-28 12:39 | 65416942 | 1×4 | 4:11 | dbg | reference data (24^4, 8^4 charged TLSM/DBW2, 1r/2r) + 8^4 thermalisation + DoRevTest 1r/2r DP/SP | all done; rev_2r_sp re-run in the same allocation (REMEZ for residue_md 1e-4 missing at first) |
| 2026-11-28 12:52 | 65417738 | 1×4 | 0:12 | dbg | regression REF quda-port d9c6c0b vs NEW = d9c6c0b + wip/toolchain 961fa64 | aborted: MeasStout 1 in the inputs crashes (pre-existing, see below); MeasStout made a separate step |
| 2026-11-28 12:52 | 65417986 | 1×4 | 4:38 | dbg | same, retry | **PASSED**: NEW bit-identical to REF |
| 2026-11-28 13:24 | 65420992 | 1×4 | 4:35 | dbg | regression REF quda-port 3cd76cb vs NEW = 3cd76cb + wip/toolchain head f9f897a (0345c77 stouting.c compute_loc_Lambda + f9f897a main.c MPI finalize order) | **PASSED**: bit-identical |
| 2026-11-28 13:31 | 65421234 | 2×4 | 9:38 | dbg | QUDA solver validation (wip/quda-solver 25b8ec7 + toolchain f9f897a, nvhpc 24.5 + HPC-X): 24^4 8 traj, UseQuda 0/1 double/1 single on 4 GPU and 1 GPU, plain build | **PASS** (a,b,c), see below |
| 2026-11-28 17:57 | 65436545 | 2×4 | 13:37 | dbg | production readiness, quda-port 26519c0 new stack: 4 concurrent 1-GPU streams (UseQuda 0 / 1 double / 1 single), 24^3x32 1 vs 2 nodes (UseQuda 0 / 1 single), UCX transport, PT old vs new | streams and scaling done; PT runs aborted at start (restart needs `label_path.dat`, not copied) → re-run in 65437638 |
| 2026-11-28 18:12 | 65437638 | 2×4 | 12:31 | dbg | wip/quda-solver 9955db8 (device spinors/gauge) validation 1/4 GPU + PT old vs new re-run | **PASS** both, see below |
| 2026-11-29 18:29 | 65525757 | 2×4 | 5:04 | dbg | Phase 3a: wip/quda-solver 9f02ba1 QudaGaugeMD 0/1 vs quda-port 81a56a1, 1 and 4 GPU, DoRevTest | **PASS**, see below |
| 2026-11-29 19:41 | 65531577 | 2×4 | (queued) | dbg | Phase 4 R0 G-bit gate, first self-check quda-port c3c9d11 vs itself, old stack, 8^4 1r/2r TLSM, DBW2 2r, Wilson 2r, 24^4 1r | pending (WIP, see tests/matrix/README.md) |

## Pre-existing data (not from this project's jobs)

`hex_discr/perf` (user, 2026-11-22, jobs 65125939 old / 65125940 new), 4HEX 24^3x48 n_f=3,
from an equilibrated conf, MD time per trajectory:

| stack | 1 GPU | 2 GPU | 4 GPU | 8 GPU (2 nodes) | correct? |
|-------|-------|-------|-------|-----------------|----------|
| nvhpc 20.9 + OpenMPI 3.1.5 | 45.4 s | 26.7 s | — | 74.6 s | yes (ΔH ~ 0.05, plaq 0.607) |
| nvhpc 24.5 + HPC-X 2.19    | 44.3 s | 23.4 s | — | 11.8 s | **no** (ΔH ~ 1e7, plaq -5e-4) |

Same file, stout 1 GPU (old stack): 36.1 s/traj MD.

Note on the user's data (seen while copying, nothing modified): in `new_LCP/L24_T24_b3.750`, `run1/save_conf` and
`run3/save_conf` are truncated (184,549,376 bytes instead of 191,113,4xx for a 24^4 ILDG conf; run2/run4 are fine) and
the last restarts of those streams failed with `Error in reading file: ../../src/OpenAcc/io.c ,627` (logs 19250243,
18739192). Restarting them needs the last `stored_conf.*` (7000 for run1); gauge_obs lines after it would be orphaned.

## Phase 0 baseline

All Phase 0 numbers: old stack only (nvhpc 20.9 = pgcc 20.9-0, CUDA 11.0 bundled, OpenMPI 3.1.5 bundled),
git `1c7ec0e` (quda-port HEAD = master + imports), driver 535.274.02, A100-SXM-64GB.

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


### 0.2b Regression suite: master (7aef349, pre-import) vs quda-port HEAD, old stack (job 65414960)

`tools/test/regression.test.sh` cannot be used as is: it is interactive (`read`), does `git checkout -f` in the
working tree (forbidden in the shared tree), the input templates lack the now-mandatory `TopoMeasuresSettings`
group (parsing aborts), nothing creates the `conf_norndtest` it needs, and its `main` final check compares the V1
files with themselves. Wrapper in `tests/regression/`: `build_regression.sh` (REF = `git archive master` export,
no checkout; REF and NEW built with identical flags), `job_regression.sh` (inputs generated from the same templates as
`prepare_tbps.sh`: 3 flavours with imaginary mu and background fields, 2 stout steps, TLSM, 8^4; seed conf from 3 HMC
trajectories; shared no-random files), `compare_regression.py <jobdir>`.

| test | REF vs NEW, 1 rank | REF vs NEW, 2 ranks | 1 rank vs 2 ranks (NEW) |
|------|--------------------|---------------------|-------------------------|
| main dp (1 traj, DoNoRandomTest): GAS..FAF, plaq, rect, Polyakov, dH | **bit-identical** (dH 1.461268065788317) | **bit-identical** | rel 6e-10 (actions), 4e-10 (plaq/rect): limited by CG stopping (residue_md 1e-4, mixed prec.) |
| main sp MD | **bit-identical** (dH 1.435774165496696) | **bit-identical** | rel 4e-9 / 5e-9 |
| dirac (deo_doe_test, 1000 Deo/Doe/M^dag M), dp | max\|d\| 2e-16 (REF generated the vector, NEW read its %.18f text copy) | not run: pre-existing bug | — |
| dirac, sp | bit-identical | not run: pre-existing bug | — |
| inv (inverter_multishift_test, 15 shifts), dp / sp | bit-identical | bit-identical | rel 4e-13 / identical |
| mainrev (DoRevTest 1), dp / sp | not run: pre-existing bug (both) | — | — |

Verdict: **the imports do not change the stout RHMC path, the Dirac operator or the multishift solver** (bit-identical
to master on 1 and 2 ranks). Pre-existing bugs found (identical in master, not regressions; not fixed, for the owners):
1. `deo_doe_test` with NRANKS_D3>1 dies with SIGFPE at start: `devinfo.myrank % devinfo.proc_per_node` is evaluated
   (src/tests_and_benchmarks/deo_doe_test.c, `select_init_acc_device(...)` before `set_global_vars_and_fermions_from_input_file`)
   while proc_per_node is still 0.
2. Reversibility test (`DoRevTest 1`) aborts: `FATAL ERROR: data in update device clause was not found on device 1:
   name=conf_acc_bkp` at src/OpenAcc/update_versatile.c:403 (`#pragma acc update device(conf_acc_bkp[0:8])`,
   conf_acc_bkp not present on the device). So no working MD reversibility test exists today; Phase 3 needs one.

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
  the RNG or the conf. Timings and CG counts agree with the production history (same algorithm, commit 027185d vs 1c7ec0e).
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

### 0.4 Where the time goes: 24^4, 4 GPUs (jobs 65414300, 65415171)

Wall-clock budget per trajectory (unprofiled runs of 0.3; CG counts and `Timing Loops` printed by the code):

| part | s/traj | share of 43.9 s | source |
|------|--------|-----------------|--------|
| multishift CG, all inversions (MD 62.4k + first 2.6k + last 2.5k iterations × 0.551 ms) | **37.3** | **85%** | `Timing Loops` lines, CG-M-iters |
| everything else in MD + setup + Metropolis (gauge force, fermion force outer products, stout forward and chain rule, momentum/link updates, actions) | 3.6 | 8% | update 40.9 s − CG |
| gauge MD part of that: ipdot 3.1 ms + halo 2.0 ms + update 0.3 ms per gauge sub-step | ≈0.8 | 2% | GIPD*/GCOMM*/GMS*/GME* in md_diagnostics |
| gauge observables + save_conf every trajectory (191 MB) | 1.3 | 3% | total − update, no-meas run |
| cooling (120 steps) + topological charge | 1.7 | 4% | meas − no-meas |

GPU view (PGI_ACC_TIME with CUPTI, rank 0, 2 trajectories, `tests/baseline/profile_breakdown.py --acc`; the profiler
slows MD to 73 s/traj, the device times below are CUPTI GPU times):

| phase | GPU kernel s/traj | % of kernel time | top kernels |
|-------|-------------------|------------------|-------------|
| solver: Dirac Deo/Doe (bulk + 2 boundary kernels each) | 9.84 | 59.8 | acc_Doe_bulk 13.2%, acc_Deo_bulk 11.5%, acc_Doe_d3m 9.1% |
| solver: BLAS/linalg (multishift updates, reductions) | 4.73 | 28.7 | multiple_combine_in1_minus_in2x_factor_back_into_in1 7.3%, multiple1_combine_... 5.5%, real_scal_prod_loc_1Dcut 3.7% |
| gauge force (TLSM staples, ipdot) | 0.99 | 6.0 | improved staples typeA/B/C (d3c) ~0.9% each |
| stout force chain rule (sigma, lambda) | 0.33 | 2.0 | compute_sigma 1.7% |
| measurements/action | 0.26 | 1.6 | check_unitarity_device |
| link/momentum update | 0.18 | 1.1 | set_su3_soa_to_zero, mom_exp_times_conf |
| fermion force outer products | 0.12 | 0.7 | direct_product_of_fermions_into_auxmat |
| stouting (forward) | 0.01 | 0.1 | exp_minus_QA_times_conf |
| **total GPU kernel time** | **16.45** | 100 | vs 37.3 s of MD wall: GPU busy ≈ 44% |
| small host<->device transfers inside compute regions | 14.4 | — | 10.7 s in fermion_matrix.c, 3.6 s in fermionic_utilities.c |

Findings:
- The solver is ~90% of the GPU work and ~85% of the wall time; fermion force, gauge force and stouting together are
  <10%. QUDA's multishift CG is the first and by far the largest target.
- The OpenACC solver is **latency bound**, not bandwidth bound: per CG iteration rank 0 launches 6 Dirac kernels of
  20-30 us each (bulk 26-30 us, boundary slices 19-20 us for 1/6 of the volume) plus ~10 BLAS/reduction kernels, and
  every Deo/Doe compute region does a copyin + copyout of a few kB (12-15 us each, 139k launches per 2 traj; probably the
  loop indices declared outside the `#pragma acc kernels ... async(1)` regions in src/OpenAcc/fermion_matrix.c, which
  `kernels` copies in and out implicitly — not verified, for the solver owner). Reductions go through MPI_Allreduce every iteration.
- Halo exchange inside the node goes through OpenMPI smcuda (CUDA IPC peer copies, ~111 kB each) — PtoP memcpy in the
  nsys 2023.2 profile.
- Profiling tools: SDK 20.9 nsys 2020.3 records **no CUDA data** with driver 535 (empty report); nsys 2023.2
  (cuda/12.2 module) works but one rank segfaulted mid-trajectory (partial report used only to cross-check kernel
  durations); PGI_ACC_TIME needs the SDK CUPTI (`.../20.9/cuda/11.0/extras/CUPTI/lib64`) on LD_LIBRARY_PATH,
  otherwise ("libcupti.so not found") it reports host-side elapsed times only (this is why
  `hex_discr/perf/bench_summary.py`, which reads only `device time` lines, summed just 5.6 s).

### 0.5 Scaling of the old stack (job 65415171; no cooling; same start confs, seed 12345)

24^4 (new_LCP setup, start conf 7000), split along z:

| GPUs | build | MD s/traj | update s/traj | total s/traj | CG ms/iter | CG-M iters/traj | speed-up (total) vs 1 GPU |
|------|-------|-----------|---------------|--------------|------------|-----------------|---------------------------|
| 1 | build_24c24_1r (LOC 24^4) | 46.76 | 51.09 | 52.65 | 0.611 | 67826 | 1.00 |
| 2 | build_24c24_2r (LOC 24^3x12) | 43.06 | 47.24 | 48.67 | 0.612 | 67774 | 1.08 |
| 4 | build_24c24_4r (LOC 24^3x6), job 65414300 | 37.31 | 40.89 | 42.15 | 0.551 | 67624 | 1.25 |

(the 1- and 2-GPU runs shared node lrdn2042, on different GPUs.) The cost per CG iteration is almost independent of
the number of GPUs: going from 1 to 4 GPUs on one node gains 25% for 4× the GPUs (parallel efficiency 31%).

24^3x32 (`finita_taglia/L24_T32_b3.86847/run1`: beta 3.86847, am_l 0.005383, am_s 0.037884, otherwise the same
algorithm; start conf `stored_conf.51600`, copied to `runs/baseline_24c32/ref`; split along t):

| GPUs | nodes | build | MD s/traj | total s/traj | CG ms/iter | CG-M iters/traj | node-h per traj |
|------|-------|-------|-----------|--------------|------------|-----------------|-----------------|
| 4 | 1 | build_24c32_4r (LOC 24^3x8) | 83.31 ± 0.78 | 92.25 | 0.586 | 147336 | 0.0256 |
| 8 | 2 | build_24c32_8r (LOC 24^3x4) | 270.68 | 296.03 | 1.859 | 149171 | 0.164 |
| production history, 4 GPU (last 500 traj) | 1 | — | 83.99 | 94.41 | — | 148223 | 0.0262 |

Going off-node makes a trajectory **3.2× slower** (6.4× more node-hours). Cause, from `--mca btl_base_verbose 30`:
the OpenMPI 3.1.5 bundled with nvhpc 20.9 has no UCX (pml ob1/cm only), its `openib` BTL fails to initialise on the
Leonardo mlx5 HCAs ("error initializing an OpenFabrics device", `select: init of component openib returned failure`),
so inter-node traffic goes through the **TCP BTL** (over enp1s0f0 / IPoIB ib0), with CUDA-aware staging through the host.
Intra-node uses smcuda (CUDA IPC). Also seen: `vader` CMA single-copy disabled (ptrace restrictions).
Start-conf checks: plaquette of `stored_conf.51600` = 0.560477125617987904, bit-identical to the production gauge_obs.

### 0.6 Node throughput with independent streams (job 65416156; 24^4, production measurements on, 3 traj each)

The user runs 4 independent streams (`new_LCP/L24_T24_b3.750/run1..run4`), each on a full node (4 GPUs). Same node
(lrdn1974), concurrent streams with different seeds, from conf 7000:

| layout per node | MD s/traj | total s/traj per stream | traj per node-hour | vs production layout |
|-----------------|-----------|-------------------------|--------------------|----------------------|
| 1 stream × 4 GPUs (job 65414300) | 37.71 | 43.88 | 82 | 1.00 |
| 2 streams × 2 GPUs | 43.13 / 43.12 | 50.34 / 50.31 | 143 | 1.74 |
| **4 streams × 1 GPU** | 46.72 / 46.58 / 46.76 / 46.74 | 53.89 / 53.76 / 53.89 / 53.89 | **268** | **3.26** |

Concurrent 1-GPU streams do not slow each other down (MD 46.7 s, as for a 1-GPU run alone; total +1 s/traj from
4 concurrent 191 MB conf saves). All 18 trajectories accepted; per-stream rms dH 0.02-0.15. With the old stack
and no code change, running the 4 streams as 4 single-GPU jobs on one node gives 3.3× the trajectories per node-hour
of the current layout. This is also the bar any QUDA multi-GPU solution has to beat on 24^4.

## MD reversibility after the DoRevTest fix d586940 (job 65416942)

24^4 production setup (conf 7000, seed 4242), `DoRevTest 1`: one trajectory forward, momenta flipped, one
trajectory back; `Reversibility test: Conf_error / momenta_error` (`update_versatile.c:385-410`). Builds
`build_24c24_{1r,2r}` rebuilt at d586940 (`sp_alloc_vars.c` regenerated by configure).

| MD precision | ranks | Conf_error | momenta_error |
|--------------|-------|------------|---------------|
| double (residue_md 1e-7) | 1 | 6.991e-09 | 1.379e-08 |
| double (residue_md 1e-7) | 2 | 3.919e-09 | 7.332e-09 |
| single (`SinglePrecMD 1`, residue_md 1e-4) | 1 | 1.318e-03 | 2.889e-03 |
| single (`SinglePrecMD 1`, residue_md 1e-4) | 2 | 1.318e-03 | 2.890e-03 |

**The fix works**: before it the test aborted (`conf_acc_bkp` not present on the device, 0.2b); now it runs in both
precisions on 1 and 2 ranks. DP errors are ~1e-8, i.e. at the level set by the MD CG tolerance (residue_md 1e-7);
SP MD (with the backward leg done by the DP integrator, as coded at `update_versatile.c:392`) is reversible to ~1e-3.

## Reference data for Phase 2/3 (job 65416942; tests/reference/README.md)

Old stack, `tests/reference/dump_reference.c` linked against `build_24c24_{1r,2r}`, `build_ref8_{1r,2r}`,
`build_ref8dbw2_{1r,2r}` (commit d586940+). Data in `/leonardo_scratch/large/userexternal/rdionisi/benchmark/reference_data/`
(24^4: 1.6 GB per rank count; 8^4: 22 MB).

| dataset | plaquette (ReTr/3) | multishift orders md/metro, CG iters, max true rel. residual (target 1e-12) | force replica vs `fermion_force_soloopenacc` |
|---------|--------------------|------------------------------------------------------------------------------|----------------------------------------------|
| L24 conf 7000, TLSM, light+strange | 0.53955675003936 (= production gauge_obs) | light 11/13, 1803/1825 it; strange 9/10, 489/493 it; ≤ 9.5e-13 | bit-identical (0.0) |
| L8 charged (q +2/−1/−1, μ/πT 0.3, E/B quanta), TLSM | 0.54215130914640 (60-traj conf, acc 0.98) | up 10/12, down 10/12 (2 pf), strange 9/10; ≤ 9.1e-13 | bit-identical (0.0) |
| L8 charged, DBW2 (gauge only) | same conf | — | — |

1 rank vs 2 ranks (`ospref.py cmp`), all files agree: U, V, phases, sources, D_oe/D_eo/M, gauge force (TLSM and
DBW2) **bit-identical**; multishift solutions rel 1e-14 (24^4) / 1e-13 (8^4); Σ', Σ, fermion force rel 1e-14 / 2e-13.
Independent numpy checks (`ospref.py check`): plaquette from the dumped U in physical order = OSP to all digits;
U, V unitary to 1e-15; KS phases in physical x,y,z,t exactly as documented; **the documented D_oe formula applied in
numpy to (V, θ, χ) reproduces `Doe_chi` to 2e-16 and `M_chi` to 3e-16**, also for the charged flavours with μ and
E/B fields; forces exactly traceless anti-Hermitian.

## Validation of wip/toolchain 961fa64 ('2*mu + !parity' → '2*mu + (1-parity)', nvhpc ≥ 24.5 workaround), old stack (job 65417986)

REF = quda-port d9c6c0b (git archive), NEW = d9c6c0b + `git diff 1c7ec0e..961fa64 -- src` (= the merge; 12 files),
`tests/regression/build_pair.sh toolchain HEAD merge:wip/toolchain`, then
`REFSRC=.../toolchain/ref NEWSRC=.../toolchain/new sbatch tests/regression/job_regression.sh`. 8^4, 1 and 2 ranks.
The suite now also measures cooled topological charge after the trajectory (MeasCool, `Meas/gauge_meas.c`) and runs
`hex_smearing_test 2 12345` for REF and NEW.

| test | REF vs NEW 1 rank | REF vs NEW 2 ranks |
|------|-------------------|--------------------|
| main dp / sp (1 traj no-random: actions, plaq, rect, Polyakov, dH) | bit-identical | bit-identical |
| cooled topology after the trajectory (TopoCool), dp / sp | bit-identical | bit-identical |
| hex_smearing_test 2 12345 | identical output, PASSED | — |
| inverter_multishift_test dp / sp (15 shifts) | bit-identical | bit-identical |
| deo_doe_test dp / sp | 2e-16 / bit-identical (REF generates the vector in memory, NEW reads its %.18f copy) | pre-existing SIGFPE (both) |
| DoRevTest dp / sp | identical errors (4.414e-05 / 1.965e-04, residue_md 1e-4) | — |

**PASS**: on the old stack the workaround changes no result. Not covered by the suite: PT (`HPT_utilities.c`, needs a
NREPLICAS>1 build), topological action force (`topological_force.c`, needs TopoAct and a potential), and the
stout topological-charge measurement: `MeasStout 1` **aborts in REF and NEW alike** (pre-existing bug, production
uses MeasStout 0): `FATAL ERROR: data in PRESENT clause was not found on device: name=u`, `Meas/gauge_meas.c:34`
(`compute_local_topological_charge`), after the isotropic stouting of the measurement.

### wip/toolchain head f9f897a (0345c77 + f9f897a), old stack (job 65420992)

REF = quda-port 3cd76cb (contains 961fa64 via a6034c1), NEW = 3cd76cb + `git diff 961fa64..f9f897a -- src`
(`src/OpenAcc/stouting.c`: TMP scratch reuse in compute_loc_Lambda, i.e. the stout force chain rule;
`src/OpenAcc/main.c`: MPI finalized before the OpenACC shutdown). Same suite as above, 8^4, 1 and 2 ranks:
main dp/sp (actions, plaq, rect, Polyakov, dH), cooled topology, inverter dp/sp, DoRevTest dp/sp, hex_smearing_test
→ **all bit-identical, PASS** (deo_doe_test 1r 2e-16 as before; same pre-existing failures: deo_doe_test 2r SIGFPE,
MeasStout abort). Note: the 2-rank no-random `main` runs segfault in a `printf` after "Allocated memory before the
shutdown", in REF and NEW alike and already in job 65414960 (OpenMPI 3.1.5), i.e. after all output is written;
f9f897a does not change that on the old stack.

## Phase 2: independent validation of the QUDA multishift solver (job 65421234)

Source: `git archive wip/quda-solver` at **25b8ec7** + `git diff 961fa64..f9f897a -- src` (toolchain fix #2 0345c77
in `stouting.c`, and f9f897a in `main.c`, merged: the merge was used instead of the `stout_o1.sh` -O1 workaround), in
`runs/qsolver_val/src` (SOURCE file). Built with the author's `scripts/quda_solver/build.sh` (nvhpc 24.5 + gcc 12.2 +
HPC-X 2.19, `-O3`, QUDA af7e150): `build_q4` (24^3×6, 4 ranks, `--with-quda`), `build_q1` (24^4, 1 rank,
`--with-quda`), `build_n4` (24^3×6, 4 ranks, no QUDA). Runs: Phase-0 setup (new_LCP input, conf 7000, seed 12345,
no cooling, 8 traj), `srun` direct launch, defaults otherwise (host staging, `QudaReliableDelta` 0.1, own tunecache copy).
Later commits on wip/quda-solver (37172d0 device spinors, 6d021cc, 48b2981, 9bd45cc) are **not** covered.
Tables: `python3 tests/quda/compare_solver_val.py runs/qsolver_val/job_65421234` (full output in `compare.md` there).

**(a) nvhpc 24.5 build, UseQuda 0, 4 GPUs vs old stack Phase 0 (job 65414300): PASS.** Same 8 trajectories, all
accepted; |ΔH_new − ΔH_old| ≤ 2.5e-8 (ΔH 0.047359914 vs 0.047359911, ...), plaquette equal to ≤ 1.2e-14, CG-M counts
equal or +1. (1 GPU: the first two ΔH agree with the old-stack 1-GPU run of job 65415171 to 6e-9 and 8e-9.)
So the nvhpc 24.5 build with both miscompile workarounds reproduces the old stack to round-off.

**(b) UseQuda 1, same binary: PASS.** Per trajectory vs UseQuda 0 (same seed, same accept/reject everywhere):

| GPUs | sloppy | max \|ΔH_Q − ΔH_OSP\| | max \|plaq diff\| | ⟨ΔH⟩ / ⟨e^{−ΔH}⟩ (8 traj) | CG-M iters/traj vs OSP |
|------|--------|------------------------|--------------------|-----------------------------|------------------------|
| 4 | double | 3.6e-5 | 1.5e-11 | +0.0120 / 0.989 | −330 … −358 (of 67.6k) |
| 4 | single | 1.3e-4 | 1.1e-11 | +0.0121 / 0.989 | +2.1k (refinement in double) |
| 1 | double | 4.4e-5 | 5.6e-11 | −0.0048 / 1.006 | −325 … −364 |
| 1 | single | 1.4e-4 | 8.0e-11 | −0.0047 / 1.006 | +2.1k … +2.2k |

(UseQuda 0 itself: 4 GPU ⟨ΔH⟩ +0.0120, ⟨e^{−ΔH}⟩ 0.989; 1 GPU −0.0048 / 1.006; 1 and 4 GPUs differ because the RNG is
per rank.) ΔH differences of O(1e-5…1e-4) on actions of O(1e6) are what residue_md 1e-7 / residue_metro 1e-8 allow.

**(c) `--with-quda` build with UseQuda 0 vs the plain build of the same stack: PASS, bit-identical** (first 3
trajectories: every md_diagnostics action line and gauge_obs line identical as text).

Timings, 24^4, s/traj (mean of traj 2–8; traj 1 within 0.1 s of MD, +0.6–1.2 s total):

| GPUs | build / mode | MD | total | speed-up (total) vs old stack, same GPUs |
|------|--------------|----|-------|------------------------------------------|
| 4 | old stack (nvhpc 20.9, OpenMPI 3.1.5), Phase 0 | 37.31 | 42.07 | 1.00 |
| 4 | nvhpc 24.5 + HPC-X, UseQuda 0 | 21.96 | 25.20 | 1.67 |
| 4 | UseQuda 1, double sloppy | 15.78 | 18.47 | 2.28 |
| 4 | UseQuda 1, single sloppy | 12.91 | 15.51 | **2.71** |
| 1 | old stack, Phase 0 (job 65415171) | 46.76 | 52.65 | 1.00 |
| 1 | nvhpc 24.5, UseQuda 0 | 43.99 | 49.37 | 1.07 |
| 1 | UseQuda 1, double sloppy | 39.49 | 44.42 | 1.19 |
| 1 | UseQuda 1, single sloppy | 28.94 | 33.31 | 1.58 |

(1-GPU runs: three at a time on one node, which Phase 0 showed costs nothing.) Most of the 4-GPU gain without QUDA
(1.67×) comes from the new stack itself: HPC-X/UCX instead of OpenMPI 3.1.5 for the halo exchanges. Node throughput,
24^4: 1 stream × 4 GPU single sloppy = 232 traj/node-h; 4 streams × 1 GPU single sloppy ≈ 430 traj/node-h (assuming no
interference, as measured for the old stack) vs 82 for the production layout today.

## Production readiness of the new stack (quda-port 26519c0, nvhpc 24.5 + HPC-X 2.19, `--with-quda`; job 65436545)

Builds from `git archive 26519c0` in `runs/prod_ready/src` (`tests/baseline/build_new_stack.sh`, flags of
`scripts/quda_solver/build.sh`). QUDA defaults of 26519c0 (host staging). 24^4 runs: Phase-0 setup, no cooling,
conf saved every trajectory.

### Node throughput with 4 independent 1-GPU streams at the same time (24^4, seeds 1001-1004, 4 traj each)

Binding checked per stream (`affinity.txt`): each `srun --exact --gres=gpu:1 -c8 --cpu-bind=cores` step got its own
GPU (PCI 1D, 56, 8F, C8) and its own 8 cores (0-7, 8-15, 16-23, 24-31).

| mode | total s/traj per stream (16 traj) | same, 1 stream alone (job 65421234) | traj / node-hour, 4 × 1 GPU | 1 stream × 4 GPUs: s/traj → traj/node-h | gain of 4 × 1 GPU |
|------|-----------------------------------|--------------------------------------|-----------------------------|------------------------------------------|-------------------|
| old stack (Phase 0, 0.6, with cooling) | 53.9 | 52.7 | 268 | 42.15 → 85 | 3.1× |
| new, UseQuda 0 | 49.56 (max 51.3) | 49.37 | **291** | 25.20 → 143 | 2.0× |
| new, UseQuda 1 double | 45.13 (max 46.9) | 44.42 | **319** | 18.47 → 195 | 1.6× |
| new, UseQuda 1 single | 33.73 (max 37.1) | 33.31 | **427** | 15.51 → 232 | 1.8× |

Concurrency costs ≤ 1.5% (one stream had one slower trajectory). All 48 trajectories accepted; ⟨e^{−ΔH}⟩ = 1.002
over the 16 trajectories of each mode. Relative to today's production layout (old stack, 1 stream × 4 GPUs, 82–85
traj/node-h) the best layout (4 × 1 GPU, QUDA single sloppy) gives **5.0–5.2× the trajectories per node-hour**.

### Off-node scaling, 24^3×32 (finita_taglia setup, conf 51600, 3 traj; split along t)

| layout | UseQuda 0: MD / total s/traj | UseQuda 1 single: MD / total | node-h per traj (q1 single) | old stack (0.5): total |
|--------|------------------------------|------------------------------|-----------------------------|------------------------|
| 1 node × 4 GPU (LOC 24^3×8) | 49.71 / 57.1 (55.7 w/o the first) | 28.17 / 35.2 (32.7) | 0.0098 | 92.25 |
| 2 nodes × 8 GPU (LOC 24^3×4) | 47.87 / 53.6 | 27.96 / 33.2 | 0.0184 | 296.0 |

Going off-node no longer hurts (old stack: 3.2× slower) but **does not help either** (speed-up 1.04× / 1.06× for 2×
the GPUs): the code is latency bound at these local volumes (24^3×4), so for 24^3×32 one node per stream remains the
right layout. Physics: all trajectories accepted, ΔH as expected (1 vs 2 nodes differ because the RNG is per rank).

Transport evidence (8-GPU UseQuda 0 run with `OMPI_MCA_pml_base_verbose=10 UCX_PROTO_INFO=y`, files in
`runs/prod_ready/job_65436545/c32_8gpu_q0/`): `select: component ucx selected` (pml ucx, not ob1/tcp); UCX 1.17.0 (HPC-X 2.19);
inter-node messages from GPU memory (`inter-node cfg#4 … from cuda/GPU0`) go `eager short / eager zero-copy` on
`rc_mlx5/mlx5_0:1` and rendezvous zero-copy (GPUDirect RDMA) striped `50% on rc_mlx5/mlx5_0:1 and 50% on rc_mlx5/mlx5_1:1`;
intra-node GPU buffers use `cuda_ipc`, small host messages `sysv/memory`; **no `tcp` transport in any protocol table**.
`ucx_info -d` on the node: rc_mlx5/dc_mlx5/ud_mlx5 on mlx5_0..3, cuda_ipc, cuda_copy, gdr_copy, knem, xpmem.

### Parallel tempering, old stack vs new stack (job 65437638)

Builds of 26519c0: `opt4`/`opt2x2` (nvhpc 20.9) and `npt4`/`npt2x2` (nvhpc 24.5 + HPC-X), TLSM 12^4. Restart from
`pt_scaling/test_fisher/{a1,b1}` (confs + `label_path.dat` copied), 6 trajectories, ThermNtraj 0, same seed,
`OPENSTAPLE_DSDC_EVERY=1`, cr_values 1/0.9/0.8/0.7 (a: 4 replicas × 1 rank) and 1/0.8 (b: 2 replicas × 2 ranks):

| file | a: 4 rep × 1 rank, max rel diff old vs new | b: 2 rep × 2 ranks |
|------|--------------------------------------------|--------------------|
| swap_acc.dat (swap decisions) | identical (pair 3: 2/6 accepted in both) | identical (0/6) |
| hmc_acc.dat, label_path.dat | identical | identical |
| defect_dSdc.dat (calc_S_*_defect) | 4.5e-15 | identical |
| gauge_obs (plaq, rect, Polyakov) | 2.3e-14 | 4.1e-16 |
| TopoCool | 2.3e-13 | 8.0e-13 |

**PASS**: the new compiler reproduces PT (swaps, labels, defect action derivatives) to round-off. MD time 3.5 vs 3.8 s
(a), 4.5 vs 6.8 s (b). All 4 runs end with the known post-output `printf` segfault at shutdown (exit 139), old and new.

## wip/quda-solver 9955db8: device-resident spinors/gauge (job 65437638) — PASS

Build `runs/qsolver_val2/src` = `git archive 9955db8` (contains 52f0278 and 26519c0), `build_q1` / `build_q4`.
Phase-0 24^4 setup, 8 traj, seed 12345, no cooling. `python3 tests/quda/compare_val2.py runs/qsolver_val2/job_65437638`.

| GPUs | run | total s/traj (MD) | vs reference |
|------|-----|-------------------|--------------|
| 4 | UseQuda 0 | 25.26 (22.04) | = job 65421234 |
| 4 | single, QudaDeviceSpinors/Gauge 1 (default) | 14.77 (12.22) | **bit-identical** to host staging; vs UseQuda 0: max\|ΔΔH\| 1.3e-4, plaq 1.1e-11, same accept/reject |
| 4 | single, host staging (0/0) | 15.60 (13.01) | |
| 4 | single, device, QudaResidualCheck 0 | 14.54 (11.98) | **bit-identical** to ResidualCheck 1 |
| 1 | UseQuda 0 | 49.27 (43.89) | |
| 1 | single, device (default) | 30.91 (26.69) | **bit-identical** to host staging; vs UseQuda 0: 1.4e-4 / 8e-11, same accept/reject |
| 1 | single, host staging | 33.18 (28.85) | |
| 1 | single, device, ResidualCheck 0 | 30.44 (26.24) | **bit-identical** to ResidualCheck 1 |

All trajectories accepted; ⟨e^{−ΔH}⟩ 0.989 (4 GPU) / 1.006 (1 GPU), same as UseQuda 0. Speed-up vs old stack Phase 0:
4 GPU 42.07 → 14.77 s (2.85×), 1 GPU 52.65 → 30.91 s (1.70×).

## Phase 3a: gauge MD on QUDA (wip/quda-solver 9f02ba1, QudaGaugeMD) — PASS (job 65525757)

Builds: `git archive 9f02ba1` and `git archive 81a56a1` (quda-port), each with `scripts/quda_solver/build.sh` (nvhpc 24.5
+ HPC-X, `--with-quda --with-quda-cuda`), `runs/gaugemd/src_*`. 24^4 Phase-0 setup, seed 12345, no cooling, UseQuda 1
single sloppy (device staging defaults).

| GPUs | run | traj | total s/traj (MD) | result |
|------|-----|------|-------------------|--------|
| 4 | QudaGaugeMD 0 | 8 | 14.77 (12.18) | first 3 traj **bit-identical** to 81a56a1 (14.74 s) |
| 4 | QudaGaugeMD 1 | 8 | 14.18 (11.61) | vs 0: max\|ΔΔH\| 1.2e-5, plaq 8.6e-12, same accept/reject; ⟨e^{−ΔH}⟩ 0.989 (= 0) |
| 1 | QudaGaugeMD 0 | 8 | 30.90 (26.65) | first 3 traj **bit-identical** to 81a56a1 (30.95 s) |
| 1 | QudaGaugeMD 1 | 8 | 27.55 (23.32) | vs 0: max\|ΔΔH\| 1.4e-5, plaq 8.6e-12, same accept/reject; ⟨e^{−ΔH}⟩ 1.006 (= 0) |
| 1 | DoRevTest 1, QudaGaugeMD 1 | 1 | — | Conf_error 8.66e-7, momenta_error 1.91e-6 (author's QudaGaugeMD 0: 8.82e-7 / 1.94e-6; solver-limited, single sloppy) |

All trajectories accepted. Gain of QudaGaugeMD 1: 1 GPU 30.90 → 27.55 s/traj (−11%), 4 GPU 14.77 → 14.18 (−4%).
