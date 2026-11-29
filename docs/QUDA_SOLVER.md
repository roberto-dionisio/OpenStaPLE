# QUDA multishift solver in OpenStaPLE (Phase 2)

Owner: solver & fermion force. Branch `wip/quda-solver`. Spec: `docs/QUDA_NOTES.md` §0-§3, §7-§9.
QUDA: develop `af7e150`, installed in `/leonardo_work/INF26_npqcd/rdionisi/quda-install`
(stack nvhpc 24.5 + gcc 12.2 + HPC-X 2.19, `docs/BUILD_LEONARDO.md`).

## 1. What is replaced

Only the multishift CG of the RHMC: `inverter_multishift_wrapper` (`src/OpenAcc/inverter_wrappers.c`)
gets a branch that calls `osp_quda_multishift` when the input sets `UseQuda 1`. This covers all
three call sites (heat bath and accept/reject in `update_versatile.c`, MD force in
`fermion_force.c`). Everything else (smearing, outer products, chain rules, gauge MD,
measurements, the single-shift `inverter_wrapper`, the power method) stays OpenACC.

## 2. Build and run-time switches

- `configure --with-quda=<prefix>` (`configure.ac`): defines `USE_QUDA`, adds `-I<prefix>/include`
  to `CPPFLAGS` and `-L<prefix>/lib -Wl,-rpath,<prefix>/lib -lquda -Wl,--allow-shlib-undefined`
  to `LIBS`. libquda carries its CUDA runtime statically and links libstdc++ itself; it needs
  `libcuda.so.1`/`libnvidia-ml.so.1` at run time only (the login nodes have no driver, hence
  `--allow-shlib-undefined`). `src/Makefile.am` adds `Quda/quda_interface.{c,h}` to every program
  and builds `quda_solver_test`. Without the option nothing changes (no new sources, no new
  defines).
- Build script: `scripts/quda_solver/build.sh <name> <ACTION> <N0> <N1> <N2> <LOC_N3> <NR3> [jobs] [noquda]`
  (out of tree in `build_<name>/`, flags of `build/script_compile_Open_StaPLE_leo_nvhpc24.sh`
  without `-Minfo`, modules `gcc/12.2.0 nvhpc/24.5 hpcx-mpi/2.19`).
- Input, group `InverterTricks` (read by every build, defaults keep the old behaviour):

  | key | default | meaning |
  |---|---|---|
  | `UseQuda` | 0 | 1: multishift CG through QUDA |
  | `QudaSloppyPrecision` | 0 | sloppy precision of QUDA's CG-M: 0 double, 1 single, 2 half |
  | `QudaReliableDelta` | 0.1 | reliable-update delta (used only if sloppy != double) |
  | `QudaVerbosity` | 1 | 0 silent, 1 summarize, 2 verbose, 3 debug |

  `UseQuda 1` is an input error (startup abort) in a binary built without QUDA, in PAR_TEMP
  builds (user decision 2026-11-28: PT out of scope for the first QUDA milestone) and together
  with `singlePInvAccelMultiInv 1`.
- With `UseQuda 0` the only change on the executed path is one `if` in
  `inverter_multishift_wrapper`; physics is bit-identical.

## 3. Data path (host staging, step A of QUDA_NOTES §9)

Init (`osp_quda_init`, called in `main.c` right after the OpenACC device selection): `MPI_Init` if
OSP did not do it (single-rank builds have no MPI otherwise), `setMPICommHandleQuda(&devinfo.mpi_comm)`
(`MPI_COMM_WORLD` without `MULTIDEVICE`), `initCommsGridQuda(4, {1,1,1,NRANKS_D3}, NULL, NULL)`,
`initQuda(device)` with the OpenACC device index. `osp_quda_finalize` (`endQuda`) runs in
`cleanup()` before the OpenACC shutdown and `MPI_Finalize`.

Per solve (`osp_quda_multishift(u, pars, approx, out, in, res, max_cg, &iters)`):

1. **Gauge** (`osp_quda_load_gauge(u, pars->phases)`): an OpenACC kernel builds
   Ũ_μ(x) = e^{iθ_μ(x)} V_μ(x) with all three rows (row 2 = conj(r0 × r1), as `mat_vec_mul_arg`)
   in a device QDP buffer `[μ][parity_QUDA][x_cb][3][3][re,im]`, counting (exactly, `!=` per
   double) the entries that differ from the previous content. The count is summed over ranks
   (`loadGaugeQuda` is collective); only if it is nonzero (or nothing is loaded yet) the buffer is
   copied to the host and `loadGaugeQuda` is called with `QUDA_WILSON_LINKS`, `QUDA_QDP_GAUGE_ORDER`,
   `QUDA_RECONSTRUCT_NO` for all precisions, `QUDA_STAGGERED_PHASE_MILC`, `staggered_phase_applied = 1`,
   `QUDA_PERIODIC_T`, X = {LOC_N0..LOC_N3}. Consequences: one load per conf change (per MD step);
   flavours with identical phases (Charge = 0, same μ) share one load; a flavour with different
   phases triggers a reload. No conf counter or hook in the MD code is needed, and a missed
   reload is impossible by construction.
2. **Source**: kernel copies the local slab of the even vector into a staging buffer in
   `QUDA_DIRAC_ORDER` (`[x_cb][colour][re,im]`), `acc update self` of that buffer only.
3. **Solve**: `invertMultiShiftQuda` with `QUDA_STAGGERED_DSLASH`, `QUDA_CG_INVERTER`,
   `QUDA_MATPC_SOLUTION`, `QUDA_DIRECT_PC_SOLVE`, `matpc = EVEN_EVEN` (ODD_ODD if `D3_HALO` is odd,
   see §4), `QUDA_MASS_NORMALIZATION`, `QUDA_DEFAULT_NORMALIZATION`, `QUDA_L2_RELATIVE_RESIDUAL`,
   `compute_true_res = 1`, `offset[k] = 4(m² + b_i)` sorted ascending (permutation kept),
   `tol = tol_offset[k] = res`, `maxiter = max_cg`. Mixed precision: gauge and solver sloppy,
   refinement-sloppy, precondition and eigensolver precisions all = `QudaSloppyPrecision`
   (they must match the loaded gauge copies, otherwise `checkGauge` reloads them on every
   solve), `reliable_delta = reliable_delta_refinement = QudaReliableDelta` (0 in double).
   QUDA refines every shift whose true residual is above `tol_offset` with a CG.
4. **Solutions**: staging buffer `acc update device`, kernel writes `X_i = 4 x_i` on the local slab
   and 0 on all other half-sites (as `multishift_invert`, which zeroes the whole vector), then
   `communicate_fermion_borders` (the force needs the halos of X_i for `acc_Doe` and the
   outer products; `recombine_shifted_vec3_to_vec3` propagates them to χ).
5. Return value: `INVERTER_FAILURE` if a true residual is > 1 or NaN (same acceptance as OSP's
   `multishift_invert`, which only catches divergence), iterations added to
   `multishift_invert_iterations`.

## 4. Normalisations and index maps

| quantity | OSP | QUDA | relation |
|---|---|---|---|
| hopping term | D_OSP = ½ Σ_μ [Ũ ψ(x+μ) − Ũ† ψ(x−μ)] | D^Q = Σ_μ [...] (`dslashQuda`) | D^Q = 2 D_OSP |
| even-even matrix | M = m² − D_eo D_oe | M_pc = 4m² − D^Q_eo D^Q_oe (`MatQuda`) | M_pc = 4 M |
| shifted system | (M + b_i) X_i = χ | (M_pc + offset_i − offset_0 ...) x_i = χ, mass = sqrt(offset_0/4) | offset_i = 4(m² + b_i), X_i = 4 x_i |
| residual | ‖r‖/‖χ‖ | ‖r‖/‖b‖ (L2 relative) | identical (factor 4 cancels) |
| site index | idxh ∈ [D3_HALO·LNH_VOL3/2, +LOC_SIZEH) | x_cb = idxh − D3_HALO·LNH_VOL3/2 | |
| parity | p = (d0+d1+d2+d3) mod 2, LNH coords | (x0+x1+x2+x3) mod 2, local coords | p_Q = (p + D3_HALO) mod 2 |

`MatQuda` multiplies a PC result by 0.25/κ² with `QUDA_MASS_NORMALIZATION` also for staggered
(`lib/interface_quda.cpp:2467-2469`); the interface sets κ = ½ so that the factor is 1
(not used by the solver).

## 5. Tests: `quda_solver_test`

`[srun] quda_solver_test <input> [nrep]` (built only with QUDA). Uses the normal input file; reads
`SaveConfName` (never writes it) or generates a random conf with `EpsGen`. Runs on the thin
links. For every flavour:

- (a) layout: device QDP pack vs host reference pack (rows 0,1 bitwise; row 2 and phases to
  1e-14); OSP → `loadGaugeQuda` → `saveGaugeQuda` → OSP bitwise; spinor pack/unpack bitwise
  (incl. fermion halos with MPI); the gauge change detection must skip an unchanged field.
- (b) `dslashQuda` vs 2·`acc_Doe` / 2·`acc_Deo` and vs 2× a **host reference** D (plain C on the
  host, independent of the OpenACC compiler), relative L2 difference < 1e-13.
- (c) `MatQuda` vs 4·`fermion_matrix_multiplication` and vs 4× host reference (< 1e-13).
- (d) multishift for `approx_md` at `residue_md` and `approx_li` at `residue_metro` (rescaled to
  [m², ExpMaxEigenvalue]), QUDA sloppy double/single/half: per shift QUDA true residual,
  residual recomputed with OSP's `fermion_matrix_multiplication_shifted` and with the host
  reference, |X_QUDA − X_OSP|/|X_OSP| against `multishift_invert` at the same tolerance.

Run directories (`scripts/quda_solver/setup_runs.sh`, in `benchmark/runs/quda_solver/`):
`conf_r{1,2,4}` = 24^4 reference conf of the validator (Charge 0), `rnd_r{1,2,4}` = random conf with
Charge 2/−1, MuOverPiT 0.3/0.15, bz = 3, ex = 1. Builds `quda_r1` (24^4), `quda_r2` (24^3×12/rank),
`quda_r4` (24^3×6/rank), TLSM. Launch: `JOBID=<held job> scripts/quda_solver/run_test.sh <nr> <conf|rnd>`.

### 5b. `quda_ref_check` (QUDA only, against `tests/reference/` data)

`[srun -n N] quda_ref_check <reference_data/<dataset>/1r> [--sloppy 0|1|2] [--rdelta x] [--nrep n] [--verbosity v] [--physical]`
(built with QUDA; sources `tests_and_benchmarks/quda_ref_check.c` + `Quda/quda_params.c` only, no
OpenStaPLE kernel, no OpenACC, any lattice size and rank count). Reads the OSPREF1 dumps made with
the old (correct) nvhpc 20.9 stack (`tests/reference/README.md`): builds Ũ = e^{iθ}V on the host from
`conf_smeared` + `phases_<flav>`, loads it with the production parameter set (`ospq_gauge_param`),
and compares, per flavour: `dslashQuda` vs 2·`Doe_chi`, 2·`Deo_psi` (< 1e-13), `MatQuda` vs 4·`M_chi`
(< 1e-13), `invertMultiShiftQuda` with the b_i of the dump metadata at the dump tolerance (1e-12)
vs `multishift_*` (4 x_i vs X_i, < 1e-8) and r(M)χ = a0 χ + Σ a_i X_i vs `ratapprox_*` (< 1e-9).
QUDA dimension order = OSP logical order from `summary.json` (`maps_xyzt_to_logical`), N ranks
split logical d3 as in production; `--physical` uses x,y,z,t. Batch job:
`scripts/quda_solver/job_refcheck.sh` (L8 charged and L24 datasets, 1/2/4 ranks, double and single).

## 6. Results (job 65416562, 2026-11-28, commit fdf7367 + residual check, nvhpc 24.5 build)

All six configurations PASS (`QUDA_SOLVER_TEST SUMMARY: 76/78 checks, 0 failed`), logs in
`benchmark/runs/quda_solver/logs/*_65416562_12{4752,4905,4921,5015,5104,5132}.log`:

| run | ranks | (a) layout | (b) D: QUDA vs 2 D_host / vs 2 D_OSP | (c) M: QUDA vs 4 M | (d) max_i res/target (host op) | (d) max_i \|Xq−Xo\|/\|Xo\| (double) |
|---|---|---|---|---|---|---|
| conf (24^4, Charge 0) | 1 | all bitwise | 2.7e-16 / 2.7e-16 | 3.4e-16 | ≤ 1.0 | 9.3e-08 (res 1e-7), 9e-09 (res 1e-8) |
| conf | 2 | all bitwise (incl. halos) | 2.7e-16 | 3.4e-16 | ≤ 1.0 | 9.3e-08 |
| conf | 4 | all bitwise (incl. halos) | 2.7e-16 | 3.3e-16 | ≤ 1.0 | 9.3e-08 |
| rnd (Charge 2/−1, μ̃ 0.3/0.15, bz 3, ex 1) | 1 | all bitwise | 2.8e-16 | 3.6e-16 | ≤ 1.0 | 2.6e-07 |
| rnd | 2 | all bitwise | 2.7e-16 | 3.5e-16 | ≤ 1.0 | 2.5e-07 |
| rnd | 4 | all bitwise | 2.7e-16 | 3.5e-16 | ≤ 1.0 | 2.3e-07 |

- The phase handling (KS, antiperiodic BC, U(1) with charge, imaginary μ), the factor 2 of the
  dslash, the factor 4 of M and of the solutions, the parity and slab offset, and the
  1/2/4-rank comms grid are all verified to round-off against an independent host reference.
- Solutions in double, single and half sloppy precision satisfy the requested residual
  (|χ − (M+b_i)X_i|/|χ| ≤ res for every shift, both with OSP's device operator and the host
  reference); X_QUDA agrees with X_OSP to O(res).
- **OSP's own Dirac operator built with nvhpc 24.5 is correct**: `acc_Doe`, `acc_Deo`,
  `fermion_matrix_multiplication` agree with the host reference to 2e-16 on 1/2/4 ranks, and
  OSP's `multishift_invert` converges to the same solutions. The nvhpc 24.5 miscompile is
  elsewhere (gauge/staple kernels, cf. BUILD_LEONARDO §4); the 1-trajectory HMC run with the
  stout-smeared conf aborted in the RA range check (power method found λ_max ≈ 6.7 > 5.5·0.95/1.05),
  consistent with broken stout smearing in that build.
- QUDA bug found (af7e150): with mixed precision, `true_res_offset[i]` returned for the refined
  shifts i > 0 is read out of bounds (`solverParam.true_res_offset[i] = solverParam.true_res[i]`,
  `lib/interface_quda.cpp:3946`; `true_res` has size `num_src` = 1, `include/invert_quda.h:298`) → garbage (0 or 1e+200). The solutions are fine.
  The interface therefore recomputes every shift's residual with OSP's operator (as
  `multishift_invert` does at its end, ~1% cost) and uses that for the failure check.

Timings, 24^4, light (m = 0.0134, 11/13 shifts) and strange (9/10 shifts), time per multishift call
including host staging and the residual check (QUDA) / including OSP's own final check (OSP),
tuned (2nd/3rd call):

| GPUs | case | OSP | QUDA double | QUDA single | QUDA half |
|---|---|---|---|---|---|
| 1 | light md 1e-7 (1250 it) | 0.746 s | 0.612 s | 0.437 s | 0.462 s |
| 1 | light li 1e-8 (1450 it) | 0.876 s | 0.739 s | 0.610 s | 0.610 s |
| 1 | strange md 1e-7 (340 it) | 0.206 s | 0.182 s | 0.152 s | 0.163 s |
| 4 | light md 1e-7 | 0.409 s | 0.264 s | 0.218 s | 0.275 s |
| 4 | light li 1e-8 | 0.466 s | 0.305 s | 0.305 s | 0.369 s |
| 4 | strange md 1e-7 | 0.109 s | 0.076 s | 0.070 s | 0.087 s |

Speed-up 1.2-1.9× (single sloppy best); mixed precision adds iterations (refinement of every
shift in double: light li 1450 → 2030 single, 3080 half). Tuning of the mixed-precision
parameters (refinement, reliable_delta, tol of the sloppy multishift) and device-resident data
(step B) are the next steps (Phase 2.2).

### 6b. QUDA vs the old-stack reference data (`quda_ref_check`, job 65418799, commit c3c2f0f)

All 10 runs PASS (`runs/quda_solver/logs/refcheck_65418799.out`): datasets `L8_b3.750_charged`
(8^4, up/down/strange with charges +2/−1/−1, MuOverPiT 0.3, E and B fields; 3 flavours) and
`L24_b3.750_conf7000` (24^4 production conf, light + strange), 1/2/4 ranks along logical d3,
`--physical` dimension order on 2 ranks, single sloppy on 4 ranks. No OSP kernel involved.

| quantity | L8 charged (1/2/4 ranks) | L24 (1/2/4 ranks) |
|---|---|---|
| dslashQuda vs 2·D_oe χ, 2·D_eo ψ | 2.7-2.8e-16 | 2.7-2.8e-16 |
| MatQuda vs 4·Mχ | ≤ 3.7e-16 | 3.7e-16 |
| multishift at 1e-12 (double): max_i \|4x_i − X_i\|/\|X_i\| | 9.4e-13 (md), 3.4e-12 (metro) | 1.2e-12 (md), 9.2e-13 (metro) |
| same, single sloppy (4 ranks) | ≤ 4.4e-12 | ≤ 2e-12 |
| r(M)χ vs reference | ≤ 2.2e-13 | ≤ 2.2e-13 |
| QUDA CG iterations vs OSP (`summary.json`) | 1040/1059/721/710/370/371 vs 1041/1056/721/723/371/372 | 1801/1822/488/491 vs 1803/1825/489/493 |

Results identical (to 1e-16 in the diffs) on 1, 2 and 4 ranks and with physical dimension
order. QUDA's `true_res_offset` was 0 for some shifts also in double precision (refined shifts hit
the same out-of-bounds read), confirming the bug of §6.

QUDA multishift time per call at 1e-12, 24^4 (tuned): light md (11 shifts, 1801 it) 0.88 s on 1 GPU,
0.58 s on 2, 0.40 s on 4 (double); 0.46 s on 4 GPUs with single sloppy (3197 it). Strange md (9 shifts,
488 it): 0.25 / 0.15 / 0.10 s.

### 6c. After the toolchain fix #1 (quda-port a6034c1 merged, 52b2690; job 65420272)

Builds with the fix (+ `stouting.c` at `-O1 -Minline` for `quda_r1`/`quda_r4`, interim workaround for
miscompile #2, used until quda-port 52f0278 (fix 0345c77) was merged; the script was then removed):

- `quda_solver_test` PASS on conf_r1 / conf_r2 / conf_r4 (76/78/78 checks) and on a **Wilson**
  2-rank build (`quda_w2`, D3_HALO = 1: OSP-even = QUDA-odd, `QUDA_MATPC_ODD_ODD`) with the
  charged random conf (78 checks). Same numbers as §6 (OSP's Dirac operator was already correct).
- **HMC, 1 trajectory, 24^4, NmdSteps 4, same seed, UseQuda 0 vs 1** (`runs/quda_solver/hmc_r{1,4}_q{0,1}`):

  | GPUs | | S_g out | S_mom out | S_f out | ΔH | plaquette |
  |---|---|---|---|---|---|---|
  | 1 | OSP | −6340395.973925 | 5311368.804691 | 1493492.630883 | 1.430e-4 | 0.539669599562375 |
  | 1 | QUDA | −6340395.973898 | 5311368.804693 | 1493492.630887 | 1.763e-4 | 0.539669599560138 |
  | 4 | OSP | −6338239.126646 | 5308114.349780 | 1493808.976850 | −0.965253 | 0.539473473013908 |
  | 4 | QUDA | −6338239.126615 | 5308114.349774 | 1493808.976860 | −0.965217 | 0.539473473011039 |

  (1 and 4 GPUs have different momenta: per-rank RNG.) Differences 3e-5 in ΔH on actions of
  O(1e6), plaquette equal to 3e-12: consistent with residue_md = 1e-7 / residue_metro = 1e-8.
  The QUDA run loaded the gauge field 9 times (start + 8 updated smeared confs) and skipped 24
  reloads (heat bath, accept/reject and the second flavour reuse the loaded field).
- The 4-rank UseQuda 0 run segfaults **after** the end of the trajectory, in `MPI_Finalize`
  (UCX CUDA transport cleanup after `acc_shutdown` destroyed the context): OSP's `cleanup()` order
  with HPC-X, pre-existing and unrelated to QUDA (the UseQuda 1 run exits cleanly).

## 8. Phase 2.2: profile of a production trajectory (job 65420907, commit 8aef6d5)

24^4, production setup (`new_LCP` conf 7000, light 2 pf + strange 1 pf, NmdSteps 14, GaugeSubSteps 5,
residue_md 1e-7, residue_metro 1e-8, 2 stout), 3 trajectories, same seed, no cooling measurement,
nvhpc 24.5 + HPC-X build with toolchain fix #1 and `stouting.c` at `-O1`
(`scripts/quda_solver/setup_prof.sh`, `job_prof.sh`; run dirs `runs/quda_solver/prof_r{1,4}_q{0,1}`).
QUDA: double precision, host staging. Values per trajectory, mean of trajectories 2-3 (tuned).
Physics identical: dH +0.0245/+0.0246, −0.0191/−0.0191, plaquette equal to 10 digits.

| | 1 GPU OSP | 1 GPU QUDA | 4 GPU OSP | 4 GPU QUDA |
|---|---|---|---|---|
| **total s/traj** | **49.53** | **44.4** | **25.35** | **18.4** |
| update (MD setup + MD + Metropolis) | 48.08 | 42.95 | 24.10 | 17.2 |
| MD | 44.12 | 39.46 | 22.05 | 15.74 |
| multishift solves, all (CG-M iterations ≈ 67.5k) | ≈39.6 (0.583 ms/it) | 34.8 | ≈21.2 (0.314 ms/it) | 14.6 |
| — of which `invertMultiShiftQuda` (QUDA ms/it) | | 32.75 (0.485) | | 13.6 (0.202) |
| — host staging: gauge pack + D2H + `loadGaugeQuda` (28 loads) | | 0.07 + 0.28 + 0.48 | | 0.02 + 0.09 + 0.20 |
| — spinor in (pack + D2H) / out (H2D + unpack + halo) | | 0.12 / 0.72 | | 0.05 / 0.41 |
| — residual recheck with OSP's operator | | 0.39 | | 0.21 |
| fermion force without solves: smearing / outer products+phases / stout chain rule + TA | | 0.27 / 0.61 / 1.29 | | 0.15 / 0.22 / 0.65 |
| gauge MD (308 TLSM gauge forces, 16 ms each on 1 GPU; link/momentum updates) | ≈5 | 5.05 | ≈1.2 | 1.22 |
| setup + Metropolis without solves (power method, smearing, actions) | | 0.8 | | 0.3 |
| measurements (plaquette etc.) + conf save | 1.45 | 1.45 | 1.25 | 1.2 |

- The solver is still 74% of the trajectory with QUDA; QUDA's CG-M is 1.2× (1 GPU) and 1.55× (4 GPU)
  faster per iteration than OSP's. Host staging + recheck cost 2.1 s (4.7%) on 1 GPU, 1.0 s (5.3%) on 4.
- The new stack alone (nvhpc 24.5 + HPC-X, CUDA-aware UCX) already makes OSP's 4-GPU run 1.66× faster
  than the old stack (25.35 vs 42.15 s, BENCHMARKS §0.5); the 1-GPU run is 6% faster (49.5 vs 52.7 s).
- Order of the next steps from this table: mixed precision of the MD solves (largest share), then the
  host staging (≈5%), then the non-solver parts (gauge force 11% on 1 GPU: not in this task).

### 8b. Host staging removed, mixed precision (job 65421296, commit 6d021cc, stouting at -O1)

- **Device-pointer spinors** (`QudaDeviceSpinors 1`): OpenACC kernels reorder into a device buffer in
  `QUDA_DIRAC_ORDER`, QUDA gets `acc_deviceptr()` addresses with `input/output_location =
  QUDA_CUDA_FIELD_LOCATION` (QUDA copies device→device: `ColorSpinorField::copy`,
  `lib/color_spinor_field.cpp:414-416`, generic copy supports the order on the device), then a device
  synchronisation (`quda::qudaDeviceSynchronize_`, exported by libquda) because QUDA's last copy runs on
  its own stream. Results **bitwise identical** to host staging (dslash, M, multishift X_i; 1 and 4 GPU).
- **Device-pointer gauge** (`QudaDeviceGauge 1`): `loadGaugeQuda` with `location = QUDA_CUDA_FIELD_LOCATION`
  and the 4 device pointers of the QDP buffer **works** (QUDA_NOTES §1.5 open question answered):
  `saveGaugeQuda` of the device-loaded field is bitwise identical to the host-loaded one, and so is
  D_oe. Saves the gauge D2H (0.3 s/traj on 1 GPU).
- Both are now the defaults; `QudaResidualCheck` (default 1) keeps the recheck with OSP's operator.
- **reliable_delta** sweep (1 GPU, single sloppy, per call incl. staging, tuned): light md 1e-7:
  δ = 0.01: 1393 it, QUDA solve 0.391 s; 0.1: 1356 it, 0.386 s; 0.3: 1313 it, 0.381 s. Light metro 1e-8: 2069 /
  2023 / 1949 it, solve 0.570 / 0.566 / 0.558 s. Differences ≤ 3%, all residuals within tolerance → keep 0.1.
  Half sloppy is not faster than single (≈ 1.6× the iterations).
- Trajectories (3 per run, means of 2-3), stouting at -O1:

  | s/traj | 1 GPU | 4 GPU |
  |---|---|---|
  | OSP (UseQuda 0) | 49.53 | 25.35 |
  | QUDA double, host staging | 44.4 | 18.4 |
  | QUDA double, device spinors | 43.1 | 17.9 |
  | QUDA single sloppy, device spinors | **31.8** | **15.0** |

  `invertMultiShiftQuda` per trajectory: 32.2 s (double) → 21.0 s (single) on 1 GPU (70.0k iterations
  instead of 67.5k: refinement), 13.4 → 10.5 s on 4 GPUs. Remaining staging: gauge pack 0.07 + D2H 0.3 +
  load 0.5 s, spinors 0.03 s, recheck 0.39 s (1 GPU).
- **Accuracy of mixed precision** (same seed, 3 consecutive trajectories, each from the previous end conf):
  dH OSP / QUDA double / QUDA single = +0.024524 / +0.024561 / +0.024607, −0.019113 / −0.019082 /
  −0.019031, −0.008974 / −0.008930 / −0.008827 (1 GPU); 4 GPU +0.047360 / +0.047391 / +0.047418,
  −0.035029 / −0.035024 / −0.034933, +0.003109 / +0.003136 / +0.003181. Differences ≤ 1.5e-4 against
  rms dH 0.02-0.03; plaquettes equal to 10 digits. Every solve (MD and Metropolis) still meets its
  tolerance (true residual with OSP's operator ≤ residue_md / residue_metro): QUDA refines each shift in
  double. Force-level comparison: validator.

### 8c. Final Phase 2.2 numbers (job 65436017, commit bce09f7: toolchain fixes merged, no stouting workaround)

Defaults now `QudaDeviceSpinors 1`, `QudaDeviceGauge 1`, `QudaResidualCheck 1`, `QudaReliableDelta 0.1`;
`QudaSloppyPrecision` is chosen in the input (single recommended for production, see accuracy below).
Solver tests after the merge: PASS (conf_r1 96, rnd_r1 96, conf_r4 98 checks).

| s/traj (mean of 3, 24^4 production setup) | 1 GPU | 4 GPU |
|---|---|---|
| old stack, OSP (BENCHMARKS §0.5) | 52.65 | 42.15 |
| nvhpc 24.5, OSP (UseQuda 0) | 49.52 | 25.37 |
| QUDA double, device staging | 42.18 | 17.60 |
| **QUDA single sloppy, device staging** | **30.96** | **14.81** |
| QUDA single sloppy, no residual recheck | 30.54 | 14.65 |
| speed-up single vs OSP same stack / vs old stack | 1.60× / 1.70× | 1.71× / 2.85× |

Per-trajectory QUDA path, single sloppy, 1 GPU: `invertMultiShiftQuda` 20.92 s (70.1k iterations,
of which ≈ 2.6k from the double refinement), gauge pack 0.07 s, `loadGaugeQuda` from device pointers
0.013 s (was 0.5 s + 0.3 s D2H), spinors 0.03 s (was 0.84 s), recheck 0.39 s. 4 GPU: 10.56 s solve,
staging 0.12 s, recheck 0.21 s. Remaining non-solver time: ≈ 10 s/traj on 1 GPU (gauge MD ≈ 5 s, fermion
force kernels ≈ 2.2 s, setup/Metropolis ≈ 0.8 s, measurements + conf save ≈ 1.5 s).
Node throughput with four 1-GPU streams: 3600·4/30.96 = 465 traj/node-h (OSP same stack 291, old stack 268).

Accuracy (dH per trajectory, same seed; 1 GPU OSP / QUDA double / QUDA single):
+0.024524 / +0.024561 / +0.024607, −0.019113 / −0.019082 / −0.019033, −0.008974 / −0.008930 / −0.008836;
4 GPU: +0.047360 / +0.047391 / +0.047414, −0.035029 / −0.035024 / −0.034938, +0.003109 / +0.003136 / +0.003188.
|ΔdH| ≤ 1.4e-4 for single (≤ 4.5e-5 for double) against rms dH 0.019 / 0.034; plaquettes identical to
10 digits; all 3+3 trajectories accepted in every variant. The recheck does not change the solutions
(single with and without recheck: identical dH).

### 8d. Reconstruction (QUDA's own `staggered_invert_test`, jobs 65436033 + 65436138)

24^4 random SU(3) field, QUDA-applied MILC phases, 11 shifts with the masses of the light `approx_md`
(sqrt(m² + b_i)), tol 1e-7, mean of solves 2-3 (`scripts/quda_solver/job_recon.sh`).
**Recon 12/8 do not exist for the naive staggered dslash**: QUDA instantiates only 18/13/9
(`include/instantiate.h:159-162`, `ReconstructStaggered`); 12 and 8 abort with "Unsupported reconstruct type".
Recon 13/9 = 12/8 plus a phase: with `QUDA_STAGGERED_PHASE_MILC` the third row is multiplied by QUDA's
own MILC sign at that link (static phasing, `include/gauge_field_order.h:1305-1383`); dynamic (arbitrary
U(1)) phasing exists only for phase type NO, which naive staggered does not instantiate
(`lib/dslash_staggered.hpp:52-75`).

| time per multishift [s] (iterations) | 1 GPU double | 1 GPU single | 1 GPU half | 4 GPU double | 4 GPU single | 4 GPU half |
|---|---|---|---|---|---|---|
| recon 18 | 0.721 (1519) | 0.538 (1920) | 0.529 (2877) | 0.304 | 0.274 | 0.335 |
| recon 13 | 0.582 | 0.442 (1925) | 0.449 | 0.267 | 0.238 | 0.335 |
| precise 18, sloppy 13 | 0.584 | 0.446 | 0.457 | 0.266 | 0.239 | 0.331 |
| precise 18, sloppy 9 | 0.509 | 0.429 (2150) | 0.440 | 0.253 | 0.257 | 0.351 |
| recon 9 | 0.507 | 0.421 | 0.429 | 0.251 | 0.255 | 0.349 |

Single sloppy with recon-13 sloppy links would save ≈ 18% of the solver on 1 GPU (13% on 4 GPUs), i.e.
≈ 3.7 s of the 30.96 s trajectory (≈ 12%; ≈ 1.4 s = 9% on 4 GPUs). It needs the links in QUDA's MILC
convention: physical dimension order (QUDA dim 3 = t, comms split on the dim holding OSP's logical d3),
a site permutation in pack/unpack, QUDA-applied MILC phases with anti-periodic T, and the ε(x) = ±1
transformation of sources and solutions (QUDA_NOTES §1.3); possible only for flavours with Charge = 0
and μ = 0 (all of the production 2+1 runs), the charged/μ flavours keep recon 18. Not implemented:
gain real but moderate; decision for the lead (estimate: one session including validation).
Half precision is never faster than single here (≈ 1.5× the iterations).

## 9. Phase 3a: gauge MD on QUDA (QudaGaugeMD) — WIP

Code: `src/Quda/quda_gauge.{h,c}` (G(eps/2) on QUDA: computeGaugeForceQuda + updateGaugeFieldQuda on resident
thin links/momentum), `src/Quda/quda_shim.cpp` (device-to-device copies via QUDA internals, compiled with g++ +
QUDA headers; configure `--with-quda-cuda`), hook in `multistep_2MN_gauge(_async)`, input `QudaGaugeMD` (default 0).

Results so far:
- QUDA gauge force vs reference data (job 65437482): TLSM 24^4 3.6e-15, TLSM charged 8^4 3.1e-15, DBW2 8^4 2.2e-14
  (max abs, |F| up to 41); 1 and 4 ranks. vs OSP calc_ipdot_gauge: 3.6e-15 (job 65437974).
- Timing 24^4 1 GPU: computeGaugeForceQuda 4.7 ms (recon 18; 5.1 ms recon 12) vs OSP 15.7 ms; update 0.7 ms.
- Trajectories (job 65437974, single sloppy, QUDA exact expsu3): 1 GPU 30.91 -> 27.61 s/traj, 4 GPU 14.79 -> 14.21;
  dH equal to <= 7e-6; gauge MD 1.71 s/traj (was ~5 s). DoRevTest (single sloppy, solver-limited): conf/mom error
  8.8e-7/1.9e-6 (QudaGaugeMD 0) vs 9.1e-7/2.0e-6 (1).
- One G(eps/2) vs OSP: links differ 8e-12..1.8e-11 with QUDA's "exact" expsu3 (eigen-decomposition, loses precision
  for small dt P). Switched to the 8th-order Taylor update (exact = 0, commit after 7eb6488) — NOT yet re-run.

Re-run with the Taylor update (job 65514217, 2026-11-29 16:24-16:34 UTC, commit 7dcd2b3), all PASS:
- quda_solver_test (f), conf_r1 / rnd_r1 (charged) / conf_r4: force vs calc_ipdot_gauge 3.6e-15; one G(eps/2)
  vs OSP: links 9.6e-16 / 5.9e-16 / 1.2e-15, momenta 3.1e-15 (was 1e-11 links with expsu3). G wall time 1 GPU:
  OSP 0.204 s, QUDA 0.061 s.
- 3 production traj (single sloppy), QudaGaugeMD 0 -> 1: 1 GPU 30.92 -> 27.62 s/traj, 4 GPU 14.84 -> 14.24;
  dH +0.024607/-0.019033/-0.008836 vs +0.024608/-0.019027/-0.008834 (1 GPU), 4 GPU equal to <= 1e-6.
- DoRevTest 1 (1 GPU, single sloppy, production residues): conf/mom error 8.82e-7/1.94e-6 (0) vs 8.66e-7/1.91e-6 (1).

TODO(next-session): (1) report 3a to the lead for validator check (reference forces: job 65437482; above);
(2) optional tight-tolerance DoRevTest (dirs `runs/quda_solver/revt_r1_g{0,1}`, need REMEZ files for residue
1e-11); (3) start 3b (recon-13 for neutral flavours, §8d).

## 10. Phase 4.1 (first item): fermion force pieces on QUDA fields — WIP

Done (2026-11-29, commits b1a1371 + job script): `ospq_shim_oprod_resident` (quda_shim.cpp): outer product of the
resident multishift solutions (`make_resident_solution = 1`) with x_o = D^Q_oe x_e (QUDA Dirac from the solver's
invert param) via `quda::computeStaggeredOprod`, coeff 8 a_i, written to a QDP buffer (host or device).
`quda_ref_check --sigma`: QUDA solves on `force_pseudofermions` + oprod + host phases vs `sigma_prime.osp`:
relative L2 4.0e-13 (L8 charged, 1 rank), 4.4e-13 (2 ranks), 4.7e-13 (L24, 1 rank); max abs 1.5e-12..2.7e-12
(job 65530504) — limited by the 1e-12 solver tolerance of both sides. **The residue = 8 a_i mapping and the
parity/phase conventions of QUDA_NOTES §4.1 are verified.**



`QudaFermionForce` (default 0, commit 9d79ca6): force solves keep their solutions resident (no X_i copy-back,
no recheck), `osp_quda_oprod_accumulate` adds O via the shim into `taux_conf_acc`; OSP phases + stout chain rule
unchanged. Job 65530910, 2 traj 24^4, double solves, dH QudaFermionForce 0 / 1: 1 GPU +0.0245607747 / +0.0245607777,
-0.0190815558 / -0.0190815565; 4 GPU +0.0473907751 / +0.0473907671, -0.0350239077 / -0.0350239114
(|Delta dH| <= 8e-9, gate 1e-8 PASS). MD time 37.28 -> 36.88 s (1 GPU), 14.93 -> 14.80 s (4 GPU).

DoRevTest 1 (job 65531485, 24^4, 1 GPU, double solves, production residues): conf/momenta error
3.03e-9 / 7.78e-9 (QudaFermionForce 0) vs 2.44e-9 / 6.24e-9 (1) — PASS (same level, solver-limited).

TODO(next-session): ipdot element-wise vs `tests/reference` `fermion_force.osp` (1r/2r, <= 1e-12 relative)
via a driver that runs fermion_force_soloopenacc with QudaFermionForce on the reference pseudofermions (needs the
physical -> OSP logical layout conversion of the reference conf/pseudofermions; not started);
then move phases + TA(U Sigma) to custom kernels on QUDA fields and the stout forward/chain rule (below).
Original plan (docs/PHASE4_DESIGN.md §2.2 (ii), §2.4 stage 4.1):
1. Keep the multishift solutions resident (`make_resident_solution`, quda.h:425) instead of copying X_i back.
2. Shim (quda_shim.cpp, compiled with QUDA headers; CUDA kernels need nvcc -> add a small `quda_force.cu`
   built with $CUDA_HOME/bin/nvcc and QUDA's flags, or use QUDA's `computeStaggeredOprod`
   (include/staggered_oprod.h) for the phase-free outer product O = sum_i a_i [h_i s_i^dag, -s_i h_i^dag]
   with x_o = D_oe x_e from `dslashQuda` / Dirac::Dslash, residue_i = 8 a_i (QUDA_NOTES §4.1)).
3. Custom kernels: Sigma' += e^{i theta} O per flavour (phases from the QDP-ordered phase buffer), and
   F = -TA(U Sigma) (OSP `multiply_conf_times_force_and_take_ta_nophase` convention) on the native fields;
   while the stout chain rule stays OSP, copy Sigma' back to OSP's gl3 layout via the shim (QDP order, recon 18).
4. Gates: Sigma' (`sigma_prime.osp`), Sigma, ipdot vs tests/reference 1r/2r <= 1e-12 relative (extend
   quda_ref_check), 1-traj dH vs OSP path <= 1e-8 (double solves), DoRevTest, 1 vs 4 GPU; then 24^4 timings.
5. Afterwards: stout forward via STOUTStep (dir_ignore = 4) through the shim keeping all levels, + chain rule.

## 7. Open problems

- (resolved) Full RHMC with StoutSteps > 0 on nvhpc 24.5 needed the `stouting.c` workaround until
  miscompile #2 was fixed (0345c77, merged from quda-port 52f0278).
- Speed: the QUDA multishift is only 1.1-1.8× faster than OSP's (bandwidth-bound shift updates,
  host staging, mixed precision refines every shift in double). Next: device-resident spinors
  (step B), mixed-precision tuning (refinement policy, `reliable_delta`), pinned buffers.
- `exit()` from OSP while QUDA is initialised (e.g. a critical inverter failure) ends in a
  double-free abort in QUDA's static destructors (`__cxa_finalize`, no `endQuda` called);
  harmless (the run is aborting anyway) but noisy.
- Mixed precision: QUDA's `true_res_offset` unusable (see §6); our own check covers it.

## Job log

| date (UTC) | job id | nodes | wall | purpose | result |
|---|---|---|---|---|---|
| 2026-11-29 19:39-19:42 | 65531485 | 1 (2 GPU used) | ~3:00 | DoRevTest QudaFermionForce 0 vs 1, 1 GPU | 3.0e-9/7.8e-9 vs 2.4e-9/6.2e-9, PASS |
| 2026-11-29 19:34-19:38 | 65530910 | 1 (4 GPU) | 4:22 | Phase 4.1 WIP: 2 traj QudaFermionForce 0 vs 1, 1 and 4 GPU | dH equal to <= 8e-9 (§10) |
| 2026-11-29 19:30-19:31 | 65530504 | 1 (4 GPU) | ~0:30 | Phase 4.1 WIP: Sigma' via QUDA oprod vs reference, L8 charged 1/2 ranks, L24 | PASS, 4e-13 relative (§10) |
| 2026-11-29 16:24-16:34 | 65514217 | 1 (4 GPU) | 9:22 | Phase 3a re-run (Taylor link update): test (f) 1/4 ranks, trajectories QudaGaugeMD 0/1, DoRevTest | all PASS, §9 |
| 2026-11-28 18:17-18:26 | 65437974 | 1 (4 GPU) | 9:14 | Phase 3a first run (expsu3): test (f), trajectories, DoRevTest | links 1e-11 vs OSP -> Taylor switch |
| 2026-11-28 18:09-18:10 | 65437482 | 1 (4 GPU) | ~1:00 | QUDA gauge force vs reference data, timings | all PASS, §9 |
| 2026-11-28 17:48-18:03 | 65436017 | 1 (4 GPU) | 15:00 | final 2.2: solver tests after merge; trajectories OSP / QUDA double / single / single-no-recheck, 1 and 4 GPU | tests PASS; §8c |
| 2026-11-28 17:48-17:49 | 65436033 | 1 (4 GPU) | 1:19 | QUDA staggered_invert_test multishift recon 18/12/8 × double/single/half, 1 and 4 GPU | recon 18 timed; 12/8 not instantiated for naive staggered (abort) |
| 2026-11-28 17:50-17:52 | 65436138 | 1 (4 GPU) | 1:43 | same with recon 13/9 (and 18/13, 18/9 pairs) | §8d |
| 2026-11-28 13:32-13:43 | 65421296 | 1 (4 GPU) | 11:00 | device-pointer spinors/gauge tests, reliable_delta sweep 0.01/0.1/0.3, trajectories device spinors double/single, 1 and 4 GPU | all tests PASS (98/100 checks); §8b |
| 2026-11-28 13:21-13:29 | 65420907 | 1 (4 GPU) | 7:16 | Phase 2.2 profile: 3 production traj 24^4, UseQuda 0/1, 1 GPU (two concurrent runs) and 4 GPU | §8; UseQuda 0 4-GPU run again segfaults in MPI_Finalize after the last trajectory |
| 2026-11-28 13:13-13:17 | 65420272 | 1 (4 GPU) | 3:36 | after toolchain fix #1: quda_solver_test conf r1/r2/r4 + Wilson r2; HMC 1 traj UseQuda 0 vs 1 on 1 and 4 GPUs | all PASS; HMC: ΔH agrees to 3e-5, plaquette to 3e-12; UseQuda 0 4-rank segfault in MPI_Finalize (pre-existing) |
| 2026-11-28 12:57-12:58 | 65418799 | 1 (4 GPU) | 0:56 | quda_ref_check vs tests/reference (L8 charged, L24), 1/2/4 ranks, double + single, physical order | all 10 runs PASS (§6b) |
| 2026-11-28 12:30-12:52 | 65416562 | 1 (4 GPU) | 22:07 (cancelled when done) | quda_solver_test 24^4 conf/random-charged conf on 1/2/4 ranks (TLSM builds quda_r{1,2,4}); 1-traj HMC UseQuda 0/1 | first round: all layout/dslash/Mat checks pass, mixed-precision QUDA true_res bookkeeping bug found; after the fix all 6 runs PASS; HMC aborted in RA range check (nvhpc 24.5 smearing) |
