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

## 6. Results

(pending)

## 7. Open problems

- OSP built with nvhpc 24.5 gives wrong results (toolchain agent); the "vs OSP" columns are not
  meaningful until that is fixed, the "vs host" columns are.

## Job log

| date (UTC) | job id | nodes | wall | purpose | result |
|---|---|---|---|---|---|
