# QUDA notes for the OpenStaPLE port

QUDA version: develop `af7e150` (local branch `openstaple-pin`), source at
`/leonardo_work/INF26_npqcd/rdionisi/quda/src`. Every API element below is cited as
`quda.h:LINE` / `enum_quda.h:LINE` (both in `include/`), and implementation facts as
`lib/FILE:LINE` or `include/kernels/FILE:LINE`. OpenStaPLE references (`src/...`) point
to the conventions documented in `docs/ARCHITECTURE.md` (abbreviated "ARCH §n").
Conventions: OSP = OpenStaPLE, D_OSP = the ½-normalised hopping term of ARCH §4,
H = OSP momentum (traceless Hermitian), P = QUDA momentum (traceless anti-Hermitian).

Nothing here has been run yet; items marked **(verify)** need a unit test before the port
relies on them.

---------------------------------------------------------------------------------------

## 0. Summary of the decisive facts

1. The naive staggered operator `QUDA_STAGGERED_DSLASH` (`enum_quda.h:98`) uses the
   resident `gaugePrecise` field (`lib/interface_quda.cpp:1736`), i.e. a field loaded with
   `type = QUDA_WILSON_LINKS` (= `QUDA_SU3_LINKS`, `enum_quda.h:25,32`). The **same**
   resident field is used by `computeGaugeForceQuda`, `updateGaugeFieldQuda`, `plaqQuda`
   with `use_resident_gauge` (`lib/interface_quda.cpp:4140,4971,5129`). OSP needs two
   different fields at the same time (thin U without phases for the gauge MD, smeared V with
   per-flavour U(1)/KS phases for the fermions), so they cannot both be resident.
2. Staggered dslash kernels exist only for phase type MILC or TIFR
   (`lib/dslash_staggered.hpp:54-76`); for any other `staggered_phase_type` (e.g. CHROMA or
   NO with SU3 links) **no branch is taken and nothing is computed, without an error**.
3. OSP's KS phase convention (η_x=1, η_y=(−1)^x, η_z=(−1)^{x+y}, η_t=(−1)^{x+y+z}, ARCH §3)
   differs from QUDA's MILC one (dim0: (−1)^{x3}, dim1: (−1)^{x3+x0}, dim2: (−1)^{x3+x0+x1},
   dim3: 1 × boundary; `include/kernels/gauge_phase.cuh:45-54`,
   `include/index_helper.cuh:955-963`). Together with the U(1) background field and the
   imaginary μ (links ∈ U(3)) this forces **`QUDA_RECONSTRUCT_NO` (18) for every precision
   of the fermion field**, with all OSP phases multiplied into the links on our side and the
   field labelled `staggered_phase_type = QUDA_STAGGERED_PHASE_MILC`,
   `staggered_phase_applied = 1` (see §1.3).
4. Normalisation: QUDA's even-even operator is `4m² − D^Q_eo D^Q_oe` with
   D^Q = 2·D_OSP (`lib/dirac_staggered.cpp:192-197`, `include/kernels/dslash_staggered.cuh:195-300,353`),
   i.e. **M_QUDA = 4·M_OSP**. In `invertMultiShiftQuda` the mass is overridden by
   `mass = sqrt(offset[0]/4)` (`lib/interface_quda.cpp:3743`) and shift i solves
   `(offset[i] − D^Q_eo D^Q_oe) x_i = b`. Hence **offset[i] = 4(m² + b_i)** and
   **X_i(OSP) = 4·x_i(QUDA)** (§3.3).
5. `computeStaggeredForceQuda` (`quda.h:1597`) projects TA(U·oprod) straight into the momentum
   (`lib/interface_quda.cpp:4490-4491`); it never exposes the outer product dS/dV, which the
   stout/HEX chain rule needs. QUDA has **no smearing-force back-propagation** (no stout/HEX
   force anywhere in `lib/`, §6). The fermion force for smeared actions must stay
   OSP/custom CUDA.
6. Most public gauge/momentum entry points copy from/to **host** memory
   (`gParam.location = QUDA_CPU_FIELD_LOCATION` hard-coded, `lib/interface_quda.cpp:4131,4214,4391,4947,5081`;
   `saveGaugeQuda` refuses non-CPU output, `:873`). Only spinors have explicit
   `input_location/output_location` (`quda.h:107-108`) that may point to device memory.

---------------------------------------------------------------------------------------

## 1. Gauge field import

### 1.1 API

- `loadGaugeQuda(void *h_gauge, QudaGaugeParam *param)` (`quda.h:1164`), implementation
  `lib/interface_quda.cpp:672-866`. It frees the previous field of the same `type`
  (`:710-726`), copies the input into a native precise field (`:729-748`), derives sloppy,
  precondition, refinement and eigensolver copies (`:763-815`), stores them as
  `gaugePrecise/Sloppy/...` for `QUDA_WILSON_LINKS` (`:827-836`) and rebuilds the extended
  resident field (`updateExtendedGaugeResident`, `:836`). No phase is applied or removed at load.
  Every call frees and re-creates all copies and the extended field (halo exchange), so a
  load per fermion-force evaluation has a fixed cost on top of the transfer.
- `freeGaugeQuda` (`quda.h:1169`), `freeUniqueGaugeQuda(QudaLinkType)` (`quda.h:1175`),
  `saveGaugeQuda` (`quda.h:1192`, CPU output only, `lib/interface_quda.cpp:873`).
- `QudaGaugeParam` fields relied on (`quda.h:32-96`): `location` (:34), `X[4]` local dims (:36),
  `type` (:42), `gauge_order` (:43), `t_boundary` (:45), `cpu_prec` (:47), `cuda_prec` (:49),
  `reconstruct` (:50), `cuda_prec_sloppy`/`reconstruct_sloppy` (:52-53),
  `cuda_prec_refinement_sloppy`/`reconstruct_refinement_sloppy` (:55-56),
  `cuda_prec_precondition`/`reconstruct_precondition` (:58-59),
  `cuda_prec_eigensolver`/`reconstruct_eigensolver` (:61-62), `gauge_fix` (:64),
  `staggered_phase_type` (:75), `staggered_phase_applied` (:76), `i_mu` (:78),
  `overwrite_mom` (:83), `use_resident_gauge`/`use_resident_mom` (:85-86),
  `make_resident_gauge`/`make_resident_mom` (:87-88), `return_result_gauge`/`return_result_mom` (:89-90).
  Defaults/validation: `lib/check_params.h:44-150` (e.g. `t_boundary` must be set, `:80`).

### 1.2 Host order: use `QUDA_QDP_GAUGE_ORDER`

`QUDA_QDP_GAUGE_ORDER` (`enum_quda.h:42`, "*gauge[mu], even-odd, spacetime, row-column"):
accessor `gauge[dir][(parity*volumeCB + x_cb)*18 + 2*(3*row+col) + reim]`
(`include/gauge_field_order.h:2242-2266`). QUDA's checkerboard index is
`x_cb = (x0 + X0·(x1 + X1·(x2 + X2·x3))) / 2`, parity = (x0+x1+x2+x3) mod 2 in local
coordinates (`getCoordsCB`, `include/index_helper.cuh:292-309`).

This is OSP's `snum_acc` restricted to the local slab (ARCH §2.1), so with QUDA
`X = {LOC_N0, LOC_N1, LOC_N2, LOC_N3}` in **logical** order:

```
gauge[μ][(p·VolCB + idxh − D3_HALO·LNH_VOL3/2)·18 + 2(3R+C) + reim]  =  conf[2μ+p].rR.cC[idxh]
for idxh in [D3_HALO·LNH_VOL3/2, (D3_HALO+LOC_N3)·LNH_VOL3/2)          (contiguous slab)
```

i.e. a pure SoA→AoS transpose plus an offset, no site permutation, row r2 must be
**rebuilt** (OSP never stores it, ARCH §2.2) or, for the fermion field, computed from the
phased U(3) link. Conditions: OSP parity == QUDA parity, true when `D3_HALO` is even
(TLSM/DBW2); with Wilson and `NRANKS_D3 > 1` (`D3_HALO = 1`) OSP-even = QUDA-odd (§8).
`QUDA_MILC_GAUGE_ORDER` (`enum_quda.h:45`, `[parity][site][dir][18]`,
`include/gauge_field_order.h:2358-2368`) would need the four directions interleaved; QDP is
the natural match. Build requirement: QDP order needs `BUILD_QDP_INTERFACE`
(`include/instantiate.h:37-41`, CMake `QUDA_INTERFACE_QDP`, default ON, `CMakeLists.txt:177`);
the MILC-phase staggered dslash needs `BUILD_MILC_INTERFACE` (`lib/dslash_staggered.hpp:56-63`,
`QUDA_INTERFACE_MILC`, default ON, `CMakeLists.txt:178`). Keep both ON.

Dimension order: keeping OSP's logical order (QUDA X[3] = OSP d3 = physical z in
production, ARCH §2.4) is fine for the fermion field because all phases are pre-applied
with recon-18 (§1.3) and the gauge action is isotropic. Consequences: QUDA's notion of
"time" (`t_boundary`, `i_mu`, temporal plaquette `plaq[2]`, `polyakovLoopQuda` dir 3 only,
`lib/interface_quda.cpp:5146`) refers to logical d3, not physical t.

### 1.3 Fermion field: phases, boundary, reconstruct

- Build Ũ_μ(x) = e^{iθ_μ(x)} V_μ(x) on our side (θ from `ferm_param.phases`, ARCH §3), all
  3 rows, per flavour (different charges/μ give different Ũ).
- `type = QUDA_WILSON_LINKS` (required by `QUDA_STAGGERED_DSLASH`, see
  `loadFatLongGaugeQuda`, `lib/interface_quda.cpp:3214-3216`).
- `staggered_phase_type = QUDA_STAGGERED_PHASE_MILC` (`enum_quda.h:547`) — the only
  value for which a dslash is instantiated with SU3 links (`lib/dslash_staggered.hpp:54-76`) —
  and `staggered_phase_applied = 1` so that QUDA never tries to apply its own pattern.
  With recon-18 the phase template argument is unused: the generic `Reconstruct::Unpack`
  ignores it (`include/gauge_field_order.h:1069-1107`).
- `reconstruct = reconstruct_sloppy = reconstruct_refinement_sloppy =
  reconstruct_precondition = reconstruct_eigensolver = QUDA_RECONSTRUCT_NO`
  (`enum_quda.h:69`). Recon-12/8 rebuild row 3 as conj(r0×r1) times a sign known only for
  QUDA's own phase patterns with the boundary on dim 3
  (`include/gauge_field_order.h:1184-1240`, `timeBoundary` `:1129-1160`); they are wrong
  for U(3) links and for OSP's KS pattern.
- `t_boundary`: irrelevant for recon-18 staggered dslash (only used in `StaggeredPhase()`
  for recon 12/8, `include/index_helper.cuh:962`); set `QUDA_PERIODIC_T` (`enum_quda.h:56`) so
  that any accidental phase removal cannot add a second boundary sign.
- Do not call `computeGaugeForceQuda`/`computeGaugePathQuda` on this field: they call
  `removeStaggeredPhase()` when the applied flag is set (`lib/interface_quda.cpp:4159,4237`),
  which would multiply our phases by QUDA's MILC pattern (`include/kernels/gauge_phase.cuh:25-38,82-93`).
  `plaqQuda` on it would include the phases (no removal, `:5125-5138`).
- Possible alternative for the special case Charge = 0 and μ̃ = 0: permute to physical
  order X = (x,y,z,t), let QUDA apply MILC phases + `QUDA_ANTI_PERIODIC_T` (recon-12/8
  allowed) and transform vectors with ε(x) = (−1)^{t(x+y+z)}, which maps OSP's KS phases onto
  QUDA-MILC ones (η'_μ(x) = ε(x)η_μ(x)ε(x+μ̂); derivation, requires even extents). This gives
  M' = E M E, same spectrum; element-wise comparison then needs the ε transform. Not
  recommended for a first port.

### 1.4 Thin links for the gauge part

SU(3), no phases: `staggered_phase_type = QUDA_STAGGERED_PHASE_NO` (`enum_quda.h:546`),
`staggered_phase_applied = 0`, `t_boundary = QUDA_PERIODIC_T`, recon-12 allowed
(`lib/gauge_field.cpp:78-80` only requires SU3 link type). Third row: rebuild it on the host
side before upload (QDP order carries 18 reals even when the device copy is recon-12).

### 1.5 Residency

- Gauge: `use_resident_gauge`, `make_resident_gauge`, `return_result_gauge`
  (`quda.h:85-90`) act on the single `gaugePrecise` (`lib/interface_quda.cpp:4140,4187-4196,4971-4986`).
- Momentum: `momResidentQuda(void *mom, QudaGaugeParam*)` (`quda.h:1419`,
  `lib/interface_quda.cpp:4271-4311`): `make_resident_mom=1, return_result_mom=0` uploads a
  host momentum to `momResident`; `make_resident_mom=0, return_result_mom=1` downloads it and
  frees it. Other combinations are errors (`:4290-4293`).
- Solutions: `make_resident_solution` / `use_resident_solution` (`quda.h:425,428`); the
  multishift keeps `solutionResident` (`lib/interface_quda.cpp:3791-3803,3983`).
- Device-pointer input for gauge fields: `QudaGaugeParam.location` (`quda.h:34`) is copied
  into `LatticeFieldParam.location` (`include/lattice_field.h:129-139`) but `mem_type` is
  forced to `QUDA_MEMORY_HOST` there (`:137`); no interface in the repository loads a gauge
  field from device memory through `loadGaugeQuda` (MILC uses host, `lib/milc_interface.cpp`).
  **(verify)** whether `location = QUDA_CUDA_FIELD_LOCATION` + device pointer works for QDP
  order; otherwise every load of Ũ costs a D2H + H2D of 4·V·18 doubles.

---------------------------------------------------------------------------------------

## 2. Fermion fields

- Host spinor parameters come from `QudaInvertParam` via
  `ColorSpinorParam(void*, QudaInvertParam&, X, pc_solution, location)`
  (`include/color_spinor_field.h:156-216`): nSpin = 1 for `QUDA_STAGGERED_DSLASH`
  (`:160-163`); with a PC solution the field is a single parity, `x[0] /= 2`
  (`:176-179`); the parity is implied by `matpc_type` (`:181`).
- `dirac_order = QUDA_DIRAC_ORDER` (`enum_quda.h:249`, as MILC, `lib/milc_interface.cpp:921`)
  → `QUDA_SPACE_SPIN_COLOR_FIELD_ORDER`, even-odd site order (`include/color_spinor_field.h:204-206`):
  for nSpin = 1 the host buffer is `[x_cb][color][re,im]`, 6 doubles per site.
  OSP `vec3_soa` is SoA {c0,c1,c2}[sizeh] → transpose, drop the halo slab offset
  `D3_HALO·LNH_VOL3/2`.
- Only even-site vectors: `solution_type = QUDA_MATPC_SOLUTION` (`enum_quda.h:158`),
  `solve_type = QUDA_DIRECT_PC_SOLVE` (`enum_quda.h:168`), `matpc_type = QUDA_MATPC_EVEN_EVEN`
  (`enum_quda.h:220`); pass a pointer to VolCB·6 doubles (MILC passes base + parity offset,
  `lib/milc_interface.cpp:1168-1173`).
- Locations: `input_location`, `output_location` (`quda.h:107-108`, default CPU
  `lib/check_params.h:562-563`); QUDA checks the pointer kind and warns on mismatch
  (`lib/check_params.h:572-573`). With OpenACC, `#pragma acc host_data use_device(...)`
  can hand device pointers. **(verify)** that `QUDA_DIRAC_ORDER` is accepted on the device
  side; `QUDA_INTERNAL_DIRAC_ORDER` (`enum_quda.h:248`) is the zero-copy alternative but
  its layout is QUDA-internal (precision dependent) and should not be written by OSP kernels.
- Precision of the host fields: `cpu_prec` (`quda.h:244`) = `QUDA_DOUBLE_PRECISION`
  (`enum_quda.h:64`).
- `gamma_basis` (`quda.h:253`) is ignored for nSpin = 1 but must be valid
  (`QUDA_DEGRAND_ROSSI_GAMMA_BASIS`, `enum_quda.h:369`; MILC sets it, `lib/milc_interface.cpp:920`).

---------------------------------------------------------------------------------------

## 3. Staggered operator and multishift solver

### 3.1 What QUDA applies

- Hopping term (`applyStaggered`, `include/kernels/dslash_staggered.cuh:195-300`):
  `out(x) = Σ_μ [ U_μ(x) in(x+μ̂) − U_μ(x−μ̂)† in(x−μ̂) ]`, multiplied by
  `dagger_scale = dagger ? −1 : +1` (`:91,353`). No ½. With identical phased links
  **D^Q = 2·D_OSP** (same sign).
- `xpay` form: `out = a·x − D^Q in` (`:355-367`); `DiracStaggered::M = 2m − D^Q`
  (`lib/dirac_staggered.cpp:50-68`) = 2·(m + D_OSP)† since D_OSP† = −D_OSP.
- PC operator (`DiracStaggeredPC::M`, `lib/dirac_staggered.cpp:175-198`):
  `M_pc = 4m² − D^Q_eo D^Q_oe` on the chosen parity ("Dslash applies D_eo, DslashXpay applies
  4m² − D_oe", `:192-194`). `MdagM` of the PC class is an error (`:200-203`).
- So **M_pc(m) = 4·(m² − D_eo D_oe)_OSP = 4·M_OSP** (ARCH §4). The sign of D cancels in
  M_pc; it matters only for vectors built with a single D (force, measurements).

### 3.2 `invertMultiShiftQuda`

`void invertMultiShiftQuda(void **_hp_x, void *_hp_b, QudaInvertParam *param)`
(`quda.h:1271`, `lib/interface_quda.cpp:3671-3991`):

- staggered requires `QUDA_MATPC_SOLUTION` + `QUDA_DIRECT_PC_SOLVE` (`:3694-3703`);
- offsets must be ascending (`:3723-3728`); OSP Remez files are ascending in `RA_b`
  (e.g. `saved_approxs/approx_-1_over_4_order_19_mloglm_6.4.REMEZ`) but nothing in OSP
  enforces it;
- `param->mass = sqrt(offset[0]/4)` (`:3741-3744`): the user `mass` is ignored;
- operator `DiracM` (not MdagM) for staggered (`:3824-3830`); the CG-M treats shift j as
  `offset[j] − offset[0]` on top of the base operator (`lib/inv_multi_cg_quda.cpp:181,293,460-462`),
  so shift i solves `(offset[i] − D^Q_eo D^Q_oe) x_i = b`;
- optional refinement per shift with `CG` if `true_res_offset[i] > tol_offset[i]`, using
  `setMass(sqrt(offset[i]/4))` (`:3845-3936`);
- optional action `Σ_i residue[i]·⟨b, x_i⟩` into `action[2]` (`compute_action`, `:3965-3970`;
  `quda.h:225-233`);
- `QUDA_MAX_MULTI_SHIFT = 32` (`include/quda_constants.h:31`) ≥ OSP `MAX_APPROX_ORDER = 25`
  (`src/RationalApprox/rationalapprox.h:8`).

### 3.3 Mapping OSP → QUDA

OSP solves (M_OSP + b_i) X_i = χ with M_OSP = m² − D_eo D_oe (ARCH §4). Since
4(M_OSP + b_i) = 4(m² + b_i) − D^Q_eo D^Q_oe:

```
offset[i]    = 4 (m² + b_i)              (ascending)
X_i (OSP)    = 4 · x_i (QUDA)
r(M) χ       = a0 χ + Σ_i a_i X_i = a0 χ + Σ_i (4 a_i) x_i       → residue[i] = 4 a_i if compute_action is used
tol_offset[i] = res (OSP)                 (both relative L2 norms: OSP sqrt(|r|²/|b|²),
                                          src/OpenAcc/inverter_multishift_full.c:164-165;
                                          QUDA stop = b2·tol², lib/solver.cpp:390-391)
```

`QudaInvertParam` fields (`quda.h:102-471`): `dslash_type = QUDA_STAGGERED_DSLASH` (:110),
`inv_type = QUDA_CG_INVERTER` (:111, `enum_quda.h:108`), `mass` (:113, overwritten),
`tol` (:145), `compute_true_res` (:149), `maxiter` (:152), `reliable_delta` (:153),
`reliable_delta_refinement` (:154), `num_offset` (:193), `offset[]` (:207), `tol_offset[]`
(:210), `true_res_offset[]` (:216), `iter_res_offset[]` (:219), `residue[]` (:225),
`compute_action`/`action` (:228,233), `solution_type`/`solve_type`/`matpc_type`/`dagger`
(:235-238; `QUDA_DAG_NO`, `enum_quda.h:227`), `mass_normalization` (:239),
`solver_normalization` (:240), `cpu_prec`/`cuda_prec`/`cuda_prec_sloppy`/`cuda_prec_refinement_sloppy`
(:244-247), `dirac_order` (:251), `use_init_guess` (:264), `verbosity` (:278), outputs `iter`,
`gflops`, `secs` (:280-282), `residual_type = QUDA_L2_RELATIVE_RESIDUAL` (:398, `enum_quda.h:197`),
`make_resident_solution`/`use_resident_solution` (:425,428), `chrono_*` (:431-446).

- `mass_normalization`: for staggered + MATPC solution only `QUDA_KAPPA_NORMALIZATION`
  rescales the source (`lib/solve.cpp:37-50`); use `QUDA_MASS_NORMALIZATION`
  (`enum_quda.h:231`, as MILC `lib/milc_interface.cpp:910`) → no rescaling.
- `solver_normalization = QUDA_DEFAULT_NORMALIZATION` (`enum_quda.h:237`) keeps the source as
  is; `QUDA_SOURCE_NORMALIZATION` normalises and rescales back (`lib/interface_quda.cpp:3814,3974`).
- Mixed precision: `cuda_prec_sloppy = QUDA_SINGLE_PRECISION` (or HALF, `enum_quda.h:62-63`),
  gauge `cuda_prec_sloppy` must match (precision check, `lib/interface_quda.cpp:1770-1772`),
  `reliable_delta` ≈ 0.1 (MILC: 1e-1 if mixed, else 0, `lib/milc_interface.cpp:1139`),
  refinement in `cuda_prec_refinement_sloppy` with `reliable_delta_refinement`
  (`lib/interface_quda.cpp:3850,3936`). This replaces OSP's `singlePInvAccelMultiInv` +
  per-shift refinement (ARCH §1.8).
- True residuals: with `compute_true_res = 1` QUDA fills `true_res_offset[i]` =
  ‖b − (M_pc+offset_i−offset_0) x_i‖/‖b‖ for shifts it solved in full precision, `∞` for the
  others (`lib/inv_multi_cg_quda.cpp:452-471`), then refines those above `tol_offset`
  (`lib/interface_quda.cpp:3877`). Because of the factor 4 the relative residual is the
  same in OSP and QUDA units. This is stricter than OSP's own check
  (`src/OpenAcc/inverter_multishift_full.c:212-224`, accepts ‖r‖²/‖b‖² ≤ 1).
- `MatQuda`/`MatDagMatQuda`/`dslashQuda` (`quda.h:1316,1378,1387`;
  `lib/interface_quda.cpp:1927-2010`) are available for element-wise Dirac checks:
  `dslashQuda(out, in, param, QUDA_ODD_PARITY)` gives D^Q_oe in = 2·D_oe in.

---------------------------------------------------------------------------------------

## 4. Fermion force

### 4.1 `computeStaggeredForceQuda` (`quda.h:1597`, `lib/interface_quda.cpp:4383-4502`)

What it does, in order:
1. requires the resident `gaugePrecise` with `StaggeredPhaseApplied()` and matching
   `staggered_phase_type` (`:4429-4436`), a PC `solve_type` (`:4451-4454`) and the resident
   solutions of the last multishift (`use_resident_solution`, `:4463-4466`); the
   `gauge` and `x` arguments are ignored (signature `void *, void **`, `:4383`);
2. x_odd = D^Q_oe x_even with the Dirac operator built from `inv_param` (`:4469`);
3. outer product `computeStaggeredOprod(force, x, {residue[i], 0}, nFace=1)` for every shift
   (`:4480-4486`), i.e. (`lib/staggered_oprod.cu:114-121`,
   `include/kernels/staggered_outer_product.cuh`, `outerProduct(a,b) = a b†`,
   `include/color_spinor.h:1061-1076`):
   - even x: F_μ(x) += residue_i · x_o(x+μ̂) x_e(x)†
   - odd  x: F_μ(x) += −residue_i · x_e(x+μ̂) x_o(x)†
4. `applyU` F ← Ũ·F with the **phased** resident links (`:4490`, `include/kernels/momentum.cuh:146-160`);
5. P ← TA(P + dt·delta·TA(F)) (`updateMomentum`, `:4491`, `include/kernels/momentum.cuh:91-117`).

Structure is identical to OSP's phase-free outer product O (`src/OpenAcc/fermion_force_utilities.c:30-93`,
ARCH §1.6) with s = X_i, h = D_oe X_i. In QUDA units x_e = X/4, x_o = D^Q_oe x_e = h/2, so
residue_i · x_o x_e† = residue_i · h X†/8 → **residue[i] = 8 a_i** reproduces O; the kick
P += dt·delta·TA(Ũ·O) corresponds to OSP's unsmeared H ← H − iελ_k TA(Ũ·O) with P = iH (§5.4),
i.e. `dt·delta = ελ_k` (derivation from the code; **(verify)** element-wise).

Why it does not fit OSP: the chain rule through stout/HEX (ARCH §1.6 step 5) needs Σ' =
Σ_flav e^{iθ}·O as a full 3×3 matrix *before* multiplication by V and before the TA
projection; `computeStaggeredForceQuda` only returns TA(Ũ·oprod) inside the momentum. It is
usable only with unsmeared fermions (`StoutSteps 0`). `computeStaggeredOprod` itself is
internal C++ (`include/staggered_oprod.h`), not part of `quda.h`.

### 4.2 `computeHISQForceQuda` (`quda.h:1615`, `lib/interface_quda.cpp:4504-...`)

Outer products with 1- and 3-hop terms (`computeStaggeredOprod(..., 3)`, `:4608,4624`),
then HISQ-specific chain rule: fat7 staples force, Naik long-link force, re-unitarisation
force (`level2_coeff[6]`, `fat7_coeff[6]`, `w_link`, `v_link`, `u_link`). It hard-codes the
HISQ smearing tree; there is no entry point for stout or HEX. Not usable for OSP.

### 4.3 What OSP needs instead

Custom CUDA (or the existing OpenACC kernels) for: outer product + phases (Σ'), stout chain
rule (`compute_lambda`/`compute_sigma`), HEX chain rule, TA(U·Σ). QUDA provides the solves
(and can provide x_o via `dslashQuda`). Data handoff: X_i from `invertMultiShiftQuda`
(`output_location`, §2) ×4 → OSP layout.

---------------------------------------------------------------------------------------

## 5. Gauge force, link update, momentum action, plaquette

### 5.1 `computeGaugeForceQuda` (`quda.h:1434`, `lib/interface_quda.cpp:4124-4205`)

`int computeGaugeForceQuda(void *mom, void *sitelink, int ***input_path_buf, int *path_length,
double *loop_coeff, int num_paths, int max_length, double dt, QudaGaugeParam *param)`.

- Kernel (`include/kernels/gauge_force.cuh:55-92`): for each link, accum = Σ_p c_p W_p where
  W_p is the product along path p **starting at x+μ̂** ("pre-shifted", `:69-75`), then
  P ← makeAntiHerm(P − dt·U_μ(x)·accum) (`:79-87`); host reference identical
  (`tests/host_reference/gauge_force_reference.cpp:148-172`).
- Path encoding (`tests/gauge_path_test.cpp:32-...`): 0..3 = +dir, 7−d = −d. For link
  direction 0 the plaquette staples are `{1,7,6} {6,7,1} {2,7,5} {5,7,2} {3,7,4} {4,7,3}`
  (entries 0–5, `path_length` 3); the 18 rectangle staples are entries 6–23
  (`path_length` 5): 12 of type "2 along μ" (e.g. `{0,1,7,7,6}`, `{1,7,7,6,0}`, `{6,7,7,1,0}`,
  `{0,6,7,7,1}` per ν) and 6 of type "2 along ν" (`{6,6,7,1,1}`, `{1,1,7,6,6}` per ν).
  Entries 24–47 are 6-link chairs, not needed. The same tables exist for dirs 1–3
  (`path_dir_y/z/t`). The test passes `max_length = 6` (`tests/gauge_path_test.cpp:94`).
- OSP mapping (ARCH §1.5, §5): U·S_OSP = c0·Σ plaquettes through the link + c1·Σ rectangles
  through the link; OSP kick H ← H + i·h λ_k (β/3)·TA(U S_OSP). With P = iH:
  P ← P − h λ_k (β/3)·TA(U S_OSP). So **loop_coeff = {c0 ×6, c1 ×18}** (`C_ZERO`, `C_ONE`,
  `src/Include/common_defines.h:77-102`), **dt = −deltas_Omelyan[3|5|6]**
  (= h·{λ,1−2λ,2λ}·β/3 > 0, `src/OpenAcc/md_parameters.c:35-41`). MILC's comment "for MILC this
  is dt*beta/3" (`quda.h:1431`) is the same normalisation.
- Inputs: host `sitelink` (`gParam.location = QUDA_CPU_FIELD_LOCATION`, `:4131`) or resident
  `gaugePrecise` (`use_resident_gauge`); host `mom` or `momResident`; `overwrite_mom`
  zeroes first (`:4149`). An extended copy of the gauge field (halo exchange) is built at every
  call (`:4157`) unless `make_resident_gauge`.
- PAR_TEMP: the per-link defect factors K (ARCH §1.5) cannot be expressed with uniform
  `loop_coeff` → not usable for PT runs.
- `computeGaugePathQuda` (`quda.h:1450`, `:4207-4269`): same paths, output = Σ c_p U W_p into a
  GL(3) field (no TA) — gives the staple sum if a custom force needs it.
- `computeGaugeLoopTraceQuda` (`quda.h:1464`, `lib/interface_quda.cpp:5157`): traces of closed
  loops on the resident field → S_g with closed plaquette/rectangle paths (example table
  `trace_path`, `tests/gauge_path_test.cpp:76-80`).

### 5.2 `updateGaugeFieldQuda` (`quda.h:1478`, `lib/interface_quda.cpp:4940-4992`)

U ← exp(dt·P)·U with `exact = 1` (`expsu3`) or an N-th order Taylor series, `conj_mom = 0`
(`include/kernels/gauge_update.cuh:34-72`). OSP: U ← exp(iδH)U = exp(δP)U, so **dt =
deltas_Omelyan[4]** (ARCH §1.4). Differences: OSP re-unitarises rows 0,1 after each update
(`src/OpenAcc/su3_utilities.h:1496-1535`), QUDA does not (recon-12 storage rebuilds row 3 only);
`projectSU3Quda` (`quda.h:1500`) works on a host field.

### 5.3 `momActionQuda` (`quda.h:1510`, `lib/interface_quda.cpp:5074-5103`)

Per link Σ_i ½(Im P_ii)² + Σ_{i<j}|P_ij|² − 4 (`include/kernels/momentum.cuh:26-52`)
= −½Tr P² − 4 = ½Tr H² − 4 → **S_mom(QUDA) = S_mom(OSP) − 16·V_loc** (summed over ranks).
The constant cancels in ΔH but not in printed actions.

### 5.4 Momentum layout

- QUDA momentum: `QUDA_ASQTAD_MOM_LINKS` (`enum_quda.h:35`), always `QUDA_RECONSTRUCT_10` on host
  and device for non-TIFR orders (`include/gauge_field.h:108-114`), 10 reals per link:
  `[P01.re, P01.im, P02.re, P02.im, P12.re, P12.im, P00.im, P11.im, P22.im, 0]`
  (`include/gauge_field_order.h:1258-1293`), traceless anti-Hermitian.
- Map: **P = iH**. From OSP `thmat_soa`: P01 = i·c01 → (−Im c01, Re c01), same for c02, c12;
  P00.im = rc00, P11.im = rc11, P22.im = −rc00−rc11. OSP `tamat_soa` (ipdot) is already
  anti-Hermitian: (c01, c02, c12, ic00, ic11, −ic00−ic11) copy directly.
- `computeStaggeredForceQuda` creates its host momentum with
  `gParam.reconstruct = gauge_param->reconstruct` (`lib/interface_quda.cpp:4392`), i.e. the host
  layout follows the *gauge* reconstruct field there, unlike the other routines (pitfall).
- `gaussMomQuda(seed, sigma)` (`quda.h:1651`) draws P with the same distribution as OSP
  (Box–Muller radius sqrt(−ln u), same λ-basis combination, `include/kernels/gauge_random.cuh:37-57`),
  but a different RNG stream (breaks OSP's NORANDOM tests).

### 5.5 `plaqQuda` (`quda.h:1657`, `lib/interface_quda.cpp:5125-5138`)

`plaq[0]` = mean of ReTr P/3 over all 6 planes, `plaq[1]` = planes without dim 3, `plaq[2]` =
planes with dim 3 (`lib/gauge_plaq.cu:20-41`). OSP `calc_plaquette_soloopenacc` =
Σ_x Σ_{μ<ν} ReTr P = `plaq[0]`·18·V_global. With logical ordering "temporal" means d3.

---------------------------------------------------------------------------------------

## 6. Smearing and flow

- `performGaugeSmearQuda(QudaGaugeSmearParam*, QudaGaugeObservableParam*)` (`quda.h:1735`,
  `lib/interface_quda.cpp:5378-5433`): smears `gaugePrecise` into `gaugeSmeared` with APE,
  STOUT, OVRIMP_STOUT, HYP (`enum_quda.h:614-622`). `QudaGaugeSmearParam` (`quda.h:883-903`):
  `n_steps` (:885), `rho` (:891), `smear_type` (:896), `dir_ignore` (:901),
  `smear_anisotropy` (:888), `meas_interval` (:895).
  - STOUT kernel = Morningstar–Peardon, Ω = ρ S U†, U' = exp(iQ)U
    (`include/kernels/gauge_stout.cuh:58-88`), same as OSP (ARCH §1.7).
  - **dir_ignore**: a negative value is turned into 3 (spatial-only stout!) for APE/STOUT
    (`lib/interface_quda.cpp:5400-5404`); `STOUTStep` maps values outside 0..3 to 4 = all
    directions (`lib/gauge_stout.cpp:18`). OSP smears in 4D → set `dir_ignore = 4`.
  - Only the last level is kept and only in `gaugeSmeared`, which the solver does not use
    (`gaugeSmeared` is only read by eigensolver/quark smearing, `lib/interface_quda.cpp:1834-1843,5197,5330`);
    getting it to the solver needs `saveGaugeQuda(type=QUDA_SMEARED_LINKS)` to host
    (`:893,934-943`) + `loadGaugeQuda`. No HEX smearing in QUDA (HYP is not HEX).
- No smearing force: `grep -ri stout lib/ include/` finds only the forward kernels
  (`lib/gauge_stout.*`, `include/kernels/gauge_stout.cuh`), the enum and the interface; no
  Λ/Σ back-propagation (searched for `StoutForce`, `stout_force`, `smearForce`: none).
  → stout and HEX chain rules stay custom.
- `performWFlowQuda` (`quda.h:1743`, `lib/interface_quda.cpp:5435-5533`): Wilson
  (`QUDA_GAUGE_SMEAR_WILSON_FLOW`) or Symanzik (`QUDA_GAUGE_SMEAR_SYMANZIK_FLOW`)
  flow (`enum_quda.h:619-620`), step `epsilon` (`quda.h:886`), `rk_order` 3 or 4 (`quda.h:889`),
  `t0`, `restart`, observables through `QudaGaugeObservableParam` (plaquette, energy, qcharge,
  `quda.h:858-878`). Can replace OSP's Wilson flow (ARCH §1.11) for measurements.
- `performGFlowQuda` (`quda.h:1755`, `lib/interface_quda.cpp:5535-...`): gauge flow coupled
  to spinor flow with `ApplyLaplace(..., a = 1, b = −8)` on **full-lattice** spinors
  (`cpuParam(..., pc_solution=false)`, `:5575`; `:5594-5595,5624`) — the one-link 4D covariant
  Laplacian. OSP's fermion flow uses the two-link staggered Laplacian with phases on single
  parity (ARCH §1.11, `src/OpenAcc/fermion_flow.c:195-218`). Different operator → QUDA's
  fermion flow does not reproduce OSP's `fermion_flow_meas`.

---------------------------------------------------------------------------------------

## 7. Communications

- `initCommsGridQuda(int nDim, const int *dims, QudaCommsMap func, void *fdata)`
  (`quda.h:1015`, `lib/interface_quda.cpp:405-452`): nDim must be 4 (`:409-411`); must be
  called before `initQuda` with MPI (`:468`); with `func == NULL` the rank map is
  lexicographic with the 4th index fastest (`lex_rank_from_coords`, `:367-376`;
  `quda.h:1006-1008`). Callback type `QudaCommsMap` (`quda.h:980`).
- OSP today: 1-D along logical d3, rank r owns d3 ∈ [r·LOC_N3, (r+1)·LOC_N3) (ARCH §6)
  → `dims = {1,1,1,NRANKS_D3}` with logical ordering; the default map gives coords (0,0,0,r)
  for rank r, consistent. A future 4-D grid needs a callback matching OSP's own rank layout
  (`rank_from_0123_rank`, `src/Mpi/geometry_multidev.h:312-317`, d0 fastest — opposite to
  QUDA's default).
- Communicator: `setMPICommHandleQuda(void *mycomm)` (`quda.h:1934`,
  `lib/interface_quda.cpp:394-398`) must be called before `initCommsGridQuda`; QUDA then uses
  that communicator instead of duplicating `MPI_COMM_WORLD` (`lib/communicator_mpi.cpp:50-54`).
  Needed for PT, where each replica lives on `devinfo.mpi_comm` (`src/Mpi/multidev.c:28-38`).
  `qudaSetCommHandle` is declared (`quda.h:986`) but **not implemented** anywhere in `lib/`
  (link error if used).
- Device: `initQuda(int device)` (`quda.h:1046`, `lib/interface_quda.cpp:559`): pass the same
  device OSP selects with OpenACC (`src/OpenAcc/main.c:1026`).
- What OSP's own halo exchange still needs during the transition: QUDA exchanges its own
  ghosts internally from interior data (`exchangeGhost`, `createExtendedGauge`), so fields
  handed to QUDA need no valid OSP halo. Fields coming back from QUDA (solutions X_i, and
  momenta/links if the gauge MD moves to QUDA) have no OSP halo: refresh with
  `communicate_fermion_borders` before `acc_Doe` in the force
  (`src/OpenAcc/fermion_force_utilities.c:196`) and with `communicate_su3_borders(GAUGE_HALO)`
  before smearing/staples. OSP smearing, chain rules, topological force, fermion measurements
  keep their 1-D d3 halos until they are rewritten.
- 4-D decomposition is therefore only possible once every kernel that remains in OSP
  supports it; QUDA itself accepts any `dims`.

---------------------------------------------------------------------------------------

## 8. Pitfalls and open questions

Pitfalls (established from the code):

1. Wrong `staggered_phase_type` (CHROMA/NO) → staggered dslash silently does nothing
   (`lib/dslash_staggered.hpp:54-76`). Add a unit test comparing `dslashQuda` with `acc_Doe`.
2. Recon-12/8 on the fermion field is wrong for OSP phases (§1.3).
3. `invertMultiShiftQuda` overwrites `param->mass` (`lib/interface_quda.cpp:3743`) and needs
   ascending offsets (`:3726`); offsets are the full 4(m² + b_i).
4. Factor 4 between QUDA and OSP solutions; factor 2 between D^Q and D_OSP; factor 8 in the
   force residues (§3.3, §4.1).
5. `performGaugeSmearQuda` STOUT defaults to 3-D smearing (`dir_ignore` < 0 → 3).
6. `momActionQuda` subtracts 4 per link.
7. Any QUDA gauge routine on a phased field removes QUDA-MILC phases or includes ours
   (§1.3); keep thin and phased fields strictly separate.
8. Only one resident `gaugePrecise`: thin-link gauge MD and the fermion solve cannot both be
   resident (§0.1).
9. OSP parity vs QUDA parity differ for Wilson + `NRANKS_D3 > 1` (D3_HALO odd, §1.2).
10. `computeStaggeredForceQuda` host momentum layout follows `gauge_param->reconstruct`
    (`lib/interface_quda.cpp:4392`).

Open questions (not determinable from the code):

1. Does `loadGaugeQuda` accept a device pointer with `location = QUDA_CUDA_FIELD_LOCATION`
   and QDP order (§1.5)? If not, each Ũ load is a host round trip per fermion force and per
   flavour.
2. Does the device-side copy accept `QUDA_DIRAC_ORDER` spinors from OpenACC device memory
   (`input_location = QUDA_CUDA_FIELD_LOCATION`)?
3. Stream/synchronisation contract between OpenACC async queues and QUDA streams: is an
   `acc wait` before and a device sync after each QUDA call sufficient, and do both use the
   CUDA primary context with nvhpc 24.5 / 25.11?
4. Device memory budget: QUDA's pool allocator plus OSP's resident arrays on 64 GB A100 for
   the 4HEX runs — to be measured.
5. Is the integrator structure (ARCH §1.3) and the per-flavour phase set compatible with
   QUDA's chronological solver (`chrono_*`) for the MD solves? (OSP's own
   `extrapolateInvsForce` is marked "not implemented".)
6. For PT runs (K defects) the gauge force must stay custom: is PT in scope for the first
   QUDA milestone? (user decision)
7. Fermion flow: is switching to QUDA's one-link Laplacian acceptable physics-wise, or must
   OSP's two-link staggered flow be kept (user decision)?

---------------------------------------------------------------------------------------

## 9. Proposal for the Phase 2 solver integration

Scope: replace only the multishift solves; everything else (smearing, outer product, chain
rules, gauge MD, measurements) stays OpenACC. This avoids the resident-field conflict (§0.1)
and the missing smearing force (§6).

**Call site.** All RHMC solves go through `inverter_multishift_wrapper`
(`src/OpenAcc/inverter_wrappers.c:45-115`): heat bath (`src/OpenAcc/update_versatile.c:267`),
accept/reject (`:486`), MD force (`src/OpenAcc/fermion_force.c:243`). Add a QUDA branch there
(compile-time `USE_QUDA` + runtime switch), keeping the OpenACC path for A/B tests. The
single-shift `inverter_wrapper` (`src/OpenAcc/inverter_wrappers.c:117-159`; used by
`recycleInvsForce`, `src/OpenAcc/fermion_force.c:239`, and by fermion measurements
`src/Meas/ferm_meas.c:66`) can follow later with `invertQuda` (`quda.h:1247`, same
offset/normalisation rules with one shift). The power method (`find_min_max.c`) stays.

**Gauge field (step A, host staging).** For the conf `ip.u` (V) and flavour f: an OpenACC
kernel writes Ũ = e^{iθ_f}V (3 full rows, local slab only) into a device QDP-order buffer,
`acc update self`, `loadGaugeQuda` with §1.3 settings (`QUDA_WILSON_LINKS`, QDP order,
recon 18 everywhere, `QUDA_STAGGERED_PHASE_MILC`, applied = 1, `QUDA_PERIODIC_T`,
X = {LOC_N0..LOC_N3}). Reload only when V or the phase set changes (key: MD step counter +
flavour; flavours with identical `phases` share one load). Step B: same with
`location = QUDA_CUDA_FIELD_LOCATION` and the device buffer, once open question 1 (§8) is
answered by a test.

**Fermion fields.** χ (even) → `acc update self` of the local slab → transpose to
`QUDA_DIRAC_ORDER` (6 doubles/site) → `invertMultiShiftQuda` with `offset[i] = 4(m²+b_i)`,
`tol_offset[i] = res`, `residual_type = QUDA_L2_RELATIVE_RESIDUAL`, `compute_true_res = 1`,
double precision first → x_i transposed back ×4 into `ferm_shiftmulti_acc[i]`, H2D, then
`communicate_fermion_borders` on each (needed by `acc_Doe` in the force). Iteration count
from `param.iter` into `multishift_invert_iterations`. Step B: `input/output_location = CUDA`
with `acc host_data use_device` (open question 2). Step C: mixed precision
(`cuda_prec_sloppy = SINGLE`, `reliable_delta = 0.1`, refinement) replacing
`singlePInvAccelMultiInv`.

**Init/finalise.** After `init_multidev1D` and device selection: `setMPICommHandleQuda(&devinfo.mpi_comm)`,
`initCommsGridQuda(4, {1,1,1,NRANKS_D3}, NULL, NULL)`, `initQuda(same device)`;
`endQuda()` before `MPI_Finalize`. `QUDA_RESOURCE_PATH` persistent.

**Equivalence checks (in this order, double precision).**
1. Gauge/spinor round trip: OSP → QUDA order → OSP is the identity (bitwise).
2. `dslashQuda(·, QUDA_ODD_PARITY)` = 2·`acc_Doe` and `QUDA_EVEN_PARITY` = 2·`acc_Deo`,
   relative difference < 1e-13, with Charge ≠ 0 and ImChemPot ≠ 0 (catches phase type,
   recon, parity, dimension order) on 1 GPU and on NRANKS_D3 = 2, 4.
3. `MatQuda` (PC, mass m) = 4·`fermion_matrix_multiplication` (< 1e-13).
4. Multishift: every `true_res_offset[i]` ≤ `tol_offset[i]`; recompute
   ‖χ − (M_OSP + b_i)·4x_i‖/‖χ‖ with OSP's own operator ≤ res for every shift; r(M)χ agrees
   with the OpenACC solver to O(res).
5. Fermion force (`ipdot_acc`) element-wise vs the OpenACC path with identical χ (agreement
   O(residue_md)), then ΔH, plaquette and acceptance of the regression suite and of the
   24^4 reference; reversibility test; 1 vs 4 GPU.

---------------------------------------------------------------------------------------

## Solver port notes (solver & fermion force engineer, Phase 2)

Additional QUDA facts relied on by `src/Quda/` (develop `af7e150`); design in `docs/QUDA_SOLVER.md`.

1. MPI must be initialised before `initCommsGridQuda`: the MPI `Communicator` constructor asserts
   `MPI_Initialized` (`lib/communicator_mpi.cpp:45-48`). Single-rank OSP builds (no `MULTIDEVICE`)
   never call `MPI_Init`, so `osp_quda_init` calls it (and `MPI_Finalize` after `endQuda`).
2. `dslashQuda(out, in, param, parity)`: `parity` is the **destination** parity (`quda.h:1314`); host
   spinors are single-parity fields because `dslashQuda` builds them with `pc = true`
   (`lib/interface_quda.cpp:1941`, `x[0] /= 2` in `include/color_spinor_field.h:177`).
3. `MatQuda` with a PC solution multiplies the result by `0.25/kappa^2` for
   `QUDA_MASS_NORMALIZATION`, independently of the dslash type (`lib/interface_quda.cpp:2465-2469`);
   staggered does not otherwise use `kappa`, so the interface sets `kappa = 0.5`.
4. `checkGauge` (called by `invertMultiShiftQuda`) compares the solver's sloppy, precondition,
   refinement and eigensolver precisions with the loaded gauge copies and **reloads all sloppy
   copies** if any differs (`lib/interface_quda.cpp:2609-2620`). `checkInvertParam` defaults
   `cuda_prec_eigensolver` to the sloppy precision while `checkGaugeParam` defaults the gauge one
   to `cuda_prec` (`lib/check_params.h`), so leaving them unset with mixed precision costs a
   reload per solve: set all four explicitly and equal on both structs (`ospq_*_param`).
5. `invertMultiShiftQuda` aborts on a zero-norm source (`lib/interface_quda.cpp:3810`) and on
   non-ascending offsets (`:3726`); the interface returns X_i = 0 for a zero source and sorts
   the shifts (keeping the permutation).
6. Refinement and iteration count: with `compute_true_res = 1`, every shift whose true residual is
   above `tol_offset[i]` is refined with CG in `cuda_prec_refinement_sloppy` (`:3845-3936`); in
   mixed precision the multishift does not compute true residuals (they are `inf`), so every
   shift is refined. `param->iter` accumulates the multishift and the refinement iterations
   (`SolverParam::updateInvertParam`, `lib/solver.cpp:591`); `true_res_offset[i]` is updated by
   the refinement (`lib/solver.cpp:593-594`).
7. `saveGaugeQuda` with the same `QudaGaugeParam` (QDP order, CPU) returns the resident
   `gaugePrecise` (`lib/interface_quda.cpp:868-901`); used for the OSP -> QUDA -> OSP layout test.
8. Linking: the installed `libquda.so` contains the CUDA runtime statically (no `cudart` in its
   dynamic symbols) and uses the driver API (`cuMemAlloc` etc., `libcuda.so.1`, `libnvidia-ml.so.1`
   as `NEEDED`); `libstdc++` (gcc 12.2) comes through its RUNPATH. An nvc-linked OSP binary only
   needs `-L.. -lquda -Wl,-rpath,..`; on login nodes (no driver) the link needs
   `-Wl,--allow-shlib-undefined`. OpenACC (nvhpc 24.5) and QUDA share the device's primary context.
9. **QUDA bug (af7e150)**: in the refinement loop of `invertMultiShiftQuda`,
   `solverParam.true_res_offset[i] = solverParam.true_res[i]` (`lib/interface_quda.cpp:3946`) reads
   `true_res` (size `num_src` = 1, `include/invert_quda.h:298`) out of bounds for i > 0. With mixed
   precision every shift is refined, so the returned `true_res_offset[i>0]` is garbage (observed 0 and
   1e+79..1e+260, job 65416562); the solutions themselves are correct. Fix would be `true_res[0]`.
   The interface recomputes the residuals with OSP's operator instead.
   Minimal description for an upstream report: `invertMultiShiftQuda` with `compute_true_res = 1`,
   `num_src = 1`, any shift i > 0 that enters the refinement loop (always with mixed precision;
   sometimes in double when the multishift true residual is just above `tol_offset[i]`): on return
   `param->true_res_offset[i]` holds `solverParam.true_res[i]`, an element past the end of a
   `std::vector<double>` of size 1. Also seen in double with our reference data (job 65418799, 24^4:
   shift 1 reported 0.0). One-line fix: index `true_res[0]` (and `true_res_hq[0]` on the next line).
