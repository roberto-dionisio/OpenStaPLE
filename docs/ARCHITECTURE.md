# OpenStaPLE architecture (as of branch `quda-port`, HEAD 1c7ec0e)

Scope: the code path of a production RHMC run and the data layouts / conventions that a
QUDA port has to reproduce bit-for-bit (up to round-off). All references are
`file:line` relative to `src/`, except `build/`, `saved_approxs/`, `docs/` which are
relative to the repository root. When a statement is a derivation from the code
rather than a literal comment, it says so. Open points are collected in
[Section 8](#8-open-questions-for-the-port).

Notation used below:

- logical coordinates `d = (d0,d1,d2,d3)` in the local-and-halo ("LNH") frame,
  `d0` fastest in memory; `nd0..nd3 = LNH_N0..LNH_N3` (`Mpi/geometry_multidev.h:78-86`).
- physical coordinates `(x,y,z,t)`; the map is `d[geom_par.xmap] = x`, ...,
  `d[geom_par.tmap] = t` (`OpenAcc/backfield.c:69-72`).
- `p(d) = (d0+d1+d2+d3) mod 2` is the parity used by all kernels
  (e.g. `OpenAcc/plaquettes.c:33`, `OpenAcc/geometry.c:366`).
- `U_mu(x)` thin links, `V_mu(x)` smeared (stout/HEX) links seen by the fermions.

---------------------------------------------------------------------------------------

## 1. Hot path of one RHMC trajectory

### 1.1 Driver: `main.c`

- MPI / device init: `pre_init_multidev1D` / `init_multidev1D` (`OpenAcc/main.c:1099,1115`),
  device selection by `(single_dev_choice + myrank_world) % proc_per_node`
  (`OpenAcc/main.c:1026`).
- Fermion parameters and rational approximations: `init_ferm_params`
  (`OpenAcc/main.c:1151`), then `allocate_memory()` (`OpenAcc/main.c:1036-1053`),
  neighbour tables copied in (`OpenAcc/main.c:1169-1170`), U(1)/staggered phases
  computed on the host and uploaded (`OpenAcc/main.c:1172-1178`).
- Conf read (`read_conf_wrapper`, `OpenAcc/main.c:885`) then `acc update device(conf_acc)`
  (`OpenAcc/main.c:943,958`).
- Main loop (`OpenAcc/main.c:577-862`): unitarity check (`:585`), one trajectory
  `UPDATE_SOLOACC_UNOSTEP_VERSATILE(conf_acc, residue_metro, residue_md, ...)`
  (`OpenAcc/main.c:622-624`), **full conf copied back to the host after every
  trajectory** (`OpenAcc/main.c:629`), PT swap step (`perform_replica_step`,
  `OpenAcc/main.c:637`), measurements (`perform_all_measurements`, `OpenAcc/main.c:695`;
  fermionic ones `fermion_measures`, `OpenAcc/main.c:797`), conf save (`:706`).

### 1.2 One trajectory: `OpenAcc/update_versatile.c:45-664`

| step | code | notes |
|---|---|---|
| backup of the conf | `set_su3_soa_to_su3_soa(tconf_acc,conf_acc_bkp)` `:93` | **host** loop (`OpenAcc/su3_utilities.c:71-90`, no `acc` pragma); relies on the host copy made at `main.c:629` |
| momenta | `generate_Momenta_gauss(momenta)` `:110`, `acc update device(momenta)` `:114` | generated on the **host** (`OpenAcc/random_assignement.c:145-185`) |
| pseudofermions phi | `generate_vec3_soa_gauss` `:139`, upload `:143` | host RNG (`OpenAcc/random_assignement.c:67-92`) |
| smear links for fermions | `fermion_smearing_wrapper` `:150` | stout or HEX (`OpenAcc/hex_smearing.c:793-798`) |
| spectral range | `find_min_max_eigenvalue_soloopenacc` `:190` | min = m^2 exactly (`OpenAcc/find_min_max.c:110`), max by power method; start vectors from host RNG uploaded `:186-187` |
| rescale RA | `rescale_rational_approximation` `:194` | `RationalApprox/rationalapprox.c:145-168`, range widened by 0.95/1.05 |
| initial action | gauge `:203-208`, topo `:213`, momenta `:233`, fermions `phi^dag phi` `:241` | |
| heat bath chi = M^{+nf/(8 Nps)} phi | `inverter_multishift_wrapper` (`approx_fi`, `res_metro`) `:267`, `recombine_shifted_vec3_to_vec3` `:271` | |
| MD | `multistep_2MN_SOLOOPENACC` `:358` (double) or `..._f` `:337` (`SinglePrecMD`) | see 1.3 |
| final action | re-smear `:430`, new spectral range `:464`, `approx_li` inversion `:486-490`, gauge `:500-504`, topo `:507`, mom `:525`, ferm `Re(chi, r_li(M) chi)` `:531` | |
| Metropolis | `delta_S` `:538`, random number on rank 0 + `MPI_Bcast` on `devinfo.mpi_comm` `:557-559` | |
| reject | host copy of the backup + `acc update device(tconf_acc[0:8])` `:574-575` | full conf H2D on every rejection |

ΔH = (S_g + S_top + S_mom + S_f)_fin − (...)_in, with `action_in/fin` being
`+(β/3)(c0 ΣReTrP + c1 ΣReTrR)` and the sign handled in `:538` (so S_g = −action).

### 1.3 MD integrator: `OpenAcc/md_integrator.c`, `OpenAcc/md_parameters.c`

Two-level Sexton–Weingarten / Omelyan 2MN, λ = 0.1931833275037836
(`OpenAcc/md_parameters.c:25`). Step sizes (`OpenAcc/md_parameters.c:29-41`), with
ε = t/N_md, h = ε/(2 n_g), n_g = `GaugeSubSteps`:

```
deltas[0] = -ε λ            deltas[1] = -ε (1-2λ)        deltas[2] = -ε 2λ        (fermion/topo kicks)
deltas[3] = -h λ (β/3)      deltas[5] = -h (1-2λ)(β/3)   deltas[6] = -h 2λ (β/3)  (gauge kicks, β/3 folded in)
deltas[4] = +h/2                                                                    (link drift)
```

Outer level (`multistep_2MN_SOLOOPENACC`, `OpenAcc/md_integrator.c:502-739`):

```
P_F(λε) { G(ε/2) P_F((1-2λ)ε) G(ε/2) P_F(2λε) }^(N_md-1) G(ε/2) P_F((1-2λ)ε) G(ε/2) P_F(λε)
```

(`:536-561`, loop `:562-654`, tail `:660-737`). Each `P_F` is
`fermion_force_soloopenacc` (+ `calc_ipdot_topo` if `TopoAct`) followed by
`mom_sum_mult` (`:561,602,644,694,737`). So **2 N_md + 1 fermion forces per
trajectory** (each = one multishift solve per pseudofermion + outer products + smearing
chain rule).

Inner level `G(ε/2)` = `multistep_2MN_gauge` (`OpenAcc/md_integrator.c:347-377`):

```
P_G(λh) Q(h/2) P_G((1-2λ)h) Q(h/2) { P_G(2λh) Q(h/2) P_G((1-2λ)h) Q(h/2) }^(n_g-1) P_G(λh)
```

(`multistep_2MN_gauge_bloc`, `:256-345`: `calc_ipdot_gauge_soloopenacc` → `mom_sum_mult` →
`mom_exp_times_conf_soloopenacc` → `communicate_su3_borders(GAUGE_HALO)`).
2 n_g + 1 gauge forces per `G`, 2 N_md `G`s per trajectory. Note: the trailing
`P_G(λh)` of one `G` and the leading `P_G(λh)` of the next are not merged (they are
separated only by a momentum kick, so they commute): one gauge force per `G` could be
saved (derivation, not a code comment).

The async variant `multistep_2MN_gauge_async` (`:207-253`) double-buffers the conf
(`tconf_acc[0:8]` / `tconf_acc[8:16]`, allocated in `OpenAcc/alloc_vars.c:126-128`),
computes the d3-border slices first, starts `communicate_su3_borders_async`, then
does the bulk (`:59-204`).

Optional chronological tricks (`recycleInvsForce`, `extrapolateInvsForce`,
`:564-566,613-618`, `OpenAcc/fermion_force.c:228-243`) are flagged "not implemented –
keep 0" in `build/input.example`.

### 1.4 Momentum and link update

- `mom_sum_mult` (`OpenAcc/su3_utilities.c:241-266`) applies, per link,
  `thmat1_plus_tamat2_times_factor_into_thmat1` (`OpenAcc/su3_utilities.h:1383-1396`):
  **H ← H − i f F**, F = ipdot (traceless anti-Hermitian), f = `deltas[k]`.
- `mom_exp_times_conf_soloopenacc_loc` (`OpenAcc/su3_utilities.h:1434-1538`):
  builds QA = −i δ H (`:1446-1450`), `CH_exponential_antihermitian_nissalike`
  computes exp(−QA) = exp(iδH) (`OpenAcc/cayley_hamilton.h:243-246`, Cayley–Hamilton
  à la Morningstar–Peardon hep-lat/0311018 with the small-c1 Taylor branch at `:259-264`),
  then **U ← exp(iδH) U** (left multiplication, `:1489-1493`) followed by
  Gram–Schmidt re-unitarisation of rows 0,1 (`:1496-1535`); row 2 is never stored
  back.

Resulting updates, written out from the code (h = ε/(2n_g), λ_k ∈ {λ, 1−2λ, 2λ}):

```
drift   : U ← exp(i·(h/2)·H)·U
gauge   : H ← H + i·h·λ_k·(β/3)·TA(U·S)        S = c0·plaquette staples + c1·rectangle staples (§1.5)
fermion : H ← H − i·ε·λ_k·TA(U·Σ)    Σ = Σ' = Σ_flav e^{iθ}·O (no smearing; U·Σ' = Ũ·O)
                                      or Σ = dS/dU from the chain rule (§1.6)
```

with TA(X) = ½(X − X†) − ⅓Tr[½(X − X†)]·1 (`OpenAcc/su3_utilities.h:1028-1034`). Both kicks
are of the form H ← H − i·(step)·TA(U·∂S/∂U) up to the normalisation convention of ∂S/∂U;
use the concrete formulas above when matching another code.

### 1.5 Gauge force: `OpenAcc/ipdot_gauge.c`, `OpenAcc/plaquettes.c`, `OpenAcc/rectangles.c`

- `calc_ipdot_gauge_soloopenacc` dispatches on `GAUGE_ACTION`
  (`OpenAcc/ipdot_gauge.c:361-370`):
  - Wilson: staples (`calc_loc_staples_nnptrick_all`, `OpenAcc/plaquettes.c:83-193`),
    `conf_times_staples_ta_part` (`OpenAcc/su3_utilities.c:146-174`) → F_G = TA(U·S).
  - TLSM/DBW2 (`OpenAcc/ipdot_gauge.c:192-215`): plaquette staples plus three classes of
    1×2 staples (`calc_loc_improved_staples_type{A,B,C}_nnptrick_all`,
    `OpenAcc/rectangles.c:643,732,826`).
- Coefficients live inside the staple accumulators: plaquette staples are multiplied by
  `C_ZERO` (`OpenAcc/su3_utilities.h:622-656`), rectangle staples by `C_ONE`
  (`OpenAcc/rectangles.c:292-316,451-475,...`). β/3 is *not* in F_G; it is in
  `deltas[3,5,6]`.
- Staple convention: S is such that U·S is a sum of closed loops starting at x
  ("S = C†" in Morningstar–Peardon notation, `OpenAcc/hex_smearing.c:14-16`).
- PAR_TEMP: every loop is weighted by the product of the defect factors K of its links
  (`OpenAcc/su3_utilities.h:622-625`, `OpenAcc/plaquettes.c:58-62`), and the staple of
  link (x,μ) is multiplied by K_μ(x) (`add_defect_coeffs_to_staple`,
  `OpenAcc/su3_utilities.c:582-604`, called at `OpenAcc/ipdot_gauge.c:44-46,212-214`).

### 1.6 Fermion force: `OpenAcc/fermion_force.c:167-366`, `OpenAcc/fermion_force_utilities.c`

1. Smear: `fermion_smearing_wrapper(tconf_acc, tstout_conf_acc_arr)` (`:198`), V = last level.
2. For each flavour, for each pseudofermion: multishift solve
   X_i = (M[V] + b_i)^{-1} χ with `approx_md` (`:243-246`).
3. `ker_openacc_compute_fermion_force` (`OpenAcc/fermion_force_utilities.c:183-201`):
   for every shift i: s = X_i (even), h = D_oe s (odd), then
   `direct_product_of_fermions_into_auxmat` (`:30-93`):
   - even x: O[2μ+0](x) += a_i · h(x+μ̂) ⊗ s(x)†   (`:56-60`)
   - odd  x: O[2μ+1](x) += −a_i · s(x+μ̂) ⊗ h(x)†   (`:84-88`)
   (`vec1_directprod_conj_vec2_into_mat1`, `OpenAcc/fermion_force_utilities.h:15-42`:
   M += f·l r†).
   (O = phase-free outer product, per flavour, in `taux_conf_acc`.)
4. Phases: `multiply_backfield_times_force` (`:123-153`): Σ'_μ(x) += e^{iθ_μ(x)} O_μ(x),
   accumulated over flavours into `gl3_aux` (Σ' = dS_f/dV, a full 3×3 GL(3) matrix).
5. Chain rule through the smearing (Σ' → Σ = dS_f/dU):
   - stout: for each level from the outermost inwards
     `compute_sigma_from_sigma_prime_backinto_sigma_prime` (`:53-163`) = staples
     → Q_A → `compute_lambda` (`OpenAcc/stouting.c:516`) → `compute_sigma`
     (`OpenAcc/stouting.c:1175`), Morningstar–Peardon eq. (75); 4 halo exchanges per level
     (`:100-102,105-107,123-125,159-161`). Called at `:275-299`.
   - HEX: `hex_sigma_prime_to_sigma` (`OpenAcc/hex_smearing.c:852`), per step
     `hex_sigma_prime_to_sigma_step` (`OpenAcc/hex_smearing.c:800-851`): recomputes levels 1,2
     of the step, then backward through level 3 → 2 (3 decorations) → 1.
6. F_F = −TA(U·Σ) (`multiply_conf_times_force_and_take_ta_nophase`,
   `OpenAcc/fermion_force_utilities.c:95-121`, kernel `OpenAcc/fermion_force_utilities.h:106-150`,
   note the `-=`).

The overall normalisation (factor ½ of D, the factor 2 from Re, n_f/4 root) is carried by
the RA coefficients a_i and by these kernels; any replacement must be validated
element-wise against `ipdot_acc` (CLAUDE.md, "Forces").

### 1.7 Smearing

- Stout (`OpenAcc/stouting.c:27-102`): isotropic, plaquette staples in all 4 directions
  (`calc_loc_staples_nnptrick_all_onlyferms`, no PT factors, `OpenAcc/plaquettes.c:196`),
  Q_A = ρ·TA(U·S) (`RHO_times_mat1_times_mat2_into_tamat3`,
  `OpenAcc/su3_utilities.h:1097-1155`; it divides by `C_ZERO` because the staple kernel
  multiplies by it, `:1144`), V = exp(−Q_A)·U (`exp_minus_QA_times_conf`,
  `OpenAcc/stouting.c:136-169`). ρ = `StoutRho` (fermions, `gl_stout_rho`) or `TopoRho`.
  `STOUT_STEPS 2` is compile-time but the runtime value is `act_params.stout_steps`.
  All levels are kept: `tstout_conf_acc_arr[8*k]` = level k+1
  (`OpenAcc/stouting.c:47-60`), needed by the chain rule.
- HEX (Capitani–Dürr–Hoelbling, `OpenAcc/hex_smearing.h:12-32`): three nested stout
  sub-levels with ρ1,ρ2,ρ3 (`HexRho1..3`), double precision only
  (`OpenAcc/hex_smearing.h:32`), production "4HEX" = 4 steps, ρ = 0.22/0.15/0.12 with
  DBW2 (`build/input.example:7`).
- The topological action reuses `tstout_conf_acc_arr` with `TopoStoutSteps`/`TopoRho`
  (`OpenAcc/topological_action.c:92-108`), which overwrites the fermion smeared links, so
  `update_versatile.c:218-226,511-517` re-smears afterwards. `compute_topo_action` also does
  `acc update self(tstout_conf_acc_arr[0:8])` and allocates/frees device buffers on each call
  (`OpenAcc/topological_action.c:104,117-129`).

### 1.8 Multishift inverter

- `inverter_multishift_wrapper` (`OpenAcc/inverter_wrappers.c:45-115`):
  - default: double-precision CG-M `multishift_invert`
    (`OpenAcc/inverter_multishift_full.c:23-252`);
  - `singlePInvAccelMultiInv`: single-precision CG-M to
    max(8e-7·sqrt(sizeh), res) (`:58-75`), then one single-shift refinement per shift
    via `inverter_wrapper` (`:79-96`) → `inverter_mixed_precision`
    (`OpenAcc/inverter_mixedp.c:41-181`, defect-correction CG with "magic touch"
    restart when |r|² < `mixedPrecisionDelta`·max|r|², `:112-134`) or double CG
    `ker_invert_openacc` (`OpenAcc/inverter_full.c`).
- Stopping rule of CG-M: per shift, sqrt(|r|²ζ_i²/|b|²) < res·0.95, i.e. **relative
  residual norm (not squared)** (`OpenAcc/inverter_multishift_full.c:162-170`). The
  final "true residual" check only requires |b − (M+b_i)x_i|²/|b|² ≤ 1
  (`:212-224`), i.e. it only catches divergence. `res` = `residue_metro` for heat bath and
  accept/reject (`CONVERGENCE_CRITICAL`, abort on failure, `OpenAcc/inverter_wrappers.c:24-39`)
  and `residue_md` in the MD (`CONVERGENCE_NONCRITICAL`).
- `recombine_shifted_vec3_to_vec3`: out = a0·in + Σ a_i X_i
  (`OpenAcc/inverter_multishift_full.c:254-282`).
- Single precision: every `sp_*` file is generated from its double version by
  `double_to_single_transformer.py` (types d_complex→f_complex, functions and globals
  get `_f`, constants become float; list of files `:58-...`), listed in `Makefile.am:4-33`.

### 1.9 Dirac operator `Deo`/`Doe`: `OpenAcc/fermion_matrix.c`

See [Section 4](#4-the-fermion-matrix) for the formula. Implementation: one kernel per
parity (`acc_Deo_unsafe` `:47-99`, `acc_Doe_unsafe` `:101-157`), loops over local d3
only (`:55`), 3rd row of U reconstructed in-register (`OpenAcc/matvecmul.h:115-118,161-164`),
phases from `double_soa` angles with `cos/sin` evaluated per link
(`OpenAcc/matvecmul.h:95-96,138-140`). With `NRANKS_D3 > 1`: sync version = kernel then
`communicate_fermion_borders(out)` (`:190-206`); async version (`AsyncFermionComms`,
needs `USE_MPI_CUDA_AWARE`) = d3 boundary slabs (`acc_Deo_d3p/d3m`, queues 2,3) then bulk
(queue 1) overlapped with `MPI_Isend/Irecv` (`:164-189`).

### 1.10 Rational approximations and pseudofermions

`Include/fermion_parameters.c:62-146`. For a flavour with degeneracy n_f and N_ps
pseudofermions:

- `approx_fi`: x^{+n_f/(8 N_ps)}, `approx_md` and `approx_li`: x^{−n_f/(4 N_ps)}
  (`:66-72`), on [m²/λ_max^expected, 1] (`:74-80`), tolerance derived from
  `residue_metro`/`residue_md` (`:82-94`), Remez with GMP precision 100 (`:96-98`), read from
  file or generated (`:120-135`; `saved_approxs/`).
- r(x) = a0 + Σ_i a_i/(x + b_i); rescaling to [min·0.95, max·1.05]:
  a0 → a0·max^p, a_i → a_i·max^{p+1}, b_i → b_i·max
  (`RationalApprox/rationalapprox.c:145-168`).
- S_f = Σ_k φ_k† M^{−n_f/(4N_ps)} φ_k. Heat bath: φ ~ e^{−|φ|²} (each complex component
  with ⟨|c|²⟩ = 1, `OpenAcc/random_assignement.c:44-65`), χ = r_fi(M) φ.

### 1.11 Other physics paths

- Topological (multicanonical) action: `compute_topo_action`
  (`OpenAcc/topological_action.c:92-143`), potential from a file
  (`load_topo`, `:17`); force `calc_ipdot_topo` (`OpenAcc/topological_force.c:333`)
  with stout chain rule (`TOPO_MACRO`, i.e. at the outer level,
  `OpenAcc/md_integrator.c:49,547-559`).
- Parallel tempering (`OpenAcc/HPT_utilities.c`): replicas differ only in the defect
  coupling c(r) on a set of links; swaps exchange labels / K coefficients (`init_k`,
  `:31`, `:756-978`), not configurations; swap action via
  `calc_S_Wilson_defect`/`calc_S_Symanzik_defect` (`:392,495`); dS/dc Fisher metric
  (`measure_defect_action_derivatives`, `:1036`). K is a per-link `double_soa` stored *inside*
  `su3_soa` (`OpenAcc/struct_c_def.h:39-41`).
- Measurements (`Meas/`): gauge (plaquette, Polyakov, topological charge
  `Meas/gauge_meas.c:161`), cooling (`OpenAcc/cooling.c:172`), stout-smeared Q
  (`OpenAcc/main.c:411-412`), fermionic (`Meas/ferm_meas.c:135`, noisy estimators via
  even-odd inversion `eo_inversion` `:51-75`, μ-derivatives `dM_dmu_eo[tmap]` `:326-329`,
  magnetic `acc_Deo_wf` `:346-349`).
- Gradient flow (`OpenAcc/gradient_flow.c`): Wilson flow only (plaquette staples,
  rescaled by 1/C_ZERO, `:292-313`), Lüscher RK3 (`gradflow_wilson_RKstep`, `:322-343`),
  adaptive variant `:345-430`.
- Fermion flow (`OpenAcc/fermion_flow.c`, `OpenAcc/fermion_flow.h:4-19`): staggered field
  flowed with the two-link covariant Laplacian
  Δ₂χ(x) = ¼ Σ_{μ,±} Ũ Ũ χ(x ± 2μ̂) − 2χ(x) (`fermflow_laplacian2`, `:195-218`,
  Ũ = phase·U), RK3 coupled to the Wilson flow (`:220-252`), contractions with `acc_Deo/Doe`
  (`:254-270`).

---------------------------------------------------------------------------------------

## 2. Data layouts

### 2.1 Site indexing (`OpenAcc/geometry.h`, `Mpi/geometry_multidev.h`)

- `snum_acc(d0,d1,d2,d3) = (d0 + nd0·(d1 + nd1·(d2 + nd2·d3))) / 2` (integer division,
  `Mpi/geometry_multidev.h:217-229`). A site and its +d0 neighbour of the other parity
  share the same half index. For each parity the half index runs over
  `sizeh = nd0·nd1·nd2·nd3/2` (`OpenAcc/geometry.h:123`, LNH volume, halos included).
- Within one parity block this is **exactly the lexicographic-over-2 checkerboard index**
  (d0 fastest) used by QUDA/QDP/MILC host orders (derivation; requires nd0 even).
- Neighbour tables `nnp_openacc/nnm_openacc[sizeh][4][2]` (`OpenAcc/geometry.h:154-155`,
  built in `OpenAcc/geometry.c:347-433`; −1 across a rank border in a parallelised dir).
- Parity: `p = (d0+d1+d2+d3)%2` in LNH coordinates. With `D3_HALO = 2` (TLSM/DBW2) this
  equals the local and the global parity (LOC_N3 even). With Wilson and `NRANKS_D3 > 1`
  (`D3_HALO = 1`) the conf reader flips it explicitly (`OpenAcc/io.c:594-597`); see §10.

### 2.2 Field types (`OpenAcc/struct_c_def.h`)

All fields are structures of arrays over the `sizeh` half-sites of one parity:

- `vec3_soa` = {c0,c1,c2}[sizeh] of `double complex` (`:16-20`): **one parity** of a colour
  vector; which parity is implied by context (Deo writes even sites, Doe odd).
- `su3_soa` = {r0,r1,r2} rows, each a `vec3_soa` (`:35-42`), i.e. `u[k].rR.cC[idxh] = U_RC`.
  Under `PAR_TEMP` it also contains `double_soa K` (`:39-41`), so the struct size differs.
  **Only rows r0,r1 are meaningful for SU(3) link fields**: every consumer rebuilds
  r2 = conj(r0 × r1) (`OpenAcc/matvecmul.h:33-36`, `OpenAcc/su3_utilities.h:128-131`),
  updates write only r0,r1 (`OpenAcc/su3_utilities.h:1530-1535`), halo exchange sends only
  r0,r1 (`Mpi/communications.c:307-318`). The same type is used with all 9 entries for
  GL(3) fields (staples, Σ, force accumulators; `communicate_gl3_borders`,
  `Mpi/communications.c:334-352`). So links are effectively "reconstruct-12 in memory,
  18 allocated". Because r2 = conj(r0×r1) forces det = +1, **links can never carry
  phases** (a −1 or e^{iθ} would be lost in r2) — this is why the phases live in a
  separate array (§3).
- `thmat_soa` (momenta, `:52-58`): traceless **Hermitian** H: c01,c02,c12 (complex upper
  triangle), rc00, rc11 real; H22 = −rc00−rc11.
- `tamat_soa` (forces "ipdot", Q_A, `:45-51`): traceless **anti-Hermitian** A:
  c01,c02,c12 (complex upper triangle), ic00 = Im A00, ic11 = Im A11.
- `dcomplex_soa`, `double_soa` (`:21-27`): one complex/real per half-site (reductions,
  phases, PT K).
- `global_*` (`:61-92`): whole-lattice host buffers for I/O.

Conf-like arrays have 8 entries: **`conf[2μ + p]` = links in logical direction μ on the
sites of parity p** (`Mpi/geometry_multidev.h:284-296`, e.g. `OpenAcc/plaquettes.c:35-40`).
Momenta `momenta[8]`, forces `ipdot_acc[8]`, phases `phases[8]` (per flavour) use the
same indexing.

### 2.3 Momentum convention

- H_μ(x) = Σ_a c_a λ_a with c_a ~ N(0, ½) (Box–Muller with radius sqrt(−ln u),
  `OpenAcc/random_assignement.c:44-56,173-177`; c1..c8 → c01 = c0 − i c1, ...).
- Kinetic term Σ ½Tr H² = Σ (c01..c12 moduli² + rc00² + rc11² + rc00·rc11)
  (`half_tr_thmat_squared`, `OpenAcc/su3_utilities.h:1295-1307`; summed in
  `calc_momenta_action`, `OpenAcc/su3_measurements.c:138-165`).
- Drift U ← exp(iδH)U, kick H ← H − i f F (§1.4).

### 2.4 Logical ↔ physical directions

`geom_par.{x,y,z,t}map` (input file `Geometry` section, defaults 0,1,2,3,
`Include/setting_file_parser.c:729-745`): physical direction → logical index;
`xyztmap[phys] = logical`, `d0123map[logical] = phys` (`OpenAcc/geometry.c:460-464`).
**Production uses tmap = 0, xmap = 1, ymap = 2, zmap = 3**
(`/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs/baseline_24c24/ref/input:159-162`, outside the repo): time is the fastest memory index d0 and the
parallelised direction d3 is physical z. Only logical d3 can be split
(`Include/setting_file_parser.c:735`).

### 2.5 Halos and the 1-D decomposition

- Compile-time local sizes `LOC_N0..3` and `NRANKS_D3` (`-D`, `Mpi/geometry_multidev.h:17-26`);
  `NRANKS_D0..2` are hard-wired to 1 (`:23-25`).
- Halo width along d3: `HALO_WIDTH` = 2 for TLSM/DBW2 (rectangles), 1 for Wilson
  (`Mpi/geometry_multidev.h:6-10`); `FERMION_HALO = 1` (`:11`). Halos only exist along d3
  (`D3_HALO`, `:59-66`); `LNH_N3 = LOC_N3 + 2·D3_HALO` (`:81`).
- Memory along d3: slices `[0,D3_HALO)` left halo, `[D3_HALO, D3_HALO+LOC_N3)` local,
  then right halo. Exchange (`sendrecv_vec3soa_borders_1Dcut`, `Mpi/communications.c:34-105`):
  slab of `thickness` slices = `LNH_N0H·LNH_N1·LNH_N2·thickness` half-sites, sent from
  offset `HALO_WIDTH` slices to rank L and received at `sizeh − offset` from rank R, then the
  reverse. Fermion vectors are allocated with the full gauge halo but only 1 slice is
  exchanged (`Mpi/communications.c:158-169`); linear algebra loops run over local + fermion
  halo (`OpenAcc/fermionic_utilities.c:267`).
- Without `USE_MPI_CUDA_AWARE`, each slab goes through `acc update host/device`
  (`Mpi/communications.c:72-99`).

### 2.6 What lives on the device, and host↔device traffic

Device-resident for the whole run (`acc enter data create`, `OpenAcc/alloc_vars.c:101-303`):
conf (8 or 16), backup, momenta, ipdot, aux confs, stout/HEX levels
(`gstout_conf_acc_arr[8·steps]`), Λ/Q_A work arrays, pseudofermions φ/χ, shift vectors,
CG work vectors, phases `u1_back_phases[8·N_flav]`, reduction buffers.
Per-trajectory transfers:

- H2D: momenta (`update_versatile.c:114`), φ (`:143`), power-method start vectors (`:186-187,461-462`),
  RA coefficients (`:197,287,470`), conf on rejection (`:575`).
- D2H: conf after each trajectory (`main.c:629`); in PT also `:309,316,323`; smeared links in
  `compute_topo_action` (`OpenAcc/topological_action.c:104`).
- Halos via host when MPI is not CUDA-aware (§2.5).
- RNG is host-only and sequential over sites (`OpenAcc/random_assignement.c:155-178`).

---------------------------------------------------------------------------------------

## 3. Staggered phases, boundary conditions, U(1) fields, imaginary μ

All of them are a single per-link angle θ_μ(x) in `ferm_param.phases[2μ+p].d[idxh]`
(`Include/fermion_parameters.h:20`, "this incorporates staggered phases, external u(1) fields
and imaginary chemical potential"), computed on the host once per flavour
(`init_all_u1_phases`, `Include/fermion_parameters.c:216-272`; `calc_u1_phases`,
`OpenAcc/backfield.c:180-187`) and **applied inside the kernels**, never stored in the
links:

- in units of 2π first (`calc_u1_phases_unb_no2pi`, `OpenAcc/backfield.c:20-160`), then
  reduced to [−½,½] (`:163-170`) and multiplied by 2π (`:172-177`).
- Kogut–Susskind phases in **physical, global** coordinates (`OpenAcc/backfield.h:27-41`):
  η_x = 1, η_y = (−1)^x, η_z = (−1)^{x+y}, η_t = (−1)^{x+y+z}; η = −1 adds ½ (π)
  (`OpenAcc/backfield.c:109,125,139,150`). This is the MILC convention (to be checked
  against QUDA in QUDA_NOTES.md).
- Antiperiodic time BC: +½ on the t-links with t = N_t − 1 (`OpenAcc/backfield.c:152`),
  i.e. on the links that cross the boundary. Spatial BC periodic.
- Imaginary chemical potential: +½·`ImChemPot`/N_t on every t-link (`:33,151`), i.e.
  link phase e^{iπ μ̃/N_t} (so θ = μ_I/T = π·μ̃, derived).
- Background EM field: Landau-like gauge with quanta `bx..ez` and `Charge`, including the
  boundary twists (`:100-147`); the x-link angle is multiplied by `ferm_charge` (`:108`).
- Kernel use: forward hop multiplies by e^{iθ_μ(x)}, backward hop by
  e^{−iθ_μ(x−μ̂)} (`mat_vec_mul_arg`/`conjmat_vec_mul_arg`, `OpenAcc/matvecmul.h:88-172`).
  The same angles weight the force (`multiply_backfield_times_force`,
  `OpenAcc/fermion_force_utilities.c:123-153`), the fermion flow (`OpenAcc/fermion_flow.h:11-13`)
  and the measurements.
- The phases are a per-flavour field (8·sizeh doubles); with Charge = 0 and μ̃ = 0 the
  links times phases are SU(3) up to a sign (η and BC are ±1). Any nonzero
  charge/μ̃ makes the effective link e^{iθ}U ∈ U(3), not SU(3).
- `PHASE_MAT_VEC_MULT`/`BACKFIELD`/`IMCHEMPOT` macros (`Include/common_defines.h:4-15`) are
  vestigial: the `_arg` kernels are always used.

---------------------------------------------------------------------------------------

## 4. The fermion matrix

From `OpenAcc/fermion_matrix.c:47-157,723-746` and `OpenAcc/fermionic_utilities.c:261-272`.
For x even (resp. odd), with Ũ_μ(x) = e^{iθ_μ(x)} V_μ(x):

```
(D_eo ψ)(x) = 1/2 Σ_μ [ Ũ_μ(x) ψ(x+μ̂) − Ũ_μ(x−μ̂)† ψ(x−μ̂) ]      (x even, ψ odd)
(D_oe ψ)(x) = same formula                                          (x odd,  ψ even)
```

(`out = 0.5·aux`, `:94-96,152-154`; links `u[2μ+p]` at the site, `u[2μ+!p]` at x−μ̂.)
D = D_eo + D_oe is anti-Hermitian, so the staggered operator is M_KS = m + D, and the
matrix OpenStaPLE inverts, on even sites only, is

```
M = m² − D_eo D_oe   = (M_KS† M_KS)_ee                         fermion_matrix_multiplication  :723-733
M + σ                (shift σ = b_i, added to m²)             fermion_matrix_multiplication_shifted :735-746
```

(`combine_in1xferm_mass_minus_in2`: out = m²·in − D_eo D_oe in, `OpenAcc/fermionic_utilities.c:261-272`.)
All solves are on even sites; odd-site quantities are reconstructed with D_oe
(force, `eo_inversion` in measurements).

---------------------------------------------------------------------------------------

## 5. Gauge action conventions

`Include/common_defines.h:36-102`, `OpenAcc/update_versatile.c:203-208`:

```
S_g = −(β/3) Σ_x [ c0 Σ_{μ<ν} ReTr P_μν(x) + c1 Σ_{μ≠ν} ReTr R_μν(x) ]      (constant dropped)
```

- `calc_plaquette_soloopenacc` = Σ_x Σ_{μ<ν} ReTr P (full trace, not /3,
  `OpenAcc/su3_measurements.c:191-212`, `OpenAcc/plaquettes.c:14-80`).
- `calc_rettangolo_soloopenacc` = Σ over 2×1 and 1×2 rectangles in each plane μ<ν, i.e.
  all 12 orientations once (`OpenAcc/rectangles.c:1890-1910`).
- Wilson: c0 = 1, c1 = 0; TLSM: c0 = 5/3, c1 = −1/12; DBW2: c1 = −1.4088, c0 = 1 − 8c1
  (`Include/common_defines.h:77-102`). β = 6/g² in the usual normalisation
  (S_W = β Σ (1 − ReTrP/3)).
- `GAUGE_ACTION` 0/1 and `ACTION_TYPE` are compile-time (`Include/common_defines.h:41-56`).
- Force: plaquette staples weighted c0, three classes of rectangle staples weighted c1
  (§1.5); β/3 enters through the MD step sizes (`OpenAcc/md_parameters.c:35-41`).
- PAR_TEMP: per-loop product of K factors (§1.5).

---------------------------------------------------------------------------------------

## 6. MPI decomposition and communications (`src/Mpi/`)

- 1-D "salamino" along logical d3, ring neighbours `myrank_L = (r−1) mod n`,
  `myrank_R = (r+1) mod n` (`Mpi/multidev.c:60-61`); `nranks` must equal `NRANKS_D3`
  (`:41-44`).
- PAR_TEMP: `MPI_COMM_WORLD` is split by `replica_idx = myrank_world / NRANKS_D3` into
  `devinfo.mpi_comm` (`Mpi/multidev.c:28-38`); every collective of a replica uses
  `devinfo.mpi_comm`, swaps use `MPI_COMM_WORLD` (`OpenAcc/HPT_utilities.c:724-734`).
- Blocking halo exchange: `MPI_Sendrecv` per colour component (`Mpi/communications.c:34-105`),
  for su3 only rows 0,1 (`:307-318`), gl3 all rows (`:334-352`), thmat/tamat
  (`:359-465,566-670`).
- Async: `MPI_Isend/Irecv` on device pointers (`host_data use_device`), 96 requests for a
  conf (`Mpi/communications.c:273-300`), overlapping the bulk kernels (§1.3, §1.9). Switches:
  `AsyncFermionComms`, `AsyncGaugeComms` (input), both 1 in production.
- Reductions: `MPI_Allreduce` on `devinfo.mpi_comm` after each local reduction
  (e.g. `OpenAcc/su3_measurements.c:206-208`). Local reductions sum over the local slab
  `[(LNH_SIZEH−LOC_SIZEH)/2, (LNH_SIZEH+LOC_SIZEH)/2)` ("only good for 1D cut",
  `OpenAcc/plaquettes.c:72-78`).
- Conf scatter/gather for I/O: `send_lnh_subconf_to_rank` etc. (`Mpi/communications.c:788-950`).

---------------------------------------------------------------------------------------

## 7. Cost structure per trajectory (counting from the code)

- fermion forces: (2N_md + 1) × N_ps,tot multishift solves on V (+ smearing + chain rule
  per force evaluation, independent of N_ps);
- heat bath + accept: 2 × N_ps,tot multishift solves at `residue_metro`, + 2 power methods per
  flavour;
- gauge forces: 2N_md × (2n_g + 1);
- link exponentiations: 2N_md × 2n_g;
- smearing: (2N_md + 1) + 3 forward smearings (and one more per topo action evaluation).

---------------------------------------------------------------------------------------

## 8. Open questions for the port

1. Parity convention for Wilson + `NRANKS_D3 > 1` (D3_HALO = 1): kernels use LNH parity,
   `OpenAcc/io.c:594-597` flips parity on read, `Mpi/communications.c:820` uses
   "parity w.r.t. local origin", `OpenAcc/backfield.c:91` uses global parity. Which one is
   the stored parity of `conf[2μ+p]` in that configuration? (Irrelevant for TLSM/DBW2.)
2. The `giustoono` variable used at `OpenAcc/inverter_mixedp.c:177` is declared inside
   `#if DEBUG_MODE || DEBUG_INVERTER_FULL_OPENACC` (`:160`), which is always on because
   `OpenAcc/inverter_full.h:17` defines it. Is the mixed-precision single-shift solver
   ever used in production (`useMixedPrecision`)?
3. Is `SinglePrecMD = 1` used in any production run? (The QUDA port can drop the generated
   `sp_*` MD path only if not.)
