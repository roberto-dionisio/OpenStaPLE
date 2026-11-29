# Phase 4 design: runtime lattice geometry and 4-D domain decomposition

Status: design only, nothing implemented. Base: `quda-port` 7e73fb0 (QUDA multishift merged with
device staging), Phase 3a (gauge MD on QUDA) WIP on `wip/quda-solver` (ec26274). References are
`file:line` relative to `src/` unless they start with a top-level directory of the repo
(`configure.ac`, `build/`, `docs/`). Counts are over tracked sources only (`git ls-files`, 174
files); the generated `OpenAcc/sp_*` files (git-ignored, `src/.gitignore`) roughly double them.

## 0. Summary

- Today the geometry is compile-time everywhere: field types are fixed-size structs
  (`OpenAcc/struct_c_def.h:16-92`), there are 124 `d3` loop nests in 23 files, and 332 preprocessor
  branches on `NRANKS_D3`/`MULTIDEVICE`/`PAR_TEMP`. Making it runtime inside the OpenACC code is a
  large, low-risk-per-step but long job (≈ 12-18 agent-days).
- After Phases 2+3 the OSP kernels still on the hot path cost ≈ 16-18 % of a trajectory
  (fermion force without solves, power method, actions, measurements; §2.1). They are the only
  obstacle to 4-D decomposition: QUDA already runs on any grid.
- Recommended route (needs the user's go-ahead, §3): do **not** generalise OSP's 1-D OpenACC halo
  machinery to 4-D. Port the remaining hot-path kernels to custom CUDA on QUDA's extended
  (halo-padded, 4-D) gauge fields, with runtime geometry from day one; keep the OpenACC code as the
  1-D reference until the port is validated, then remove it (Phase 5). Runtime geometry for the
  rest (I/O, RNG, measurements, PT) is then a much smaller job.
- 4-D only pays for lattices that do not fit a 1-D split with LOC_N3 ≥ 8 (or ≥ ~12 for
  efficiency). For the 24^4 production point independent 1-GPU streams are best
  (PROGRESS.md task 0.6). The user must say which lattice sizes/GPU counts matter (§3).

---------------------------------------------------------------------------------------

## 1. Runtime geometry: inventory

### 1.1 Where the geometry comes from

`configure.ac:60-104` reads `geom_defines.txt` (template `build/geom_defines.txt.example`):
`ACTION_TYPE`, `NREPLICAS`, `LOC_N0..3`, `NRANKS_D3`, and the OpenACC schedule constants
`DEODOETILE0-2`, `DEODOEGANG3`, `IMPSTAPTILE0-2`, `IMPSTAPGANG3`, `STAPTILE0-2`, `STAPGANG3`,
`SIGMATILE0-2`, `SIGMAGANG3`; all become `AC_DEFINE_UNQUOTED` (`configure.ac:139-161`).
`NRANKS_D0..2` are hard-wired to 1 (`Mpi/geometry_multidev.h:23-25`); halos, LNH sizes, global
sizes and `MULTIDEVICE` are derived macros (`Mpi/geometry_multidev.h:6-200`,
`OpenAcc/geometry.h` `sizeh` etc.). The input file only *checks* the lattice size against them
(`OpenAcc/geometry.c` `set_geom_glv`, `Include/setting_file_parser.c:729-745`).

### 1.2 Macro uses (tracked sources, words, `grep -w`)

| macro family | uses | files | role |
|---|---|---|---|
| `nd0..nd3`, `nd0h..` (= LNH dims) | 638 | 28 | loop bounds, neighbour wrap, `snum_acc` |
| `D0_HALO..D3_HALO` | 224 | 31 | loop offsets (`for(d3=D3_HALO;...)`) |
| `NRANKS_D3` | 158 | 42 | `#if NRANKS_D3 > 1` comm branches, rank math |
| `MULTIDEVICE` | 155 | 45 | MPI on/off |
| `sizeh` | 130 | 21 | array sizes, flat loops |
| `LNH_SIZEH`, `LNH_VOL*`, `LNH_N*`, `LNH_N*H` | 78 + 32 + 59 + 28 | 9/7/3/2 | slab offsets, comm sizes |
| `*TILE0-2`, `*GANG3` | 91 + 66 | 14 | OpenACC `tile(...)`/`gang(...)` clauses (138 `tile(` in `OpenAcc/*.c`) |
| `PAR_TEMP` / `NREPLICAS` | 78 / 45 | 17 / 7 | PT code, `K` field in `su3_soa` |
| `GL_*` (global sizes) | 48 + 60 + 7 | 6/10/1 | I/O buffers, rank origin |
| `LOC_N*`, `LOC_SIZEH`, `LOC_VOL*` | 131 + 33 + 14 | ≤14 | origins, reductions, RNG index |
| `HALO_WIDTH`, `GAUGE_HALO`, `FERMION_HALO`, `D3_FERMION_HALO` | 30 + 45 + 9 + 17 | ≤15 | comm thickness, vector loop ranges |

Structural counts: 124 loop nests start with a `d3` loop (23 files) and almost all have the form
`for(d3=D3_HALO; d3<nd3-D3_HALO; ...) for(d2=0; d2<nd2; ...) ...` — halos assumed in d3 only.
35 flat loops/offsets use the 1-D slab idiom (`(LNH_SIZEH-LOC_SIZEH)/2`,
`LNH_VOL3/2*(D3_HALO-D3_FERMION_HALO)`, e.g. `OpenAcc/fermionic_utilities.c:267`, reductions
marked "only good for 1D cut" `OpenAcc/plaquettes.c:72`, `OpenAcc/rectangles.c:77,153`).
332 preprocessor branches on `NRANKS_D3|MULTIDEVICE|PAR_TEMP`.

### 1.3 Statically sized objects (must become dynamic)

- All field types: `vec3_soa`, `dcomplex_soa`, `double_soa`, `su3_soa` (+ `K` under `PAR_TEMP`),
  `tamat_soa`, `thmat_soa` are structs of `[sizeh]` arrays (`OpenAcc/struct_c_def.h:16-58`);
  `global_*` of `[GL_SIZEH]` arrays (`:61-92`). 153 `sizeof(<field type>)` in 23 files (allocation,
  I/O), 237 OpenACC data clauses with array sections of these types.
- Neighbour tables `int nnp_openacc[sizeh][4][2]`, `nnm_openacc` (`OpenAcc/geometry.h:59-60`),
  copied with `acc enter data copyin` (`OpenAcc/main.c:1190`), and a local copy in `tools/fftest.c:260`.
- PT: `double S_val[NREPLICAS]`, `S_arr_prev/next`, `swap_labs_accepted`, `S_0/S_p/S_m`
  (`OpenAcc/HPT_utilities.c:368,721-722,789,1059`).
- Rank/geometry helpers as `static inline` with macro constants: `snum_acc`
  (`Mpi/geometry_multidev.h:219`), `xyzt_rank`, `rank_from_0123_rank` (`:299-317`), the
  `lnh_to_gl_snum` family.
- 1-D assumptions outside loops: ring neighbours `myrank_L/R` (`Mpi/multidev.c:60-61`), GPU binding
  `myrank % proc_per_node` (`:62`), "salamino" checks in every comm routine
  (`Mpi/communications.c:40,113,207`), global RNG index `glt1D` (`OpenAcc/random_assignement.c:80,163`),
  QUDA grid `{1,1,1,NRANKS_D3}` and `LOC_N*` in `src/Quda/quda_interface.c:159-160,221`, parity
  shift `OSPQ_QPAR(p)` and halo offset `OSPQ_HOFF` (`src/Quda/quda_interface.c:40-44`).
- Compile-time physics switches that are *not* geometry but share the mechanism: `ACTION_TYPE`
  (`Include/common_defines.h:36-102`, sets `HALO_WIDTH`), `STOUT_FERMIONS`/`STOUT_TOPO`.

### 1.4 What must be dynamic, and what may stay compile-time

Must: local dims, halo widths per dimension, ranks per dimension, all derived sizes, field
allocation, neighbour tables, rank origin/neighbour maps, QUDA dims.
May stay compile-time: OpenACC `tile()` sizes — the OpenACC spec requires constant tile sizes
(or `*`); with runtime bounds the current values stay valid if every local dim is a multiple of
them, otherwise use `tile(*,*,*)` (performance to be measured). `gang(N)` can take a runtime value.
`ACTION_TYPE` can stay compile-time (cheap to make runtime later). `PAR_TEMP`: see §3.

### 1.5 Migration order (each step bit-identical on the regression suite)

Gate for every step G-bit: `tests/regression` bitwise vs the previous commit (1-traj DP/SP,
multishift, Deo/Doe, 1 and 2 ranks) in every geometry of the build matrix (`build_*`), plus
`tests/reference` (`quda_ref_check`) and a 24^4 timing within 2 %.

| step | content | bit-identical because | effort | main risk |
|---|---|---|---|---|
| R0 | Build matrix script producing all geometries + regression in one job | no code change | 0.5 d | — |
| R1 | `geom_t` struct (host + `acc declare`/device copy) holding loc/lnh/halo/nranks/sizeh/vol3; macros `nd0`, `sizeh`, `D3_HALO`, `LNH_*`, `LOC_*` redefined as reads of it **behind `-DOSP_RUNTIME_GEOM`**; default build unchanged | integer index arithmetic identical; only loop bounds become variables | 2-3 d | nvc schedule changes → speed; `tile()` constants (§1.4); `#if` on macros must be converted first (R2) |
| R2 | Replace the 332 `#if NRANKS_D3 > 1`/`MULTIDEVICE` branches by runtime `if (geom.nranks[3] > 1)`; MPI always linked | same code paths taken | 2-3 d | dead branches start compiling (latent bugs, e.g. Wilson parity flip `OpenAcc/io.c:594-597`) |
| R3 | Field types → structs of pointers into one aligned slab (`u[dir].r0.c0[idx]` syntax unchanged), allocation + OpenACC attach (`enter data` + `attach`, or `-gpu=deepcopy`); `nnp/nnm`, `global_*`, `NREPLICAS` arrays heap-allocated | same data, same arithmetic | 3-5 d | **highest**: nvc deep-copy/attach behaviour (two nvc miscompiles already found, PROGRESS 0.3); lost aliasing info → slower kernels; every `sizeof(<field>)` (153) must be audited |
| R4 | `configure.ac`/`geom_defines.txt` stop defining `LOC_N*`/`NRANKS_D3`; geometry from the input file (`nx..nt`, new `nranks0..3`, halo derived from the action); `-DOSP_RUNTIME_GEOM` becomes default; QUDA interface reads `geom_t` | same values at run time | 1-2 d | input-file compatibility (add keys, keep old ones) |
| R5 | Delete compile-time paths, single binary per action type | — | 1 d | — |

Total R0-R5 ≈ 10-15 agent-days for the OpenACC code as it is. If §2's recommendation is taken,
R1-R3 shrink to the files that survive Phase 5 (I/O, RNG, init, measurements, PT): ≈ 5-7 d.

---------------------------------------------------------------------------------------

## 2. 4-D domain decomposition

### 2.1 OSP kernels left on the hot path after Phases 2 and 3a

Costs from the Phase 2.2 profile, 24^4, s/traj, 1 GPU / 4 GPU (`docs/QUDA_SOLVER.md` §8 on
`wip/quda-solver`; total after 3a ≈ 27.6 / 14.2):

| kernel (code) | cost 1 / 4 GPU | halo it needs (derived from the code) |
|---|---|---|
| fermion smearing forward: stout (`OpenAcc/stouting.c:27-102`) / HEX (`OpenAcc/hex_smearing.c:748-798`) | 0.27 / 0.15 | depth 1 **with edge (diagonal) sites** (staples use x+μ̂−ν̂), re-exchanged after every level (`OpenAcc/stouting.c:39,54`); HEX: 3 sub-levels, 24 decorated fields each exchanged (`OpenAcc/hex_smearing.c:739-745,781`) |
| D_oe X_i for the force (`OpenAcc/fermion_force_utilities.c:196`, `acc_Doe`) + outer products + phases (`:30-93,123-153`) | 0.61 / 0.22 | fermion depth 1, forward neighbours only, no edges |
| stout chain rule (`compute_lambda`/`compute_sigma`, `OpenAcc/fermion_force.c:53-163`) / HEX chain rule (`OpenAcc/hex_smearing.c:800-866`) + TA (`OpenAcc/fermion_force_utilities.c:95-121`) | 1.29 / 0.65 | depth 1 with edges for U, Σ, Λ, Q_A; 4 exchanges per stout level (`OpenAcc/fermion_force.c:100-161`); TA local |
| power method (`OpenAcc/find_min_max.c:47,88`, OSP Deo/Doe) | part of 0.8 / 0.3 | fermion depth 1 |
| gauge action for ΔH: plaquettes + rectangles (`OpenAcc/update_versatile.c:203-208,499-504`) | part of 0.8 / 0.3 | depth 2 with edges (rectangles); 1-D slab reductions |
| topological action/force (`OpenAcc/topological_action.c:92`, `OpenAcc/topological_force.c:333`), only if `TopoAct 1` | — | depth 1 + edges per stout level (10 levels) |
| host RNG for momenta and pseudofermions (`OpenAcc/random_assignement.c:67-185`) + H2D | not profiled | none; global index `glt1D` is 1-D |
| measurements: plaquette, Polyakov (`Meas/polyakov.c`), topological charge (`Meas/gauge_meas.c:161`), cooling (`OpenAcc/cooling.c:172`), Wilson flow (`OpenAcc/gradient_flow.c:322`), fermionic (`Meas/ferm_meas.c:51-75`) | 1.45 / 1.2 | depth 1-2 with edges; Polyakov needs a line reduction along `tmap` |
| conf I/O via rank 0 (`Mpi/communications.c:788-950`, `global_su3_soa`) | in measurements row | none (gather/scatter); host memory of `global_*` on rank 0 |
| PT swaps/defect action (`OpenAcc/HPT_utilities.c`) | PT only | as gauge action |

Total non-QUDA ≈ 4.4 / 2.5 s (16 % / 18 %) — Amdahl limit for any multi-node scaling.

### 2.2 Options per kernel

(i) **Extend OSP's halo code to 4-D.** LNH layout with halos in all four dims (memory ×1.42 for
halo 1, ×1.85 for halo 2 at LOC 24^4), face pack/unpack kernels for d0..d2 (faces are not
contiguous in the `snum_acc` order, unlike d3 today `Mpi/communications.c:51-52`), edges by
exchanging dimensions in sequence including the halos of earlier ones, all 124 loop nests and 35
slab idioms rewritten to 4-D interiors, async overlap redesigned. Keeps OpenACC. Effort 15-25 d,
risk high (touches every kernel; OpenACC + nvc fragility), and it is mostly work Phase 5 would
delete.

(ii) **Custom CUDA on QUDA's extended fields.** QUDA builds halo-extended gauge fields with edges
for any 4-D grid (`createExtendedGauge`, used by its gauge force,
`lib/interface_quda.cpp:4157`; radius R ≥ 2 for rectangles) and exchanges them itself. Kernels:
stout forward (or QUDA's own `STOUTStep`, below), stout and HEX chain rules, outer product +
phases (QUDA's `computeStaggeredOprod` gives the phase-free outer product, internal C++ API,
`include/staggered_oprod.h`), TA, plaquette+rectangle action (`computeGaugeLoopTraceQuda`,
`quda.h:1464`). Uses QUDA internals through the existing C++ shim (`src/Quda/quda_shim.cpp` on
`wip/quda-solver`), so it is tied to the pinned QUDA commit. Runtime geometry for free, fields
stay resident in QUDA (removes the remaining staging). Effort: stout forward + chain rule 4-6 d,
HEX forward + chain rule 6-8 d, outer product/phases/TA/action 2-3 d, power method via
`MatQuda`/`dslashQuda` on device pointers 1 d.

(iii) **QUDA's own routines.** Stout forward: `STOUTStep` is Morningstar–Peardon like OSP
(`docs/QUDA_NOTES.md` §6; set `dir_ignore = 4`), but the public `performGaugeSmearQuda` keeps
only the last level in `gaugeSmeared`; the chain rule needs every level → call `STOUTStep`
through the shim. HEX: not in QUDA (HYP ≠ HEX). Measurements: `gaugeObservablesQuda`
(plaquette, clover Q, energy), `performWFlowQuda` (Wilson/Symanzik flow); Polyakov only along QUDA
dim 3 (`lib/interface_quda.cpp:5146`) while production has `tmap = 0` (`docs/ARCHITECTURE.md`
§2.4) → custom or a dimension permutation. Fermion flow must keep OSP's two-link operator (user
decision 2026-11-28) → custom.

Recommendation per kernel: (ii) for smearing chain rules, outer products, TA, actions, power
method; (iii) for stout forward and gauge measurements where conventions match (verify
element-wise); (i) only for what is not on the hot path and cheap to adapt: I/O (generalise the
rank-0 scatter `Mpi/communications.c:788-950` to 4-D origins, or MPI-IO), RNG (local loop, index
from global coordinates), Polyakov reduction (sub-communicator along `tmap`).

### 2.3 Rank mapping and dimension order

- OSP rank → coords: d0 fastest (`xyzt_rank`, `Mpi/geometry_multidev.h:299-310`);
  QUDA default: 4th index fastest (`lex_rank_from_coords`, `lib/interface_quda.cpp:367-376`). With
  the 1-D grid `{1,1,1,N}` they coincide (current code). For 4-D pass a `QudaCommsMap` callback
  (`quda.h:980,1015`) returning `rank_from_0123_rank(coords)` so that QUDA coords = OSP coords, and
  keep using `setMPICommHandleQuda(&devinfo.mpi_comm)` (PT replicas).
- Node locality: choose the grid so that the fastest-varying rank dimension stays inside a node
  (4 GPUs); GPU binding `myrank % proc_per_node` (`Mpi/multidev.c:62`) must use the node-local rank
  (`MPI_Comm_split_type`) instead.
- Dimension order: QUDA dims = OSP logical dims today. If Phase 3b (recon-13) permutes to
  physical order (t = QUDA dim 3), the grid and every OSP↔QUDA index map must be permuted
  consistently: `dims_quda[k] = nranks[xyztmap[k]]`, and the callback maps through the same
  permutation. Decide this once, before Stage 4.2.
- Parity: QUDA parity = local-coordinate parity; OSP uses LNH parity (`OSPQ_QPAR`,
  `src/Quda/quda_interface.c:43-44`). With halos in several dims the shift becomes
  `Σ_d halo[d] mod 2` — trivially 0 if all halos are even or if the CUDA kernels index QUDA fields
  directly.

### 2.4 Staged plan

| stage | content | gate | effort |
|---|---|---|---|
| 4.0 | Finish 3a/3b; thin links, momenta, smeared links resident in QUDA | Phase 3 gates (forces 1e-12, reversibility, ΔH scaling) | (Phase 3) |
| 4.1 | Custom CUDA (via shim) on QUDA fields, still 1-D grid: outer product + phases + TA, stout forward (QUDA STOUTStep) + chain rule, gauge action, power method | element-wise vs OpenACC on `tests/reference` (1r/2r): smeared links ≤ 1e-14, Σ and ipdot ≤ 1e-12 relative; 1-traj ΔH vs OSP ≤ 1e-8; reversibility; 1 vs 4 GPU | 8-12 d |
| 4.2 | HEX forward + chain rule in CUDA | `hex_smearing_test` numbers and the 4HEX reference force ≤ 1e-12 | 6-8 d |
| 4.3 | Runtime geometry for the surviving OSP host code (init, I/O, RNG, measurements) = R1-R4 restricted to those files | G-bit on the measurement outputs | 5-7 d |
| 4.4 | 4-D grid: `initCommsGridQuda` with callback, 4-D I/O/RNG/Polyakov, node-local GPU binding | same ensemble on grids 1×1×1×4, 1×1×2×2, 2×2×1×1, 2×2×2×2: plaquette/ΔH/forces equal to round-off (sums reorder → 1e-13 relative, not bitwise); I/O round trip bitwise | 3-5 d |
| 4.5 | Scaling study on target volumes (≤ 8 nodes per job, debug QOS) | BENCHMARKS.md entries; decision on production layouts | 1-2 d |

Total ≈ 25-35 agent-days after Phase 3, versus ≈ 30-40 d for option (i) + R0-R5, with (i)
leaving OpenACC code that Phase 5 removes anyway.

### 2.5 Risks

- QUDA internals (extended fields, `STOUTStep`, `computeStaggeredOprod`, field accessors) are not
  public API: a QUDA update can break the shim. Mitigation: pin `openstaple-pin`, wrap all internal
  use in `src/Quda/quda_shim.cpp`, keep a unit test per entry point.
- The OpenACC reference path stays 1-D: 4-D results can only be compared with 1-D runs of the
  same physics (gate 4.4), not kernel-by-kernel in 4-D.
- PT (out of scope for now) keeps 1-D and the OpenACC path until ported; the `K` defect factors
  are not expressible in QUDA's gauge force (`docs/QUDA_NOTES.md` §5.1).
- `SinglePrecMD` and the generated `sp_*` path double the runtime-geometry work if kept.
- Small local volumes: QUDA's 4-D halos on the 24^4 point (LOC 12^4 on 16 GPUs) are latency bound;
  4-D gains appear only for large lattices (measure in 4.5).

---------------------------------------------------------------------------------------

## 3. Decisions needed from the user

1. Target lattices and GPU counts for production with 4-D (e.g. 48^3×96 on 16-32 GPUs?). If all
   production fits 1-GPU or 1-node streams, Phase 4b can be deferred and only runtime geometry
   done.
2. Accept custom CUDA on QUDA internals (option ii) and the eventual removal of the OpenACC
   physics path (after validation), or require an OpenACC fallback to be kept?
3. `PAR_TEMP`: keep as a compile-time variant (K field inside `su3_soa`,
   `OpenAcc/struct_c_def.h:39-41`) or always allocate K (+~3 % link memory) so one binary serves
   both?
4. Drop `SinglePrecMD` and the `sp_*` generator (`double_to_single_transformer.py`)? QUDA's
   mixed precision replaces it for the solver.
5. Physical dimension order inside QUDA (needed for recon-13, Phase 3b, and QUDA's Polyakov):
   fix it before 4-D (§2.3).
6. Conf I/O at scale: keep the rank-0 gather (`global_su3_soa` on one host) or move to MPI-IO
   (parallel ILDG)?
