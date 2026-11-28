# Reference data from the old (correct) stack

Purpose: let any new code path (QUDA, custom CUDA, any compiler) be checked against OpenStaPLE results
produced with the production-proven stack (nvhpc 20.9 + OpenMPI 3.1.5), without linking the two codes
together. All numbers come from OpenStaPLE's own kernels; the tool only feeds them seeded inputs and writes
their outputs in a code-independent layout.

Data: `/leonardo_scratch/large/userexternal/rdionisi/benchmark/reference_data/` (outside the repo).

| dataset | conf | action | flavours | maps (phys→logical), split | dumps |
|---------|------|--------|----------|----------------------------|-------|
| `L24_b3.750_conf7000` | `new_LCP/L24_T24_b3.750/run1/stored_conf.07000` (24^4, β 3.75) | TLSM | light m 0.013399 (deg 2, 2 pf), strange m 0.050296 (deg 1, 1 pf); charge 0, μ 0 | t0 x1 y2 z3, z split | `1r/`, `2r/` |
| `L8_b3.750_charged` | `conf_8x8x8x8.ildg`: 8^4, β 3.75, 60 trajectories from a cold start with the production algorithm (`therm_input.txt`, `therm_gauge_obs.txt`) | TLSM | up m 0.02 q +2 (1 pf), down m 0.02 q −1 (2 pf), strange m 0.06 q −1 (1 pf), all deg 1, MuOverPiT 0.3; background quanta ex 1 ey −1 ez 2 bx −1 by 1 bz 3 | x0 y1 z2 t3, t split | `1r/`, `2r/` |
| `L8_b3.750_charged_DBW2` | same 8^4 conf | DBW2 (c1 = −1.4088) | same | same | `1r/`, `2r/` (`--gauge-only`: links, phases, gauge force) |

Both datasets use 2 stout steps with ρ = 0.15 for the fermions, as production. `summary.json` in each
directory records the build commit, geometry, maps, β, c0/c1, plaquette, flavour parameters, seed, tolerance,
CG counts and residuals. `1r/` and `2r/` must agree (see "Checks" below).

## Files and format (`OSPREF1`)

One quantity per `.osp` file: 128-byte header, `meta_len` bytes of JSON metadata, then the payload
(little-endian doubles). Reader/writer: `osp_ref_format.h` (C, header-only) and `ospref.py` (Python + numpy;
on Leonardo use `python3.11`, which has numpy).

Header (`ospref_header`): `magic "OSPREF1\0"`, `version 1`, `kind`, `dims[4] = nx ny nz nt`, `parity`,
`nfields`, `nsites`, `meta_len`, `payload_doubles`, 64 reserved bytes.

- **Site order**: global lattice, **physical** coordinates, lexicographic with x fastest,
  `lex = x + nx*(y + ny*(z + nz*t))`. `parity` = 2 (ALL): record r is site lex = r. `parity` = 0/1 (EVEN/ODD):
  only sites with `(x+y+z+t) % 2 == parity`, record r = site with `lex/2 == r` (nx even, so this is the usual
  checkerboard index). OpenStaPLE's parity `(d0+d1+d2+d3)%2` in logical coordinates is the same number.
- **Kinds**: `LINK` = per site `[mu][row][col]` complex, mu = 0..3 = x,y,z,t (72 doubles); `VEC` = 3 complex
  (6 doubles); `LREAL` = one real per link `[mu]` (4 doubles). `nfields` fields follow each other.
- Directions are physical: OpenStaPLE's `conf[2*mu_l + p]` (logical μ_l, `Mpi/geometry_multidev.h:284-296`) is
  stored at `mu = d0123map[mu_l]` (`OpenAcc/geometry.c:460-464`).

## Seeded fields

Every input vector is a deterministic function of (seed, stream, global site, colour), independent of the
number of ranks: `osp_ref_format.h:ospref_gauss`, `ospref.py:gauss`. With
`base = seed*0x9E3779B97F4A7C15 + stream*0xBF58476D1CE4E5B9`, `i = 2*(3*lex + c)`,
`u_k = ((splitmix64(base + i + k) >> 11) + 1) * 2^-53` (k = 0,1),
value = `sqrt(-ln u_0) * exp(2πi u_1)`, i.e. Re, Im ~ N(0, ½), ⟨|v|²⟩ = 1 per colour (the OpenStaPLE
convention, `OpenAcc/random_assignement.c:44-65`). Seed default 20261128 (`summary.json:seed`). Streams:
1 = χ (even sites), 2 = ψ (odd sites), 3, 4 = power-method start vectors, 10 + k = pseudofermion k of the force.
Only the sites of the field's parity are used.

## Quantities (definitions with `src/` references; formulas in docs/ARCHITECTURE.md §3-§5)

| file | kind / parity | definition |
|------|---------------|------------|
| `conf_thin` | LINK / ALL | thin links U as read (`read_conf_wrapper`); row 2 rebuilt as conj(r0×r1), as every OSP kernel does (`OpenAcc/matvecmul.h:33-36`) |
| `conf_smeared` | LINK / ALL | V = links seen by the fermion matrix: 2 stout steps ρ 0.15 of U (`fermion_smearing_wrapper`, `OpenAcc/hex_smearing.c:793-798` → `stout_wrapper`, `OpenAcc/stouting.c:27-102`; V_{k+1} = exp(−Q_A) V_k, Q_A = ρ TA(V_k S)), **no phases** |
| `phases_<flav>` | LREAL / ALL | angle θ_μ(x) [rad] of each flavour: the effective link is e^{iθ_μ(x)} V_μ(x). Contains KS η (π where η = −1: η_x = 1, η_y = (−1)^x, η_z = (−1)^{x+y}, η_t = (−1)^{x+y+z}), antiperiodic t BC (π on t = nt−1 links), imaginary μ (π·MuOverPiT/nt on every t link), U(1) background × charge (`init_all_u1_phases`, `Include/fermion_parameters.c:216`; `calc_u1_phases`, `OpenAcc/backfield.c:20-187`). Reduced to [−π, π] |
| `src_chi_even`, `src_psi_odd` | VEC / EVEN, ODD | seeded χ (stream 1), ψ (stream 2) |
| `Doe_chi_<flav>` | VEC / ODD | D_oe χ with OSP's **½-normalised** hopping term: (Dψ)(x) = ½ Σ_μ [e^{iθ_μ(x)} V_μ(x) ψ(x+μ̂) − e^{−iθ_μ(x−μ̂)} V_μ(x−μ̂)† ψ(x−μ̂)] (`acc_Doe`, `OpenAcc/fermion_matrix.c:101-157`, factor 0.5 at `:152-154`) |
| `Deo_psi_<flav>` | VEC / EVEN | D_eo ψ, same formula on even sites (`acc_Deo`, `:47-99`, 0.5 at `:94-96`) |
| `M_chi_<flav>` | VEC / EVEN | M χ = m² χ − D_eo D_oe χ (`fermion_matrix_multiplication`, `:723-733`); M = (M_KS† M_KS)_ee with M_KS = m + D |
| `multishift_<flav>_md`, `multishift_<flav>_metro` | VEC / EVEN, nfields = order | X_i = (M + b_i)^{-1} χ for the MD (`approx_md`, x^{−n_f/(4 N_pf)}) and Metropolis (`approx_li`, same exponent, tighter) rational approximations, CG-M `multishift_invert` (`OpenAcc/inverter_multishift_full.c:23-252`) to relative residual `res` (1e-12; stop when |r_i|/|χ| < 0.95·res, `:162-170`). Metadata: a0, a_i, b_i after rescaling, CG iterations, **true** residuals |χ − (M+b_i)X_i|/|χ| recomputed with `fermion_matrix_multiplication_shifted` |
| `ratapprox_<flav>_<md|metro>` | VEC / EVEN | r(M) χ = a0 χ + Σ a_i X_i (`recombine_shifted_vec3_to_vec3`, `:254-282`) |
| `force_pseudofermions` | VEC / EVEN, nfields = N_pf,tot | χ_k (stream 10 + k) used as the MD pseudofermions; flavour f uses fields `first_ps … first_ps+pseudofermions−1` (summary.json) |
| `sigma_prime` | LINK / ALL (GL(3), 9 entries) | Σ' = dS_f/dV before the chain rule: Σ_flav e^{iθ} O, O_μ(x) = Σ_k Σ_i a_i [even x: h_i(x+μ̂) s_i(x)†; odd x: −s_i(x+μ̂) h_i(x)†], s_i = X_i(χ_k), h_i = D_oe s_i (`ker_openacc_compute_fermion_force`, `OpenAcc/fermion_force_utilities.c:183-201`, `direct_product_of_fermions_into_auxmat` `:30-93`, `multiply_backfield_times_force` `:123-153`) |
| `sigma` | LINK / ALL (GL(3)) | Σ = dS_f/dU after the stout chain rule (`compute_sigma_from_sigma_prime_backinto_sigma_prime`, `OpenAcc/fermion_force.c:53-163`, applied at `:275-299`) |
| `fermion_force` | LINK / ALL (traceless anti-Hermitian) | F_F = −TA(U Σ) (`multiply_conf_times_force_and_take_ta_nophase`, `OpenAcc/fermion_force_utilities.c:95-121`). MD kick: H ← H + i ε λ_k F_F (`mom_sum_mult` with `deltas[0..2] = −ε λ_k`, `OpenAcc/md_parameters.c:29-41`, `OpenAcc/su3_utilities.c:241-266`). Computed by a step-by-step replica of `fermion_force_soloopenacc` (`OpenAcc/fermion_force.c:167-307`) so Σ', Σ are accessible; metadata `max_abs_diff_vs_fermion_force_soloopenacc` compares it with the real function |
| `gauge_force` | LINK / ALL (traceless anti-Hermitian) | F_G = TA(U S), S = c0·plaquette staples + c1·(1×2 rectangle staples) (`calc_ipdot_gauge_soloopenacc`, `OpenAcc/ipdot_gauge.c:361-370`, TLSM/DBW2 `:192-215`; c0, c1 in `Include/common_defines.h:77-102`), **β/3 not included**. MD kick: H ← H + i h λ_k (β/3) F_G |

TA(X) = ½(X − X†) − ⅓ Tr[½(X − X†)] (`OpenAcc/su3_utilities.h:1028-1034`). Gauge action
S_g = −(β/3) Σ_x [c0 Σ_{μ<ν} ReTr P + c1 Σ ReTr R]; `summary.json` has Σ ReTr P and Σ ReTr R of U.

## Rational approximations

The approximations are the production ones (`.REMEZ` files, generated by `rgen` when missing), rescaled as in
`update_versatile.c:186-194,283-287,464-469` with [m², λ_max] (`rescale_rational_approximation`,
`RationalApprox/rationalapprox.c:145-168`, range widened by 0.95/1.05). λ_max comes from OSP's power method
(`find_min_max_eigenvalue_soloopenacc`, `OpenAcc/find_min_max.c:99`) started from the seeded stream-3 vector
and then **rounded up to 4 significant digits**, so that 1-rank and 2-rank dumps use identical shifts. The
coefficients actually used are in each multishift file's metadata (`rational_approx.a0/a/b`): a consumer must use
those, not recompute them.

## How to (re)generate

```
tests/baseline/build_old_stack.sh <name> <TLSM|DBW2> <LOC_N0..2> <LOC_N3> <NRANKS_D3>   # old-stack build
tests/reference/build_dump.sh build_<name>              # -> build_<name>/reference/dump_reference
python3 tests/reference/make_input.py <L24|L8q|L8therm> <nranks> <input>
dump_reference <input> <conf> <outdir> [--seed N] [--res R] [--gauge-only]   # mpirun -np N for N ranks
sbatch tests/reference/job_reference.sh                 # everything above for the three datasets
```

`dump_reference.c` is linked against the build's objects (everything but the `main()` objects), compiled with
the build's own CC/DEFS/CFLAGS; `src/` is not modified.

## Checks

- `python3.11 tests/reference/ospref.py cmp <dir>/1r <dir>/2r [tol]`: every file of the 1-rank and 2-rank dumps.
- `python3.11 tests/reference/ospref.py check <dir>/1r`: SU(3)-ness of U and V, plaquette recomputed in numpy vs
  OSP, anti-hermiticity/tracelessness of the forces, seeded source regenerated in Python.
- Results are recorded in BENCHMARKS.md ("Reference data").

## Using it from another code

1. Read `conf_smeared` and `phases_<flav>`; build Ũ_μ(x) = e^{iθ_μ(x)} V_μ(x) in your layout (for QUDA: the
   staggered phases and boundary conditions are *already in θ*; do not let QUDA add them again).
2. Apply your D to `src_chi_even` and compare with `Doe_chi_<flav>` (mind the ½ and the sign of the backward hop).
3. Solve with the `b_i` of `multishift_*` metadata; compare X_i and your true residuals.
4. Compute your force with the seeded `force_pseudofermions` and the MD approximation of the metadata; compare
   with `fermion_force` (or Σ', Σ if your code exposes them). Gauge force: `gauge_force` (TLSM and DBW2).
