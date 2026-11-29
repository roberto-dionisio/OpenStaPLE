# `fermion_flow_meas`: flowed staggered quark bilinears

This program measures the two raw traces that enter the gradient-flow quark-mass
observable, on a list of gauge configurations:

    A(t) = (K xi)^dag (K phi_p)                     estimates Tr_p[ K^dag K M^-1 ]
    B(t) = (K xi)^dag D_t (K phi_{1-p})             estimates Tr_p[ K^dag D_t K M^-1 ]

Here xi is a source on the sites of parity p only, phi = M^-1 xi, and K is the
quark gradient flow. All definitions are given below as they are implemented.
Analysis (ratios, normalization, matching) is not part of the program; the
intended combination is (1/t) <A> / (2 <B>).

Files:

| file | content |
|---|---|
| `src/OpenAcc/fermion_flow.{h,c}` | building blocks: one-link hop, two-link Laplacian, quark RK3 step, gauge step wrapper, contractions |
| `src/tools/fermion_flow_meas.c`  | the program |
| `src/Makefile.am`                | adds the `fermion_flow_meas` target; the module is compiled only into this target |

## Build

Nothing special: the target is part of `bin_PROGRAMS`, so the usual
`build/script_compile_Open_StaPLE_leo.sh` (or any configure + make) produces
`build/src/fermion_flow_meas` next to `main`, `gradflow_test`, etc. The lattice
size, `NRANKS_D3` and the gauge action are fixed at compile time through
`geom_defines.txt`, as for the other programs.

## Usage

    fermion_flow_meas <input.set> <dt> <nsteps> <meas_every> (--conf <what> | --cold | --random-conf <eps>) [options]

Run it like `main` (with `mpirun -n NRANKS_D3` for multi-rank builds).

* `<input.set>`: a normal OpenStaPLE input file. Read from it: geometry and
  direction mapping, flavours (mass, charge, `MuOverPiT`), background field,
  `StoutSteps`/`StoutRho`, `residue_metro`, `MaxCGIterations`, inverter tricks
  (`useMixedPrecision`, `restartingEvery`), device settings, `Seed`, `UseILDG`,
  `VerbosityLv`. Monte Carlo, MD and measurement sections are parsed but unused.
  As every OpenStaPLE program, the parser writes a copy `<input.set><hash>`.
* `<dt> <nsteps> <meas_every>`: fixed-step flow, `nsteps` steps of size `dt`.
  Measurements at step 0, at every multiple of `meas_every`, and at the last step.
  The flow time is `t = step*dt`.

Options:

| option | meaning | default |
|---|---|---|
| `--conf <what>` | a conf file, a directory, or `[dir/]prefix` (files `prefix.<id>`), as in `gradflow_test` | |
| `--cold` | unit gauge field, conf_id 0 | |
| `--random-conf <eps>` | `generate_Conf_cold(conf, eps)`, conf_id 0 (for tests) | |
| `--ildg <0\|1>` | conf file format | `UseILDG` |
| `--conf-stride <N>` | every N-th conf of the sorted list | 1 |
| `--nsrc <N>` | noise sources per parity | 1 |
| `--parity <even\|odd\|both>` | sublattice of the sources | even |
| `--noise <z2\|gauss>` | Z2 (real +-1 per colour component) or complex gaussian, both with <xi_i xi_j^*> = delta_ij | z2 |
| `--point <x> <y> <z> <t> <c>` | one point source at physical site (x,y,z,t), colour c; its parity is that of the site; `--nsrc/--parity/--noise` are ignored | |
| `--seed <S>` | RNG seed, rank r uses S+r | `Seed` |
| `--batch <N>` | number of sources flowed together, see "Memory" | all |
| `--res <r>` | CG stopping residue | `residue_metro` |
| `--maxcg <N>` | max CG iterations | `MaxCGIterations` |
| `--flow-from-stout` | start the gauge flow (hence K and D_t) from the stouted links the propagator uses, instead of the thin links; needs `StoutSteps > 0`; adds a `# flow start` header line | thin links |
| `--ps-corr <N>` | no flow: Goldstone pseudoscalar (gamma5 x xi5) correlator. N real-Z2 wall sources per conf on slice t0 (both parities), one CG each (eo_inversion, operator of the action), C(dt) = sum over slice t0+dt and colours of \|M^-1 eta\|^2. With `--point`, that point source instead. Single-rank builds only. Output columns: `conf_id flav mass src t0 dt C`. Free field checked against an exact numpy reference to 1.8e-13 (`experiments/phase1/T13_zeroT_flow/ps_free_reference.py`) | off |
| `--out <file>` | output file (overwritten) | `fermion_flow_meas.dat` |
| `-v <lvl>` | verbosity | `VerbosityLv` |

Examples:

    # 10 Z2 sources per parity, t up to 2 in steps of 0.01, measure every 0.1
    mpirun -n 4 ./fermion_flow_meas input.set 0.01 200 10 --conf confs/stored_conf --nsrc 10 --parity both

    # free field, single point source (for tree-level checks)
    ./fermion_flow_meas input.set 0.01 100 10 --cold --point 0 0 0 0 0

## Output

One text file. Lines starting with `#` document the run: lattice and mapping,
gauge action, `dt/nsteps/meas_every`, stout and solver settings, gauge field
source, source type and seed, and one line per flavour (index, name, mass,
degeneracy, charge, MuOverPiT). The last header line names the columns.

One row per (configuration, flavour, source, measured step):

| col | name | content |
|---|---|---|
| 1 | `conf_id` | id from the file (or from the file name suffix), 0 for `--cold/--random-conf` |
| 2 | `flav` | flavour index, in input-file order |
| 3 | `mass` | bare mass of the flavour |
| 4 | `src` | source index (0..nsrc-1); with `--parity both`, index i appears once per parity, with independent noise |
| 5 | `p` | parity of the source sublattice (see below) |
| 6 | `step` | flow step |
| 7 | `t` | flow time, step*dt |
| 8, 9 | `ReA ImA` | A(t) |
| 10, 11 | `ReB ImB` | B(t) |
| 12 | `plaq` | plaquette of the flowed field V_t, `plaq/(GL_SIZE*6*3)` |

A and B are plain sums over the whole lattice (all ranks) and colours. There is
no division by the volume, no degeneracy factor, no 1/4 rooting factor, and no
sign flip. Rows within a configuration come in the order: batch, step, flavour,
source. Do not rely on that order; use the columns.

## Definitions, as implemented

Lattice units, a = 1.

**Fields and parity.** A staggered vector is stored per parity (`vec3_soa`).
Parity 0 are the sites with `(d0+d1+d2+d3)` even in the local+halo coordinates
used by the kernels. These are the sites on which `acc_Deo` writes and on which
the CG kernel m^2 - D_eo D_oe acts. For single-rank runs, and for multi-rank
runs with an even `D3_HALO` (TLSM: 2), this is the usual global parity
(x+y+z+t) even.

**Phases.** Utilde_mu(x) = exp(i theta_mu(x)) U_mu(x), where theta is the
per-flavour phase field `fermions_parameters[f].phases` used by `acc_Deo`
(staggered eta, antiperiodic time boundary, imaginary chemical potential, e.m.
background field, see `backfield.c`). eta_mu does not depend on x_mu
(`KSphaseX = 1`, `KSphaseY = (-1)^x`, `KSphaseZ = (-1)^(x+y)`,
`KSphaseT = (-1)^(x+y+z)`). Hence in a two-link hop the staggered phases
cancel, and the boundary sign (on the t-links with t = nt-1) and the U(1)
phases are kept.

**Dirac operator.** D is the massless staggered operator of the code,

    (D chi)(x) = 1/2 sum_mu [ Utilde_mu(x) chi(x+mu) - Utilde_mu(x-mu)^dag chi(x-mu) ]

that is `acc_Deo` (even <- odd) and `acc_Doe` (odd <- even). M = D + m. D is
anti-Hermitian and M^dag M = m^2 - D^2.

**Inversion.** The inversion uses `eo_inversion` from `src/Meas/ferm_meas.c`. As
in `fermion_measures`, it acts on the operator of the action: the
configuration stouted `StoutSteps` times with `StoutRho` (if `StoutSteps > 0`),
at t = 0, with mixed precision if `useMixedPrecision = 1`. It is called as
(phi_e, phi_o) = M^-1 (xi, 0) for p = 0 and (phi_e, phi_o) = M^-1 (0, xi) for
p = 1. Each costs one CG on the even kernel m^2 - D_eo D_oe. For p = 0 this gives
exactly

    chi_e = (m^2 - D_eo D_oe)^-1 xi,   phi_e = m chi_e,   phi_o = -D_oe chi_e.

For p = 1 it gives phi_e = -(m^2 - D_eo D_oe)^-1 D_eo xi and
phi_o = (xi - D_oe phi_e)/m. This is the same as phi_o = m chi_o, phi_e = -D_eo chi_o
with chi_o = (m^2 - D_oe D_eo)^-1 xi.
"phi_p" is the component on the source parity, "phi_{1-p}" the other one.

**Two-link Laplacian** (`fermflow_laplacian2`), on the sites of one parity:

    Delta_2 chi(x) = 1/4 sum_mu [ Utilde_mu(x) Utilde_mu(x+mu) chi(x+2mu)
                               + Utilde_mu(x-mu)^dag Utilde_mu(x-2mu)^dag chi(x-2mu)
                               - 2 chi(x) ]

with links of the unsmeared flowed field. Each two-link term is two one-link
hops (`fermflow_hop_dir`) through the opposite parity. Between the two hops the
borders of the intermediate vector are exchanged. This keeps `FERMION_HALO = 1`
valid across rank boundaries. In the free theory Delta_2 = -sum_mu sin^2 p_mu.

**Flow.** The gauge field follows `gradflow_wilson_RKstep` (fixed step, RK3, the
existing implementation, unchanged). Each step `fermflow_gauge_RKstep` first
copies V(t) into a private buffer W0, then calls `gradflow_wilson_RKstep`, which
leaves W1 and W2 in `ws->W1`, `ws->W2` and V(t+dt) in V. Every flowed quark
vector then takes the RK3 step of Luescher, arXiv:1302.5246 app. D
(`fermflow_quark_RKstep`), with Delta_i = dt Delta_2[W_i]:

    phi1    = chi + 1/4 Delta_0 chi
    phi2    = chi + 8/9 Delta_1 phi1 - 2/9 Delta_0 chi
    chi_new = phi1 + 3/4 Delta_2 phi2

For constant Delta this is 1 + Delta + Delta^2/2 + Delta^3/6, which was checked
both algebraically and numerically. K is the resulting linear map
chi(0) -> chi(t). It preserves parity, so K xi and K phi_p stay on parity p and
K phi_{1-p} on 1-p. Flavours with different phases have different K. So K xi is
flowed separately for each flavour (three vectors per flavour and source:
K xi, K phi_p, K phi_{1-p}).

**Contractions** (`fermflow_contract`), at each measured step:

    A = sum_{x in p, c} conj[(K xi)(x,c)] (K phi_p)(x,c)
    B = sum_{x in p, c} conj[(K xi)(x,c)] (D_t K phi_{1-p})(x,c)

D_t is `acc_Deo` (p = 0) or `acc_Doe` (p = 1) on the unsmeared flowed links
V_t, with the same phases and the factor 1/2 included. Since xi has a single
parity, the epsilon-odd terms of the full-lattice estimator are absent
configuration by configuration.

**Sign conventions and expected signs.** <A> = m Tr_p[K^dag K G] > 0 and
<B> = -Tr_p[K^dag D_t K D G] > 0 in the free theory (G = (m^2 - D^2)^-1). Free
field, point source, n steps: A = (1/V) sum_p R^(2n) m/(m^2+s),
B = (1/V) sum_p R^(2n) s/(m^2+s), with s = sum_mu sin^2 p_mu,
R = 1 + z + z^2/2 + z^3/6, z = -dt s, p_mu = 2 pi n/L (space) or (2n+1) pi/L (time).
For noise sources, <A> and <B> are (V/2) * 3 times these, being traces over the
3V/2 entries of one parity.

## Memory and batching

Per batch, a rank keeps 3 * nflavours * batch + batch + 7 quark vectors (the
program prints the total at start-up). It also keeps two extra gauge fields (W0
and a copy of the unflowed configuration), besides the usual workspaces. If
this does not fit, use `--batch N`. The unflowed configuration is restored
before each batch, so the gauge flow is repeated once per batch. Sources are
drawn in source order, so the output does not depend on `--batch`. This was
checked: the rows are bitwise identical.

## Deviations from the brief and remarks

* **No rational approximations.** `init_ferm_params` is not called, so no
  `rgen`/approximation files are needed and no pseudofermion or multishift
  buffers are allocated. `gradflow_test` does the same. The rest of the fermion
  setup follows `main.c`: phases, mixed-precision copies, `gl_stout_rho` on the
  device.
* **Same noise for all flavours.** Source i is shared by all flavours, as in the
  recipe of the notes. `fermion_measures` instead draws new noise per flavour.
* **Fixed-step integrator only.** The adaptive integrator overwrites `ws->W1`
  with the result and its helpers are `static`. Using it would mean
  duplicating it and handling rejected steps for the quark vectors as well, so
  it was left out, as allowed by the brief.
* **One CG per flavour.** The notes suggest a single multishift solve for all
  masses; the brief asks for the existing `eo_inversion` pattern, which is what
  is implemented.
* **Parity label.** `p` is the kernel parity defined above. For Wilson builds
  with `NRANKS_D3 > 1` (`D3_HALO = 1`) it is the opposite of the global
  (x+y+z+t) parity. Observed in tests: a Wilson build on 2 ranks reproduces the
  1-rank results only without an e.m. background field. With `bx..ez != 0` and
  a charged flavour, the results differ already at t = 0, i.e. in the existing
  inversion. `backfield.c` labels phases by global parity, the kernels by
  local+halo parity. TLSM builds (`D3_HALO = 2`) agree on 1 and 2 ranks with or
  without the field. This is not specific to this program.
* `--random-conf` is an addition, for tests on non-trivial fields without files.

## Building blocks (`fermion_flow.h`)

For independent tests, the header exposes:

* `fermflow_hop_dir(u, phases, out, in, dir, sign, out_parity)`: one-link hop
  in one direction, forward (`sign = +1`: Utilde(y) in(y+dir)) or backward
  (`sign = -1`: Utilde(y-dir)^dag in(y-dir)).
* `fermflow_laplacian2(u, phases, out, in, parity, work)`: Delta_2 above.
* `fermflow_gauge_RKstep(V, ws, W0, dt)` and
  `fermflow_quark_RKstep(chi, W0, W1, W2, phases, dt, parity, work)`: one coupled
  flow step.
* `fermflow_contract(...)`: A and B.
* `fermflow_lincomb{1,2,3}`, `fermflow_su3_soa_copy`, `fermflow_vec_borders`,
  `fermflow_gauge_borders`, `fermflow_work_alloc/free`.

All vectors must be present on the device. Public functions exchange borders of
their inputs as needed and return vectors with valid borders. A one-link
Laplacian (for the epsilon-symmetry check of the notes) can be assembled from
`fermflow_hop_dir`. It maps between parities, so it needs both parity
components of a vector.
