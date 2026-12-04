# New features: 4HEX + DBW2, nvhpc 24.5 build, PT dS/dc

What the `features` branch adds compared with `master`, and how to build and run it on Leonardo Booster.

| feature | what it is | how to switch it on |
|---|---|---|
| HEX fermion smearing | HEX-smeared staggered fermions (Capitani, Dürr, Hoelbling, hep-lat/0607006) | `HexSmearing 1` in the input |
| DBW2 gauge action | Iwasaki-type rectangle action, c1 = −1.4088 | `ACTION_TYPE DBW2` in `geom_defines.txt` |
| nvhpc 24.5 + HPC-X 2.19 build | current Leonardo stack; fast multi-GPU and multi-node runs | `build/script_compile_Open_StaPLE_leo_nvhpc24.sh` |
| PT dS/dc measurement | dS/dc and d²S/dc² of the defect action, for tuning the parallel-tempering ladder | on by default in PT builds; `OPENSTAPLE_DSDC_EVERY` |
| `fermion_flow_meas` | flowed staggered bilinears, including the pion tastes | see `doc/fermion_flow_meas.md` |
| MPI count fix | gauge configuration send/receive now counts in `MPI_DOUBLE`, so large local volumes no longer overflow the `int` count | automatic |

"4HEX" is the BMW/Wuppertal-Budapest staggered action (arXiv:2312.07528): DBW2 gauge action plus 4 steps of HEX
smearing. That paper cites Capitani, Dürr and Hoelbling (hep-lat/0607006) for HEX, whose standard parameters are
α = (0.125, 0.15, 0.15) per staple, listed from the outermost level inwards. In the input of this code the levels go
the other way (`HexRho1` = innermost, `HexRho3` = outermost), so 4HEX is `HexRho1 0.15`, `HexRho2 0.15`,
`HexRho3 0.125`. The 4HEX paper does not print the values itself.

In a test at a ≈ 0.11 fm, with a HEX variant of slightly different parameters (`HexRho1/2/3` = 0.22, 0.15, 0.12),
the pion taste splitting was about 15 times smaller than with 4stout (a²Δ of the one-link taste 0.00074(3) against
0.0114(1)), which is why HEX is the action of choice for high temperature.

## 1. Build

### 1.1 Geometry file

`geom_defines.txt` sets the action and the local lattice. For 4HEX:

```
ACTION_TYPE DBW2
NREPLICAS 1

LOC_N0 32
LOC_N1 32
LOC_N2 32
LOC_N3 16      # = nt / NRANKS_D3
NRANKS_D3 4    # the lattice is split along logical direction 3 only
```

The tile settings (`DEODOETILE*`, `IMPSTAPTILE*`, ...) and `COMPILER`/`ARCH` lines are as in
`build/geom_defines.txt.example`. `ACTION_TYPE` can be `WILSON`, `TLSM` (tree-level Symanzik, for 4stout) or `DBW2`.

### 1.2 Compile with the current Leonardo stack (recommended)

```
mkdir build_4hex && cd build_4hex
cp ../build/geom_defines.txt.example geom_defines.txt   # then edit as above
bash ../build/script_compile_Open_StaPLE_leo_nvhpc24.sh
```

The executables end up in `src/` (`src/main`, `src/hex_smearing_test`, `tools/fermion_flow_meas`), and `rgen`
is copied into the build directory. Every lattice size and every rank count needs its own build directory.

The old script `build/script_compile_Open_StaPLE_leo.sh` (nvhpc 20.9 + its OpenMPI 3.1.5) still works and gives
the same results, but its MPI cannot use InfiniBand: runs over 2 nodes are slower than on 1 GPU.

**Note on compilers.** nvc ≥ 24.5 has two optimiser bugs that this branch works around (commits b920cd9 and
abdbe49; details in their commit messages). Without them an nvhpc 24.5 build runs normally but gives a
plaquette ≈ 0 and a wrong smeared-fermion force. When editing device code:
- never use `!x` inside an index (`u[2*mu + !parity]`): write `(1-parity)`;
- don't store several intermediates one after the other into the same scratch field inside one device routine;
  use local variables.

Run `hex_smearing_test` (section 3) after any compiler or module change.

## 2. Input file

`build/input_4HEX_2p1p1.example` is a complete 4HEX 2+1+1 input. The keys that matter for 4HEX:

```
ActionParameters
Beta                          0.7290
StoutSteps                    4          # number of HEX steps
StoutRho                      0.125      # unused when HexSmearing 1
HexSmearing                   1
HexRho1                       0.15       # inner level (staples in 1 direction)
HexRho2                       0.15       # middle level
HexRho3                       0.125      # outer level (6 staples)
```

- **No single precision.** HEX smearing is implemented in double precision only: `SinglePrecMD 1` is rejected when
  the input is read.
- **Rest of the input.** Everything else (flavours, MD, Monte Carlo, measurements) is as for 4stout.
- **Hashing.** The HEX parameters enter the configuration hash only when `HexSmearing 1`, so old 4stout
  configurations keep their hashes.

### Line of constant physics (2+1+1)

The 4HEX bare parameters come from:
- **Tuning:** Borsányi et al., PRD 110 (2024) L011501, arXiv:2312.07528. The ratios are m_s/m_ud = 27.63 and
  m_c/m_s = 11.85, with m_ud tuned to m_π/f_π = 1.0337.
- **Table:** Adam et al., arXiv:2507.13254 (also arXiv:2410.06216).

Excerpt (a = ħc/(8T) from the N_t = 8 table):

| β | m_l | m_s | m_c | a [fm] |
|---|---|---|---|---|
| 0.6252 | 0.00315088 | 0.0870590 | 1.031649 | 0.1644 |
| 0.6968 | 0.00239013 | 0.0660393 | 0.782566 | 0.1233 |
| 0.7290 | 0.00206205 | 0.0569745 | 0.675148 | 0.1072 |
| 0.7389 | 0.00196759 | 0.0543644 | 0.644218 | 0.1028 |

The flavour blocks for 2+1+1:
- light: `Degeneracy 2`, `PseudoFermions 2`;
- strange: `Degeneracy 1`, `PseudoFermions 1`;
- charm: `Degeneracy 1`, `PseudoFermions 1`.

### Rational approximations

`main` needs a `*.REMEZ` file for every rational approximation it uses:
- **1-rank build:** it calls `./rgen` itself and caches the result, so `rgen` must be in the run directory.
- **Multi-rank build:** it cannot do that. It writes the needed commands to `genappfiles.sh` and stops. Run them
  (`sort -u genappfiles.sh | grep -v '^echo' | sed 's/ *&$//' | bash`) and start again.

The example job script does this automatically. The REMEZ files can be reused for every run with the same masses
and `ExpMaxEigenvalue`.

## 3. Check a build

```
srun -N1 -n1 --gres=gpu:1 -A <account> -p boost_usr_prod --qos=boost_qos_dbg -t 5 \
     build_4hex_1r/src/hex_smearing_test 2 12345
```

`hex_smearing_test` builds only for `NRANKS_D3 1`; for multi-rank builds it prints a message and exits. It
checks HEX smearing against:
- a gauge transformation (covariance);
- stout smearing (HEX with only one active level must reduce to stout);
- a finite-difference derivative of the smeared action (force chain rule).

It must end with `PASSED: 0 failure(s)`. Typical numbers: covariance 4e-15, HEX vs stout 1e-14, extrapolated
finite differences 1e-11.

## 4. Run on Leonardo

`build/job_leonardo_nvhpc24.sbatch` is a complete job script (one 4-GPU node by default). The essentials for an
nvhpc 24.5 build:

```
module purge; module load profile/base nvhpc/24.5 hpcx-mpi/2.19
export PGI_ACC_BUFFERSIZE=$((576*LOCAL_VOLUME))       # 576 bytes per site = one double-precision gauge link set
export NVCOMPILER_ACC_BUFFERSIZE=$PGI_ACC_BUFFERSIZE
srun -n $NRANKS --ntasks-per-node=4 --cpus-per-task=8 --gres=gpu:4 $BUILD/src/main input
```

- **Launch with plain `srun`.** It works for one node and for several (PMIx). On the old stack you had to call
  `mpirun` with the SLURM variables removed; that is no longer needed.
- **`NRanks` and `NProcPerNode`** in the input must equal `NRANKS_D3` of the build and the number of ranks per node
  (4 on Leonardo). Each rank uses GPU `rank % NProcPerNode`.
- **The buffer variable** must be set on nvhpc 20.9, otherwise a configuration read from file arrives on the GPU
  as zeros. It is harmless on 24.5, so always set it.
- **nvhpc 20.9 builds** (`build/script_compile_Open_StaPLE_leo.sh`) use `build/job_leonardo_nvhpc20.sbatch`. It
  launches with `mpirun` from the system OpenMPI 4.1.6, which has UCX; the binary was linked against the bundled
  OpenMPI 3.1.5, but the two are binary-compatible and give bit-identical results. This avoids the bundled
  OpenMPI 3.1.5, whose inter-node traffic falls back to TCP. The nvhpc 20.9 OpenACC runtime comes from
  `LD_LIBRARY_PATH`.
- **Small lattices should use one GPU per stream.** At 24³×48 (1 GPU per stream), 4 independent 1-GPU streams per
  node give more trajectories per node-hour than one 4-GPU run. Use several GPUs when one stream must be faster, or
  when the lattice does not fit on one GPU.

### Performance (4HEX, 24³×48, τ = 0.5, 10 MD steps, A100 64 GB)

| GPUs | nvhpc 20.9 + OpenMPI 3.1.5 | nvhpc 24.5 + HPC-X 2.19 |
|---|---|---|
| 1 | 45.4 s/traj | 42.5 s/traj |
| 2 | 26.7 | 22.2 |
| 4 (1 node) | 17.3 | 13.3 |
| 8 (2 nodes) | 74.6 | 12.2 |

These numbers are for 3 degenerate heavy flavours (m = 0.0217). With the physical-point 2+1+1 masses of
`build/input_4HEX_2p1p1.example` on 24³×48 (4 GPUs, nvhpc 24.5, τ = 1, `NmdSteps 15`, `GaugeSubSteps 6`), MD takes
145 s per trajectory, with ΔH ≈ 0.07. An nvhpc 20.9 build of the same source, run with
`build/job_leonardo_nvhpc20.sbatch`, takes 222 s, with plaquette and ΔH equal to round-off. That was a short test run, with `build/job_leonardo_nvhpc24.sbatch`, from a
configuration of the heavy ensemble.

Both stacks give the same plaquette and ΔH to round-off from the same configuration and seed. The 1-GPU time
splits into:
- HEX force chain: 42%;
- conjugate gradient: 32%;
- DBW2 gauge force (`GaugeSubSteps 6`): 21%.

## 5. Parallel tempering: dS/dc of the defect action

In PT builds (`NREPLICAS > 1`), every replica update also measures the first and second derivatives of the defect
action with respect to the defect coupling c. It uses central differences with step h = 0.5, at the replica's own
coupling. From (S, S′, S″) the swap ΔS of any pair of couplings can be rebuilt offline, which is what the ladder
tuning needs.

- **Output:** `defect_dSdc.dat`. It has a header with the couplings once per run, then one line per measurement:
  `conf_id  dS/dc[label 0..Nrep-1]  d2S/dc2[label 0..Nrep-1]`.
- **Frequency:** `OPENSTAPLE_DSDC_EVERY=N` measures every N updates. The default is 1; `0` switches it off.
- **No effect on the Markov chain:** the measurement draws no random numbers and restores the coupling exactly.
- **Validation:** PT runs on nvhpc 20.9 and 24.5 gave identical swaps and labels, with dS/dc agreeing to 5e-15.
