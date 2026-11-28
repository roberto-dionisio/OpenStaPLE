# Building QUDA (and OpenStaPLE + QUDA) on Leonardo Booster

Owner: QUDA build & integration. Scripts: `scripts/leonardo/`.
QUDA source: `/leonardo_work/INF26_npqcd/rdionisi/quda/src`, develop `af7e150`, local branch `openstaple-pin`.

## 1. Stack choice: `nvhpc245-hpcx219`

| component | choice | why |
|---|---|---|
| CUDA | nvcc **12.4** bundled with `nvhpc/24.5` (`$NVHPC_HOME/Linux_x86_64/24.5/cuda/12.4`) | QUDA develop needs C++20 in CUDA code (`cmake_minimum_required 3.25.2`, `CMAKE_CUDA_STANDARD 20`), i.e. CUDA >= 12. Same CUDA runtime as the nvhpc 24.5 OpenACC runtime, so OpenStaPLE (nvc) + libquda (nvcc) share one libcudart. |
| host compiler | `gcc/12.2.0` | supported by CUDA 12.4, full C++20. QUDA is built with nvcc + g++, not nvc++. |
| MPI | `hpcx-mpi/2.19` (OpenMPI 4.1.7 + UCX/UCC, CUDA-aware) | built by NVIDIA against CUDA 12.4 inside nvhpc 24.5 (`--with-cuda=.../12.4`); the OpenMPI 3.1.5 of nvhpc 20.9 has no UCX and scales badly off-node (PROGRESS.md: 8% efficiency on 2 nodes). |
| build tools | `cmake/3.27.9`, `ninja/1.11.1` | |

The old production stack (nvhpc 20.9 = CUDA 11.0, OpenMPI 3.1.5) cannot build QUDA develop (needs CUDA >= 12 for C++20).
Not used: `cuda/12.x` modules (a second CUDA runtime next to nvhpc's), `openmpi/4.1.6--gcc--12.2.0-cuda-12.2`
(possible fallback), nvhpc/25.11 + hpcx 2.25.1 (only for the OpenStaPLE investigation, section 4).

## 2. Recipe

```bash
source scripts/leonardo/quda_env.sh        # modules + CC/CXX/CUDACXX, QUDA_* paths, QUDA_RESOURCE_PATH
bash   scripts/leonardo/quda_configure.sh  # LOGIN node (CPM downloads Eigen 3.4.0 and CCCL 3.6.0)
sbatch scripts/leonardo/quda_build.sbatch  # compute node: ninja -j32 + install, then holds the node
JOBID=<id> bash scripts/leonardo/quda_tests.sh 1   # from the login node, one srun step per test
JOBID=<id> bash scripts/leonardo/quda_tests.sh 4
```

Exact configure line (from `quda_configure.sh`, build dir `/leonardo_work/INF26_npqcd/rdionisi/quda/build-nvhpc245-hpcx219`):

```bash
cmake -G Ninja $QUDA_SRC \
  -DCMAKE_BUILD_TYPE=RELEASE \
  -DCMAKE_INSTALL_PREFIX=/leonardo_work/INF26_npqcd/rdionisi/quda-install \
  -DCMAKE_C_COMPILER=$(which gcc) -DCMAKE_CXX_COMPILER=$(which g++) \
  -DCMAKE_CUDA_COMPILER=$CUDA_HOME/bin/nvcc -DCUDAToolkit_ROOT=$CUDA_HOME -DCMAKE_CUDA_HOST_COMPILER=$(which g++) \
  -DQUDA_TARGET_TYPE=CUDA -DQUDA_GPU_ARCH=sm_80 \
  -DQUDA_MPI=ON \
  -DQUDA_DIRAC_DEFAULT_OFF=ON -DQUDA_DIRAC_STAGGERED=ON \
  -DQUDA_MULTIGRID=OFF \
  -DQUDA_INTERFACE_MILC=ON -DQUDA_INTERFACE_QDP=ON \
  -DQUDA_BUILD_SHAREDLIB=ON \
  -DQUDA_BUILD_ALL_TESTS=ON -DQUDA_INSTALL_ALL_TESTS=ON \
  -DQUDA_DOWNLOAD_EIGEN=ON \
  -DQUDA_PRECISION=14 -DQUDA_RECONSTRUCT=7
```
with `CUDA_HOME=$NVHPC_HOME/Linux_x86_64/24.5/cuda/12.4`.

Notes / pitfalls:
- `QUDA_DIRAC_STAGGERED` builds both naive and improved (asqtad/HISQ) staggered dslash and the HISQ force.
  Gauge force/path (`computeGaugeForceQuda`, `computeGaugePathQuda`), `updateGaugeFieldQuda`, `momActionQuda`,
  staggered outer product (`computeStaggeredForceQuda`), smearing and `performGFlowQuda` are not gated by Dirac options.
  Multigrid off. Precisions double/single/half (14), reconstruct 18/12/8 (7). `QUDA_MAX_MULTI_RHS`=64 (CUDA >= 12.1 large kernel args).
- nvhpc sets `CC=nvc CXX=nvc++`; `quda_env.sh` overrides them to gcc/g++ (and `OMPI_CC/OMPI_CXX` for the HPC-X wrappers).
- `$NVHPC_HOME/.../24.5/cuda/bin/nvcc` is a symlink farm without `targets/`: CMake's CUDA test link fails
  (`cannot find -lcudadevrt`). Point CUDACXX/CUDAToolkit_ROOT at `.../24.5/cuda/12.4`.
- RELEASE build of the staggered-only library: **148 s** with `ninja -j32` on one Booster node (371 steps, 160 .cu files);
  `libquda.so` = 94 MB. Install: `/leonardo_work/INF26_npqcd/rdionisi/quda-install/{lib,include,bin,lib/cmake}`.
- Installed test binaries miss `libquda_test.so` (QUDA installs it only with `BUILD_SHARED_LIBS`): run tests from
  `$QUDA_BUILD/tests`.
- SLURM: default MPI plugin is `pmix_v3` (works with HPC-X 2.19). `srun --mpi=pmix` selects pmix_v5 and the step launch
  times out ("Socket timed out on send/recv"). Each MPI program needs its own `srun` step (a second MPI_Init in the same
  step fails in `pmix3x_client.c`).
- Autotune cache: `QUDA_RESOURCE_PATH=/leonardo_work/INF26_npqcd/rdionisi/quda/tunecache` (set in `quda_env.sh`).
- To link OpenStaPLE: `-I$QUDA_INSTALL/include -L$QUDA_INSTALL/lib -lquda -Wl,-rpath,$QUDA_INSTALL/lib` + CUDA 12.4 libs
  (`-cudalib`/`-L$CUDA_HOME/lib64 -lcudart`), same modules as `quda_env.sh`.

## 3. QUDA test results (job 65414135, node lrdn2971, 2026-11-28)

Naive staggered (`--dslash-type staggered`), local volume 24^4 per GPU, random gauge field.
Logs: `/leonardo_work/INF26_npqcd/rdionisi/quda/logs/quda_tests_{1gpu,4gpu}_65414135.log`.

`staggered_dslash_test` (gtest vs host reference, 200 applications; GFLOPS per GPU):

| prec | recon | 1 GPU: result, GFLOPS | 4 GPU (grid 1x1x2x2, 48^2x24^2 total): result, GFLOPS/GPU |
|---|---|---|---|
| double | 18 | PASSED, 575 | PASSED, 480 |
| double | 12 | PASSED, 801 | PASSED, 623 |
| single | 18 | PASSED, 1077 | PASSED, 810 |
| single | 12 | PASSED, 1524 | PASSED, 1040 |

`staggered_invert_test`, CG on the even-even preconditioned normal operator, mass 0.01, tol 1e-10, recon 18,
3 solves (mean over solves 2-3; GFLOPS aggregate over all GPUs). In every solve the true residual (QUDA and the
independent host check) is below 1e-10.

| solver | sloppy | 1 GPU: iters, time, GFLOPS | 4 GPU: iters, time, GFLOPS |
|---|---|---|---|
| CG | double | 3060, 1.24 s, 503 | 3067, 1.45 s, 1732 |
| CG | single (mixed) | 3062, 0.71 s, 873 | 3070, 0.90 s, 2791 |
| CG | half (mixed) | 3126, 0.49 s, 1308 | 3137, 0.67 s, 3855 |
| multi-shift CG, 8 shifts | double | 3060, 1.34 s, 476 | 3067, 1.55 s, 1657 |
| multi-shift CG, 8 shifts | single (+ double CG refinement per shift) | 4218, 1.06 s, 828 | 4229, 1.32 s, 2678 |

Multi-shift: every shift converges to true relative residual < 1e-10 (shift 0: 3059 iters, shift 7: 62 iters).
Mixed-precision multi-shift stops the sloppy solve at ~7e-5 (shift 0) and refines each shift in double.
Weak scaling 1 -> 4 GPUs on one node (24^4 per GPU, comms in z and t): dslash 74-84% (double), mixed CG 3.2x.

## 4. OpenStaPLE on the modern stack (nvhpc 24.5 / 25.11): wrong results = nvc device miscompile (fixed on wip/toolchain)

Worktree `/leonardo_scratch/large/userexternal/rdionisi/benchmark/wt-toolchain`, branch `wip/toolchain`;
variant builds via `scripts/leonardo/ostaple_variant_build.sh`; diagnostics in `/leonardo_work/INF26_npqcd/rdionisi/toolchain/`.
Geometry 24^3x48, DBW2, 1 rank (as `hex_discr/perf/nv24_1r`). Node driver 535.274.02 (CUDA 12.2).

What it is NOT (all give bit-identical wrong output): `-U__GNUC__`/`__restrict` (nvc defines `__GNUC__`=8, so without
`-U__GNUC__` `geometry.h` removes `__restrict`), CUDA version of the device backend (`-gpu=cuda11.8` same),
nvhpc 25.11 (with `-gpu=cuda12.9`; its default CUDA 13.0 does not load on driver 535: `CUDA_ERROR_INVALID_IMAGE`),
`-gpu=loadcache:L1|L2`, `-fno-strict-aliasing`, `-Mnoautoinline`. Host code, data transfers and the device copy of
the neighbour tables are correct.

Root cause #1 (found, fixed): **nvc >= 24.5 at -O2/-O3 compiles `&u[2*mu + !parity]` as `&u[2*mu + parity]`**
in device code. Evidence: per-site host-vs-device plaquette check (`diag/acc_diag.c`) fails at every site with
plaquettes.c at -O2/-O3, passes at -O0/-O1; in the generated LLVM IR (`-gpu=keep`, `plaquettes.n001.gpu`) the load of
link C in `calc_loc_plaquettes_nnptrick` reuses the address `u + (2*mu+parity)*sizeof(su3_soa)` computed for link A,
i.e. the nvc front-end CSE treats `2*mu + !parity` and `2*mu + parity` as equal (before NVVM, hence CUDA-version
independent). The same kernel written with `(1-parity)` or `(parity^1)` is correct. This alone explains the plaquette
~0 of a good configuration and the broken gauge covariance of stout/HEX smearing.
Fix: commit `6e7c3a6` on `wip/toolchain` (mechanical `!parity` -> `(1-parity)`, `!p` -> `(1-p)` in 12 files; C
semantics unchanged since parity is 0/1). With it, `hex_smearing_test`: gauge covariance 4e-15, HEX(0,0,rho) vs stout 1e-14.

Root cause #2 (found, fixed): `compute_loc_Lambda()` (stouting.c, called by `compute_lambda`) used `TMP` as scratch:
store B1 -> read (tr1) -> store B2 -> read (tr2) -> store U*Sigma' -> read (Gamma). nvc 24.5/25.11 at -O2/-O3
(any `-gpu=cudaX.Y`, with/without restrict, fma, unrolling, vectorisation) returns a Lambda that differs from the
-O1 build at every site (`compute_lambda` on random input, device output dumped and compared; `compute_sigma` alone
agrees O3 vs O1 to 1e-15). Keeping the three scratch matrices in local variables (final U*Sigma' still stored
into TMP) gives correct code. Fix: commit `9cb5a65`. A scan of src/ (excluding generated `sp_*`, DbgTools) for
device routines that store the same `ptr->field[idx]` more than once finds no other instance; remaining
`x[i].field[idx]` double stores are host code (io.c) and the PT-only `calc_S_*_defect` in HPT_utilities.c
(not exercised by the tests below; to be checked by the validator with a PT run).
Pattern class #1: after `6e7c3a6` there is no `!var` left in index arithmetic in src/ (only `!strcmp`, `!fp`, ...).

Also: `main` segfaulted in `MPI_Finalize` (UCX cuda_ipc cleanup after `acc_shutdown`, exit 139 after all work was done)
-> commit `ac59350` finalizes MPI before the OpenACC shutdown.

### Validation of the fixed sources on nvhpc 24.5 + HPC-X 2.19 (job 65420041)
Same build flags as `build/script_compile_Open_StaPLE_leo_nvhpc24.sh` (`-acc=noautopar -O3 -gpu=cc80 -U__GNUC__`).
- `hex_smearing_test 2 12345`, 24^3x48 DBW2 and 24^4 TLSM, 1 GPU: **PASSED** (gauge covariance 4e-15, HEX vs stout
  1e-14, FD chain rule extrapolated 2e-11..1e-10; old stack 0.2: 4e-12..8e-11).
- `deo_doe_test`, 8^4 regression inputs (validator job 65417986, `dd_new_1r`): result vectors deo/doe/fulldirac,
  dp and sp, **bit-identical** to the old stack.
- `inverter_multishift_test`, same inputs: 15 shifts, dp rel.L2 1.3e-13, sp 2.0e-9 vs the old stack (solver round-off).
- 24^4 RHMC, production setup of BENCHMARKS.md 0.3 (same input, seed 12345, start conf 07000, no cooling meas),
  1 node / 4 GPUs, 4 ranks along z, 8 trajectories: all accepted, per-trajectory **dH equal to 1e-8 absolute**
  (|dH| 3e-3..0.12), **plaquette equal to 1e-14**, CG-M iteration counts equal or +-1 per trajectory.
  Run dir `/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs/baseline_24c24/toolchain_nv245/4gpu_nomeas`.

| 24^4, 4 GPUs, 8 traj | MD s/traj | update s/traj | total s/traj | CG ms/iter | <dH> | <plaq> | CG-M iters/traj |
|---|---|---|---|---|---|---|---|
| old stack (0.3, job 65414300) | 37.31 | 40.89 | 42.15 | 0.551 | +0.0120 | 0.539844 | 67624 |
| nvhpc 24.5 + HPC-X 2.19, wip/toolchain | **22.11** | **24.20** | **25.42** | **0.315** | +0.0120 | 0.539844 | 67624 |
| same, production meas (cooling 120 + Q every 10), old: 43.88 | 22.13 | 24.22 | 26.58 | 0.316 | +0.0120 | 0.539844 | 67624 |

Meas run: TopoCool (Q along 120 cooling steps, 8 confs, 104 rows) agrees with the old stack to 5e-8 absolute.

=> 1.66x faster per trajectory on one node with the modern stack, same physics.

## Job log

| date (UTC) | job id | nodes | wall | purpose | result |
|---|---|---|---|---|---|
| 2026-11-28 11:33-12:02 | 65414135 | 1 | 29:03 | QUDA build (148 s) + install; QUDA staggered tests 1 & 4 GPU (overlap steps); OpenStaPLE toolchain reproducer + diagnostics (overlap steps) | build OK, all QUDA tests pass; nv24.5 OpenStaPLE failure reproduced |
| 2026-11-28 12:10-12:39 | 65414935 | 1 | 29:02 | OpenStaPLE nvhpc 24.5/25.11 miscompile bisection (diag program, per-file -O1 relinks) | root cause #1 found + fixed (6e7c3a6), #2 localised to stouting.c |
| 2026-11-28 12:43-13:09 | 65416973 | 1 | 25:24 | bisection of #2 (flag/source variants, compute_lambda/compute_sigma dumps) | root cause #2 found + fixed (9cb5a65); hex test PASSED |
| 2026-11-28 13:09-13:23 | 65420041 | 1 | ~14 | nv24.5 validation: hex test, deo_doe/inverter 8^4, 24^4 RHMC 4 GPU (nomeas, meas) | all agree with old stack; 25.4 vs 42.2 s/traj |
