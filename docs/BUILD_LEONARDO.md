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

## 4. OpenStaPLE on the modern stack (nvhpc 24.5 / 25.11): wrong results

Status: **investigation in progress** (worktree `/leonardo_scratch/large/userexternal/rdionisi/benchmark/wt-toolchain`,
branch `wip/toolchain`; variant builds via `scripts/leonardo/ostaple_variant_build.sh`).

Findings so far (geometry 24^3x48, DBW2, 1 rank, same as `hex_discr/perf/nv24_1r`):
- Reproduced: `hex_smearing_test 2 12345` FAILS with nvhpc 24.5, bit-identical output to the old `nv24_1r` binary.
- **Not** caused by `-U__GNUC__`/`__restrict`: a build without `-U__GNUC__` (so `geometry.h` defines `__restrict` away)
  gives bit-identical wrong output.
- Diagnostic (`/leonardo_work/INF26_npqcd/rdionisi/toolchain/diag/acc_diag.c`, linked against the build objects):
  random conf (unitary to 6e-15), host and device copies of the links identical, device copy of `nnp_openacc`
  identical to the host table. Yet the per-site plaquette trace from the device kernel `calc_loc_plaquettes_nnptrick`
  (plaquettes.c) differs from the host evaluation **at every site** (O(1)); only the volume average is close
  (random links near 1). Unit conf: exact. The same inline routines (`mat1_times_mat2_into_mat3_absent_stag_phases`,
  `mat1_times_conj_mat2_into_mat1_absent_stag_phases`, `matrix_trace_absent_stag_phase`) evaluated on the host give
  the correct value, and also in a 1-thread device kernel. => device code generation of the production kernels
  (in-place read-modify-write of `loc_plaq` through the inlined routines / loop structure) is the prime suspect.

## Job log

| date (UTC) | job id | nodes | wall | purpose | result |
|---|---|---|---|---|---|
| 2026-11-28 11:33-12:02 | 65414135 | 1 | 29:03 | QUDA build (148 s) + install; QUDA staggered tests 1 & 4 GPU (overlap steps); OpenStaPLE toolchain reproducer + diagnostics (overlap steps) | build OK, all QUDA tests pass; nv24.5 OpenStaPLE failure reproduced |
