# OpenStaPLE → QUDA optimisation project

## Goal

Cut the node-hours OpenStaPLE needs for production RHMC runs on Leonardo Booster
(4× A100 64 GB per node, InfiniBand), and make it scale across many nodes and GPUs.
Three ways to get there:

1. **Use QUDA** for the expensive parts: the staggered Dirac operator, the multi-shift CG
   for RHMC, the fermion force outer products, the gauge force, link/momentum updates and,
   where it helps, smearing and gradient flow.
2. **4D domain decomposition** through QUDA's comms grid. Today OpenStaPLE splits the
   lattice along one dimension only (`NRANKS_D3`), with the geometry fixed at compile time.
3. **Remove bloat**: dead code, duplicate debug tools and OpenACC paths that QUDA has
   replaced. Make the lattice geometry a runtime setting.

Physics results must not change. Speed never justifies a wrong answer.

## Hard rules

- Work on branch `quda-port`. Never force-push. Never rewrite history on `master`/`main`.
  Never delete the user's run data or configurations.
- **Commit after every finished unit of work** (one kernel ported, one test passing,
  one benchmark recorded). Use small commits with clear messages. A session can stop at any
  moment when credits run out, and uncommitted work is lost.
- **Don't guess the QUDA API.** Before calling a QUDA function, read its declaration in
  `quda/include/quda.h` (and `enum_quda.h`, the `QudaGaugeParam`/`QudaInvertParam` structs)
  in the QUDA version we actually build. Write down what you relied on in `docs/QUDA_NOTES.md`.
- **GPU work goes through SLURM.** Login nodes have no GPUs. Don't run heavy builds or tests
  on login nodes beyond a short compile. Use `sbatch` with the account and partition in
  "Cluster settings" below.
- **Compute budget:** never submit a job above the per-job limit below. Never let total
  node-hours in one session go over the session limit without asking the user first.
  Log every job (id, nodes, wall time, purpose) in `BENCHMARKS.md`.
- Keep secrets, tokens and account passwords out of the repo.
- If something needs a decision only the user can make (a physics choice, dropping a
  feature, a big budget spend), write it under "Open questions" in `PROGRESS.md`. Ask it if
  the user is present. If not, keep working on something else.

## Cluster settings

```
SLURM_ACCOUNT      = INF26_npqcd
PARTITION          = boost_usr_prod
QOS                = boost_qos_dbg   # use it for everything (normal queue is very slow).
                                     # Limits: 30 min, <= 8 nodes / 32 GPUs,
                                     # <= 2 RUNNING and <= 4 SUBMITTED jobs per user.
PER_JOB_MAX        = 8 nodes, 30 min
SESSION_MAX        = no hard cap (user, 2026-11-28: "as many as we want, especially on the
                     debug queue"); still log every job.
MODULES (old, production-proven, correct physics):
                     module load /leonardo/home/userexternal/ecalore0/nvidia/hpc_sdk/modulefiles/nvhpc/20.9
                     MPI = .../hpc_sdk/Linux_x86_64/20.9/comm_libs/openmpi/openmpi-3.1.5
                     build/script_compile_Open_StaPLE_leo.sh
MODULES (current Leonardo stack, NOT yet validated for OpenStaPLE, see PROGRESS.md):
                     module load profile/base nvhpc/24.5 hpcx-mpi/2.19
                     build/script_compile_Open_StaPLE_leo_nvhpc24.sh
                     also available: nvhpc/25.11, hpcx-mpi/2.25.1, cuda/12.2|12.3|12.6,
                     gcc/12.2.0, openmpi/4.1.6--gcc--12.2.0-cuda-12.2, cmake/3.27.9|4.1.2, ninja/1.11.1
QUDA_SRC_DIR       = /leonardo_work/INF26_npqcd/rdionisi/quda/src   (develop @ af7e150, local branch openstaple-pin)
QUDA_INSTALL_DIR   = /leonardo_work/INF26_npqcd/rdionisi/quda-install
                     ($WORK = /leonardo_work/INF26_npqcd is the shared project area; stay in rdionisi/)
SESSION_END_UTC    = 2026-11-29 20:00 UTC (weekly limit resets Sun 21:00 CET).
                     The 5-hour usage window resets 15:40 CET (14:40 UTC) on 2026-11-28, so the
                     session can be cut off at any time before that: commit often.
```

Typical SLURM header:
```
#SBATCH -A INF26_npqcd
#SBATCH -p boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time 00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=4
#SBATCH --mem=240000
```
`export PGI_ACC_BUFFERSIZE=...` is used by the production scripts (see the user's sbatchers).

## Session protocol (weekly window)

1. **Start:** run `date -u`. Read `CLAUDE.md`, `PROGRESS.md`, `git log --oneline -20` and
   `squeue --me`, so you pick up any jobs still running from last time. Collect results of
   finished jobs first.
2. **Plan:** choose the next tasks from the task list in `PROGRESS.md` that fit the time left.
   Prefer tasks that can finish and be committed inside the window.
3. **Work:** check `date -u` regularly (at least every 20 minutes and before starting any
   long step).
4. **Wind-down at `SESSION_END_UTC` minus 20 min:** start no new work. Tell teammates to stop
   and report. Commit everything that builds and passes its tests. Put half-finished work on a
   `wip/<topic>` branch or behind a clear `TODO(next-session)`. Then update `PROGRESS.md`
   (done with hashes; jobs queued/running; exact next step per task; open questions). Then push.
5. **Hard stop at `SESSION_END_UTC`.** Leave a short summary for the user.

## Agent team

The lead keeps the plan, assigns work, reviews and merges, and owns `PROGRESS.md`.
Each teammate has one clear area and owns its files, so two agents never edit the same
file at once. Roles: Auditor/architect (`docs/ARCHITECTURE.md`, `docs/QUDA_NOTES.md`);
QUDA build & integration (build system, `src/Quda/`); Solver & fermion force (RHMC/fermion
files); Gauge action & MD (gauge force, rectangles, integrator, stouting); Comms & cleanup
(`src/Mpi/`, build, dead code — only after validator sign-off); Validator (`tests/`,
`BENCHMARKS.md`, never the author of the code under test).

## Phases

0. Baseline (no code changes) → `BENCHMARKS.md`.
1. QUDA build (pinned), QUDA staggered tests on 1 GPU and 1 node; `QUDA_RESOURCE_PATH`
   persistent; recipe in `docs/BUILD_LEONARDO.md`.
2. Solver: multi-shift CG via QUDA, agreement to solver tolerance; mixed precision.
3. Forces and MD on QUDA / custom CUDA, fields resident on GPU; element-wise force checks
   ~1e-12, reversibility, ⟨exp(−ΔH)⟩ = 1, ΔH ∝ dt^order.
4. Multi-node scaling on QUDA's 4D comms grid.
5. Cleanup (OpenACC paths, debug tools, compile-time geometry), simpler build, README.
6. Physics validation: old vs new ensembles agree within errors; final speed-up.

## Correctness checks after any change to the physics path

- Regression suite passes
- Dirac operator: |D_new ψ − D_old ψ| / |D_old ψ| < 1e-13 (double)
- Solver: true residual within the requested tolerance for every shift
- Forces: element-wise agreement with the old code
- MD: reversibility, ⟨exp(−ΔH)⟩ ≈ 1, ΔH scaling with step size
- Same results on 1 GPU vs N GPUs (to round-off)

## Files the project keeps up to date

- `PROGRESS.md` — task list, status, next steps, open questions (the handoff between sessions)
- `BENCHMARKS.md` — every job and timing, baseline vs new
- `docs/ARCHITECTURE.md`, `docs/QUDA_NOTES.md`, `docs/BUILD_LEONARDO.md`
