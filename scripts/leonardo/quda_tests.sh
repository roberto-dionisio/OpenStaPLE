#!/bin/bash
# QUDA staggered dslash + invert tests. Driver: launches one srun step per test (with PMIx a second
# MPI_Init inside the same step fails), either inside a batch job or from the login node into a held
# allocation:   JOBID=<id> bash quda_tests.sh <nranks>       (nranks = 1, 2, 4 on one node; 8 = 2 nodes)
# Grid for 4 ranks: 1x1x2x2.  Local lattice per GPU: DIM (default 24^4, weak scaling).
NR=${1:-1}
source /leonardo_scratch/large/userexternal/rdionisi/benchmark/OpenStaPLE/scripts/leonardo/quda_env.sh > /dev/null 2>&1
# installed tests miss libquda_test.so (QUDA installs it only with BUILD_SHARED_LIBS): run from the build tree
B=${QUDA_BUILD}/tests
case $NR in 1) GRID="1 1 1 1";; 2) GRID="1 1 1 2";; 4) GRID="1 1 2 2";; 8) GRID="1 2 2 2";; esac
DIM=${DIM:-"24 24 24 24"}
GPN=$(( NR < 4 ? NR : 4 ))
SRUN="srun ${JOBID:+--jobid=$JOBID} --overlap -n $NR --ntasks-per-node=$GPN -c 8 --gres=gpu:$GPN"   # default MPI plugin pmix_v3 (--mpi=pmix picks v5 and the launch times out)
COMMON="--dslash-type staggered --dim $DIM --gridsize $GRID --verbosity summarize"
run () { echo "#### [$NR ranks, grid $GRID, local $DIM] $*"; $SRUN "$@"; echo "#### exit $?"; }
# dslash: double and single, recon 18 and 12 (gtest: checks against the host reference)
for p in double single; do for rc in 18 12; do
  run $B/staggered_dslash_test $COMMON --prec $p --recon $rc --niter 200
done; done
# --nsrc 3: three sequential solves, the test reports mean GFLOPS excluding the first (tuning) solve
# invert: double/double, double/single (mixed), double/half; CG on the even-even normal op
for ps in double single half; do
  run $B/staggered_invert_test $COMMON --prec double --prec-sloppy $ps --recon 18 --recon-sloppy 18 \
      --inv-type cg --solve-type direct-pc --solution-type mat-pc --matpc even-even --tol 1e-10 --niter 10000 --mass 0.01 --nsrc 3
done
# multi-shift CG, 8 shifts (as in RHMC), double and mixed double/single
for ps in double single; do
  run $B/staggered_invert_test $COMMON --prec double --prec-sloppy $ps --recon 18 --recon-sloppy 18 \
      --inv-type cg --solve-type direct-pc --solution-type mat-pc --matpc even-even --tol 1e-10 --niter 10000 --mass 0.01 --nsrc 3 --multishift 8
done
