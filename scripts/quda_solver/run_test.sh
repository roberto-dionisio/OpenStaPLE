#!/bin/bash
# usage: JOBID=<id> scripts/quda_solver/run_test.sh <nranks> <conf|rnd> [extra args to quda_solver_test]
# Runs build_quda_r<nranks>/src/quda_solver_test in runs/quda_solver/<kind>_r<nranks> as an srun step
# of the held allocation; log in runs/quda_solver/logs/.
NR=$1; KIND=$2; shift 2
REPO=$(cd "$(dirname "$0")/../.." && pwd)
RUNS=/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs/quda_solver
module purge > /dev/null 2>&1
module load profile/base gcc/12.2.0 nvhpc/24.5 hpcx-mpi/2.19 > /dev/null 2>&1
export QUDA_RESOURCE_PATH=/leonardo_work/INF26_npqcd/rdionisi/quda/tunecache
BIN=${BIN:-$REPO/build_quda_r$NR/src/quda_solver_test}
mkdir -p $RUNS/logs
LOG=$RUNS/logs/${KIND}_r${NR}_${JOBID}_$(date -u +%H%M%S).log
cd $RUNS/${KIND}_r$NR
echo "[$(date -u +%FT%TZ)] job $JOBID: $NR ranks, $KIND, $BIN $*, git $(git -C $REPO rev-parse --short HEAD)" | tee $LOG
srun --jobid=$JOBID --overlap -n $NR --ntasks-per-node=$NR -c 8 --gres=gpu:4 $BIN input "$@" >> $LOG 2>&1
RC=$?
echo "[$(date -u +%FT%TZ)] exit $RC" | tee -a $LOG
grep -E "PASS|FAIL|SUMMARY|ERROR|error" $LOG | grep -v "^  *--" | tail -60
echo "log: $LOG"
