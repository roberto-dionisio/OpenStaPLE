#!/bin/bash
# Run OpenStaPLE (nvhpc 24.5 + HPC-X 2.19 build) with 4 ranks on one node, inside an allocation:
#   JOBID=<id> ostaple_run4_nv245.sh <rundir> <exe> [timeout_s]
# One srun step (default MPI plugin pmix_v3); device = rank % NProcPerNode (input).
D=$1; EXE=$2; TO=${3:-600}
cd $D
srun ${JOBID:+--jobid=$JOBID} --overlap -n 4 --ntasks-per-node=4 -c 8 --gres=gpu:4 bash -c "
  module purge >/dev/null 2>&1; module load profile/base nvhpc/24.5 hpcx-mpi/2.19 >/dev/null 2>&1
  export PGI_ACC_BUFFERSIZE=$((576*24*24*24*(2*2+32)))
  exec timeout $TO $EXE input" > out.txt 2> err.txt
echo "exit $? $(date -u +%T)"
