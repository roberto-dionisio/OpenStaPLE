#!/bin/bash
#SBATCH -A INF26_npqcd
#SBATCH -p boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time 00:15:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=4
#SBATCH --mem=240000
#SBATCH --job-name=qs_sigma
#SBATCH --output=/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs/quda_solver/logs/sigma_%j.out
# Phase 4.1 WIP: Sigma' from QUDA solves + shim outer product + phases vs tests/reference sigma_prime
module purge > /dev/null 2>&1
module load profile/base gcc/12.2.0 nvhpc/24.5 hpcx-mpi/2.19 > /dev/null 2>&1
export QUDA_RESOURCE_PATH=/leonardo_work/INF26_npqcd/rdionisi/quda/tunecache
REPO=/leonardo_scratch/large/userexternal/rdionisi/benchmark/wt-solver
BIN=$REPO/build_quda_r1/src/quda_ref_check
REF=/leonardo_scratch/large/userexternal/rdionisi/benchmark/reference_data
echo "git $(git -C $REPO rev-parse --short HEAD), $(date -u +%FT%TZ)"
run () { local n=$1; shift; echo "######## [$n ranks] $*"; srun -n $n --ntasks-per-node=$n -c 8 --gres=gpu:4 $BIN "$@" 2>&1 | grep -E "Sigma|SUMMARY|ERROR|rror"; }
run 1 $REF/L8_b3.750_charged/1r --no-gauge --sigma --verbosity 0
run 2 $REF/L8_b3.750_charged/1r --no-gauge --sigma --verbosity 0
run 1 $REF/L24_b3.750_conf7000/1r --no-gauge --sigma --verbosity 0
echo "done $(date -u +%FT%TZ)"
