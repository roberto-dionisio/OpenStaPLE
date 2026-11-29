#!/bin/bash
#SBATCH -A INF26_npqcd
#SBATCH -p boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time 00:10:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=4
#SBATCH --mem=240000
#SBATCH --job-name=qs_revff
#SBATCH --output=/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs/quda_solver/logs/revff_%j.out
# Phase 4.1 WIP: DoRevTest 1, 24^4, 1 GPU, double solves, QudaFermionForce 0 vs 1 (concurrent on GPUs 0,1)
module purge > /dev/null 2>&1
module load profile/base gcc/12.2.0 nvhpc/24.5 hpcx-mpi/2.19 > /dev/null 2>&1
export QUDA_RESOURCE_PATH=/leonardo_work/INF26_npqcd/rdionisi/quda/tunecache
REPO=/leonardo_scratch/large/userexternal/rdionisi/benchmark/wt-solver
R=/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs/quda_solver
for g in 0 1; do (cd $R/revff_r1_$g && srun -n 1 -c 8 --gres=gpu:4 $REPO/build_quda_r1/src/main input > out.txt 2>&1; echo "revff_r1_$g exit $? $(grep -a 'Reversibility test' out.txt)") & done; wait
echo "done $(date -u +%FT%TZ)"
