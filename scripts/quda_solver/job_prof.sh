#!/bin/bash
#SBATCH -A INF26_npqcd
#SBATCH -p boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time 00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=4
#SBATCH --mem=240000
#SBATCH --job-name=qs_prof
#SBATCH --output=/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs/quda_solver/logs/prof_%j.out
# 3 production trajectories (24^4) with UseQuda 0/1 on 1 GPU (two concurrent 1-GPU runs on GPUs 2,3) and 4 GPUs.
# usage: sbatch job_prof.sh [tag]   (run dirs runs/quda_solver/prof_r{1,4}_q{0,1}[_tag], scripts/quda_solver/setup_prof.sh)
module purge > /dev/null 2>&1
module load profile/base gcc/12.2.0 nvhpc/24.5 hpcx-mpi/2.19 > /dev/null 2>&1
export QUDA_RESOURCE_PATH=/leonardo_work/INF26_npqcd/rdionisi/quda/tunecache
REPO=/leonardo_scratch/large/userexternal/rdionisi/benchmark/wt-solver
R=/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs/quda_solver
TAG=${1:+_$1}; Q1ONLY=${Q1ONLY:-0}
echo "git $(git -C $REPO rev-parse --short HEAD), tag '$TAG', $(date -u +%FT%TZ)"
for Q in 0 1; do
  [ $Q1ONLY = 1 ] && [ $Q = 0 ] && continue
  (cd $R/prof_r1_q$Q$TAG && srun -n 1 -c 8 --gres=gpu:4 $REPO/build_quda_r1/src/main input > out.txt 2>&1; echo "prof_r1_q$Q$TAG exit $? $(date -u +%T)") &
done
wait
for Q in 0 1; do
  [ $Q1ONLY = 1 ] && [ $Q = 0 ] && continue
  (cd $R/prof_r4_q$Q$TAG && srun -n 4 --ntasks-per-node=4 -c 8 --gres=gpu:4 $REPO/build_quda_r4/src/main input > out.txt 2>&1; echo "prof_r4_q$Q$TAG exit $? $(date -u +%T)")
done
echo "done $(date -u +%FT%TZ)"
