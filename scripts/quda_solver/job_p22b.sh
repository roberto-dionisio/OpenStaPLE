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
#SBATCH --job-name=qs_p22b
#SBATCH --output=/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs/quda_solver/logs/p22b_%j.out
# Phase 2.2 final: after the toolchain fixes (no stouting workaround), defaults QudaDeviceSpinors 1 /
# QudaDeviceGauge 1: solver tests 1 and 4 GPU, then 3 production trajectories per variant:
# OSP (q0_fin), QUDA double (q1_fin), QUDA single sloppy (q1_finmix), single sloppy without the
# residual recheck (q1_finnc); 1-GPU variants concurrently on GPUs 0-3, then 4-GPU variants in sequence.
module purge > /dev/null 2>&1
module load profile/base gcc/12.2.0 nvhpc/24.5 hpcx-mpi/2.19 > /dev/null 2>&1
export QUDA_RESOURCE_PATH=/leonardo_work/INF26_npqcd/rdionisi/quda/tunecache
REPO=/leonardo_scratch/large/userexternal/rdionisi/benchmark/wt-solver
R=/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs/quda_solver
J=$SLURM_JOB_ID
echo "git $(git -C $REPO rev-parse --short HEAD), $(date -u +%FT%TZ)"
(cd $R/conf_r1 && srun -n 1 -c 8 --gres=gpu:4 $REPO/build_quda_r1/src/quda_solver_test input 2 > $R/logs/conf_r1_p22b_$J.log 2>&1; echo "conf_r1 exit $? $(grep SUMMARY $R/logs/conf_r1_p22b_$J.log)") &
(cd $R/rnd_r1 && srun -n 1 -c 8 --gres=gpu:4 $REPO/build_quda_r1/src/quda_solver_test input 1 > $R/logs/rnd_r1_p22b_$J.log 2>&1; echo "rnd_r1 exit $? $(grep SUMMARY $R/logs/rnd_r1_p22b_$J.log)") &
wait
(cd $R/conf_r4 && srun -n 4 --ntasks-per-node=4 -c 8 --gres=gpu:4 $REPO/build_quda_r4/src/quda_solver_test input 2 > $R/logs/conf_r4_p22b_$J.log 2>&1; echo "conf_r4 exit $? $(grep SUMMARY $R/logs/conf_r4_p22b_$J.log)")
for V in q0_fin q1_fin q1_finmix q1_finnc; do
  (cd $R/prof_r1_$V && srun -n 1 -c 8 --gres=gpu:4 $REPO/build_quda_r1/src/main input > out.txt 2>&1; echo "prof_r1_$V exit $? $(date -u +%T)") &
done
wait
for V in q0_fin q1_fin q1_finmix q1_finnc; do
  (cd $R/prof_r4_$V && srun -n 4 --ntasks-per-node=4 -c 8 --gres=gpu:4 $REPO/build_quda_r4/src/main input > out.txt 2>&1; echo "prof_r4_$V exit $? $(date -u +%T)")
done
echo "done $(date -u +%FT%TZ)"
