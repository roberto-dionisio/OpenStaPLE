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
#SBATCH --job-name=qs_p3a
#SBATCH --output=/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs/quda_solver/logs/p3a_%j.out
# Phase 3a: quda_solver_test incl. (f) gauge MD vs OSP (1 and 4 ranks), then 3 production trajectories
# QudaGaugeMD 0/1 (single sloppy) on 1 GPU and 4 GPU, and DoRevTest 1 trajectories with QudaGaugeMD 0/1.
module purge > /dev/null 2>&1
module load profile/base gcc/12.2.0 nvhpc/24.5 hpcx-mpi/2.19 > /dev/null 2>&1
export QUDA_RESOURCE_PATH=/leonardo_work/INF26_npqcd/rdionisi/quda/tunecache
REPO=/leonardo_scratch/large/userexternal/rdionisi/benchmark/wt-solver
R=/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs/quda_solver
J=$SLURM_JOB_ID
echo "git $(git -C $REPO rev-parse --short HEAD), $(date -u +%FT%TZ)"
(cd $R/conf_r1 && srun -n 1 -c 8 --gres=gpu:4 $REPO/build_quda_r1/src/quda_solver_test input 1 > $R/logs/conf_r1_p3a_$J.log 2>&1; echo "conf_r1 exit $? $(grep SUMMARY $R/logs/conf_r1_p3a_$J.log)") &
(cd $R/rnd_r1 && srun -n 1 -c 8 --gres=gpu:4 $REPO/build_quda_r1/src/quda_solver_test input 1 > $R/logs/rnd_r1_p3a_$J.log 2>&1; echo "rnd_r1 exit $? $(grep SUMMARY $R/logs/rnd_r1_p3a_$J.log)") &
wait
(cd $R/conf_r4 && srun -n 4 --ntasks-per-node=4 -c 8 --gres=gpu:4 $REPO/build_quda_r4/src/quda_solver_test input 1 > $R/logs/conf_r4_p3a_$J.log 2>&1; echo "conf_r4 exit $? $(grep SUMMARY $R/logs/conf_r4_p3a_$J.log)")
for D in prof_r1_q1_g0 prof_r1_q1_g1 rev_r1_g0 rev_r1_g1; do
  (cd $R/$D && srun -n 1 -c 8 --gres=gpu:4 $REPO/build_quda_r1/src/main input > out.txt 2>&1; echo "$D exit $? $(date -u +%T)") &
done
wait
for D in prof_r4_q1_g0 prof_r4_q1_g1; do
  (cd $R/$D && srun -n 4 --ntasks-per-node=4 -c 8 --gres=gpu:4 $REPO/build_quda_r4/src/main input > out.txt 2>&1; echo "$D exit $? $(date -u +%T)")
done
echo "done $(date -u +%FT%TZ)"
