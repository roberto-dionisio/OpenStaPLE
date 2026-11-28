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
#SBATCH --job-name=qs_p22a
#SBATCH --output=/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs/quda_solver/logs/p22a_%j.out
# Phase 2.2: device-pointer spinors/gauge tests, reliable_delta sweep, trajectories with device spinors (double, single).
module purge > /dev/null 2>&1
module load profile/base gcc/12.2.0 nvhpc/24.5 hpcx-mpi/2.19 > /dev/null 2>&1
export QUDA_RESOURCE_PATH=/leonardo_work/INF26_npqcd/rdionisi/quda/tunecache
REPO=/leonardo_scratch/large/userexternal/rdionisi/benchmark/wt-solver
R=/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs/quda_solver
J=$SLURM_JOB_ID
echo "git $(git -C $REPO rev-parse --short HEAD), $(date -u +%FT%TZ)"
t1 () { local d=$1 tag=$2; shift 2; (cd $R/$d && OSP_TEST_DEVICE_GAUGE=1 srun -n 1 -c 8 --gres=gpu:4 $REPO/build_quda_r1/src/quda_solver_test input "$@" > $R/logs/${d}_${tag}_$J.log 2>&1; echo "$d $tag exit $? $(grep SUMMARY $R/logs/${d}_${tag}_$J.log)"); }
# 1 GPU tests on 4 GPUs at once: rdelta 0.1 (+device gauge), 0.01, 0.3, random charged conf
t1 conf_r1 rd0.1 2 0.1 & t1 conf_r1_g1 rd0.01 2 0.01 & t1 conf_r1_g2 rd0.3 2 0.3 & t1 rnd_r1 rd0.1 1 0.1 & wait
(cd $R/conf_r4 && OSP_TEST_DEVICE_GAUGE=1 srun -n 4 --ntasks-per-node=4 -c 8 --gres=gpu:4 $REPO/build_quda_r4/src/quda_solver_test input 2 > $R/logs/conf_r4_dev_$J.log 2>&1; echo "conf_r4 exit $? $(grep SUMMARY $R/logs/conf_r4_dev_$J.log)")
# trajectories: device spinors double / single, 1 GPU (concurrent on GPUs 3) then 4 GPU
for T in dev mix; do sed -i "s/^device_choice .*/device_choice                 $([ $T = dev ] && echo 2 || echo 3)/" $R/prof_r1_q1_$T/input; done
for T in dev mix; do (cd $R/prof_r1_q1_$T && srun -n 1 -c 8 --gres=gpu:4 $REPO/build_quda_r1/src/main input > out.txt 2>&1; echo "prof_r1_q1_$T exit $? $(date -u +%T)") & done; wait
for T in dev mix; do (cd $R/prof_r4_q1_$T && srun -n 4 --ntasks-per-node=4 -c 8 --gres=gpu:4 $REPO/build_quda_r4/src/main input > out.txt 2>&1; echo "prof_r4_q1_$T exit $? $(date -u +%T)"); done
echo "done $(date -u +%FT%TZ)"
