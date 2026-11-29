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
#SBATCH --job-name=qs_ff
#SBATCH --output=/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs/quda_solver/logs/ff_%j.out
# Phase 4.1 WIP: 2 trajectories 24^4 (double solves) QudaFermionForce 0 vs 1, 1 GPU (concurrent) and 4 GPU
module purge > /dev/null 2>&1
module load profile/base gcc/12.2.0 nvhpc/24.5 hpcx-mpi/2.19 > /dev/null 2>&1
export QUDA_RESOURCE_PATH=/leonardo_work/INF26_npqcd/rdionisi/quda/tunecache
REPO=/leonardo_scratch/large/userexternal/rdionisi/benchmark/wt-solver
R=/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs/quda_solver
echo "git $(git -C $REPO rev-parse --short HEAD), $(date -u +%FT%TZ)"
for D in prof_r1_q1_ff0 prof_r1_q1_ff1; do (cd $R/$D && srun -n 1 -c 8 --gres=gpu:4 $REPO/build_quda_r1/src/main input > out.txt 2>&1; echo "$D exit $?") & done; wait
for D in prof_r4_q1_ff0 prof_r4_q1_ff1; do (cd $R/$D && srun -n 4 --ntasks-per-node=4 -c 8 --gres=gpu:4 $REPO/build_quda_r4/src/main input > out.txt 2>&1; echo "$D exit $?"); done
for D in prof_r1_q1_ff0 prof_r1_q1_ff1 prof_r4_q1_ff0 prof_r4_q1_ff1; do echo "$D $(grep -a '^GAS' $R/$D/md_diagnostics* | awk '{printf " %+.10f", $14}') MD: $(grep -a '^MDTIME' $R/$D/md_diagnostics* | awk '{printf " %s", $2}')"; done
echo "done $(date -u +%FT%TZ)"
