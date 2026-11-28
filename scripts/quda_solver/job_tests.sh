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
#SBATCH --job-name=qs_tests
#SBATCH --output=/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs/quda_solver/logs/tests_%j.out
# quda_solver_test (OSP vs QUDA vs host reference) on 1/2/4 ranks + Wilson 2 ranks (odd D3_HALO),
# then 1-trajectory HMC with UseQuda 0 vs 1 (same seed) on 1 and 4 GPUs.
module purge > /dev/null 2>&1
module load profile/base gcc/12.2.0 nvhpc/24.5 hpcx-mpi/2.19 > /dev/null 2>&1
export QUDA_RESOURCE_PATH=/leonardo_work/INF26_npqcd/rdionisi/quda/tunecache
REPO=/leonardo_scratch/large/userexternal/rdionisi/benchmark/wt-solver
R=/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs/quda_solver
echo "git $(git -C $REPO rev-parse --short HEAD), $(date -u +%FT%TZ)"
st () { local n=$1 b=$2 d=$3; shift 3; echo "######## [$n ranks] $b in $d $*"; (cd $R/$d && srun -n $n --ntasks-per-node=$n -c 8 --gres=gpu:4 $REPO/build_$b/src/quda_solver_test input "$@" > $R/logs/${d}_${b}_${SLURM_JOB_ID}.log 2>&1); echo "######## exit $?"; grep -E "FAIL|SUMMARY" $R/logs/${d}_${b}_${SLURM_JOB_ID}.log; }
st 1 quda_r1 conf_r1 2
st 2 quda_r2 conf_r2 2
st 4 quda_r4 conf_r4 2
st 2 quda_w2 rnd_r2 1
# HMC: UseQuda 0 vs 1, fresh copies of the start conf and no RNG status file
for N in 1 4; do
  for Q in 0 1; do
    D=$R/hmc_r${N}_q$Q; rm -f $D/rgstatus.bin* $D/*.log.hmc; cp $R/../baseline_24c24/ref/stored_conf.07000 $D/save_conf
  done
done
(cd $R/hmc_r1_q0 && srun -n 1 -c 8 --gres=gpu:4 $REPO/build_quda_r1/src/main input > main_${SLURM_JOB_ID}.log 2>&1; echo "hmc_r1_q0 exit $?") &
(cd $R/hmc_r1_q1 && srun -n 1 -c 8 --gres=gpu:4 $REPO/build_quda_r1/src/main input > main_${SLURM_JOB_ID}.log 2>&1; echo "hmc_r1_q1 exit $?") &
wait
for Q in 0 1; do
  (cd $R/hmc_r4_q$Q && srun -n 4 --ntasks-per-node=4 -c 8 --gres=gpu:4 $REPO/build_quda_r4/src/main input > main_${SLURM_JOB_ID}.log 2>&1; echo "hmc_r4_q$Q exit $?")
done
echo "done $(date -u +%FT%TZ)"
