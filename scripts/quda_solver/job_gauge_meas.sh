#!/bin/bash
#SBATCH -A INF26_npqcd
#SBATCH -p boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time 00:20:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=4
#SBATCH --mem=240000
#SBATCH --job-name=qs_gmeas
#SBATCH --output=/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs/quda_solver/logs/gmeas_%j.out
# Phase 3a step 1: QUDA gauge force vs reference gauge forces (TLSM 24^4, TLSM charged 8^4, DBW2 8^4) and
# timings of computeGaugeForceQuda / updateGaugeFieldQuda / momActionQuda, recon 18 and 12, 1 and 4 GPUs.
module purge > /dev/null 2>&1
module load profile/base gcc/12.2.0 nvhpc/24.5 hpcx-mpi/2.19 > /dev/null 2>&1
export QUDA_RESOURCE_PATH=/leonardo_work/INF26_npqcd/rdionisi/quda/tunecache
REPO=/leonardo_scratch/large/userexternal/rdionisi/benchmark/wt-solver
BIN=$REPO/build_quda_r1/src/quda_ref_check
REF=/leonardo_scratch/large/userexternal/rdionisi/benchmark/reference_data
echo "git $(git -C $REPO rev-parse --short HEAD), $(date -u +%FT%TZ)"
run () { local n=$1; shift; echo "######## [$n ranks] $*"; srun -n $n --ntasks-per-node=$n -c 8 --gres=gpu:4 $BIN "$@" 2>&1 | grep -E "====|gauge force|timing|SUMMARY|ERROR"; }
for D in L24_b3.750_conf7000 L8_b3.750_charged L8_b3.750_charged_DBW2; do
  for n in 1 4; do run $n $REF/$D/1r --gauge-only --nrep 2 --verbosity 0; done
done
echo "done $(date -u +%FT%TZ)"
