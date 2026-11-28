#!/bin/bash
# Generates the small 8^4 reference configuration for tests/reference: production algorithm and action
# (TLSM, beta 3.75, 2 stout rho 0.15, N_f = 2+1 with the new_LCP masses), cold start (EpsGen 0.25),
# 80 trajectories (10 without Metropolis), 1 GPU, build_reg8_1r (LOC 8^4), default maps x0 y1 z2 t3.
# Output: runs/conf8/therm/stored_conf.* and save_conf; the last stored conf is the reference.
# usage: sbatch tests/reference/job_therm8.sh
#SBATCH -A INF26_npqcd
#SBATCH -p boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time 00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=60000
#SBATCH --job-name=ref_th8
#SBATCH --output=/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs/conf8/logs/%x_%j.out
#SBATCH --error=/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs/conf8/logs/%x_%j.err
REPO=/leonardo_scratch/large/userexternal/rdionisi/benchmark/OpenStaPLE
D=/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs/conf8/therm
module load /leonardo/home/userexternal/ecalore0/nvidia/hpc_sdk/modulefiles/nvhpc/20.9
export LD_LIBRARY_PATH=/leonardo/home/userexternal/ecalore0/nvidia/hpc_sdk/Linux_x86_64/20.9/comm_libs/openmpi/openmpi-3.1.5/lib:$LD_LIBRARY_PATH
export PGI_ACC_BUFFERSIZE=$((576*8*8*8*12))
rm -rf $D; CONF=none $REPO/tests/baseline/make_run.sh $D 1 80 1500 0 777 8 8 8 8 > /dev/null
sed -i -e "s/^ThermNtraj .*/ThermNtraj                    10/" -e "s/^StoreConfInterval .*/StoreConfInterval             20/" \
       -e "s/^xmap .*/xmap                          0/" -e "s/^ymap .*/ymap                          1/" \
       -e "s/^zmap .*/zmap                          2/" -e "s/^tmap .*/tmap                          3/" $D/input
cp $REPO/build_reg8_1r/tools/rgen $D/
cd $D && timeout 1650 $REPO/build_reg8_1r/src/main input > out.txt 2> err.txt; echo "exit $?"
ls $D | grep -E "stored_conf|save_conf"; tail -3 $D/gauge_obs*
