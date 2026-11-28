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
#SBATCH --job-name=quda_build
#SBATCH -o /leonardo_work/INF26_npqcd/rdionisi/quda/logs/%x_%j.out
# Incremental QUDA build + install (configure first on the login node with quda_configure.sh).
# The allocation is then held (HOLD=1, default) so that GPU test steps can be run inside it with
#   srun --jobid=<id> --overlap -n1 --gres=gpu:1 ...
# Resubmit if the build did not finish: ninja continues where it stopped.
SCRIPTDIR=/leonardo_scratch/large/userexternal/rdionisi/benchmark/OpenStaPLE/scripts/leonardo
source ${SCRIPTDIR}/quda_env.sh
date -u; hostname; nvidia-smi -L
cd ${QUDA_BUILD}
T0=$(date +%s)
# leave ~2 min for install/cleanup; ninja resumes next time
timeout $(( 25*60 )) ninja -j32 -k 0 2>&1 | tee -a ${QUDA_BUILD}/build.log | grep -vE "^\[[0-9]+/[0-9]+\] Building" 
rc=${PIPESTATUS[0]}
echo "ninja exit code: $rc   build wall: $(( $(date +%s) - T0 )) s"
if [ "$rc" = 0 ]; then
  ninja install > ${QUDA_BUILD}/install.log 2>&1 && echo "INSTALL OK -> ${QUDA_INSTALL}" || echo "INSTALL FAILED"
fi
ninja -n | tail -1
date -u
if [ "${HOLD:-1}" = 1 ]; then
  echo "holding allocation for overlap steps"; sleep $(( 29*60 - ($(date +%s) - T0) ))
fi
