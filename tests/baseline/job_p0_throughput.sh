#!/bin/bash
# Phase 0 baseline, node throughput test (1 node, 4 GPUs), old stack, 24^4 production setup with production
# measurements (cooling on): since one trajectory on 1 GPU (~47 s MD) is barely slower than on 4 GPUs (~37 s),
# check how many trajectories per node-hour 4 independent streams on 1 GPU each (the user runs 4 streams,
# new_LCP/L24_T24_b3.750/run1..run4) and 2 streams on 2 GPUs each give, compared with 1 stream on 4 GPUs.
#  a) 4 concurrent 1-GPU runs (build_24c24_1r), seeds 1001..1004, 3 trajectories each
#  b) 2 concurrent 2-GPU runs (build_24c24_2r), seeds 2001..2002, 3 trajectories each
# usage: sbatch tests/baseline/job_p0_throughput.sh
#SBATCH -A INF26_npqcd
#SBATCH -p boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time 00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=4
#SBATCH --mem=240000
#SBATCH --job-name=p0_thru
#SBATCH --output=/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs/baseline_24c24/logs/%x_%j.out
#SBATCH --error=/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs/baseline_24c24/logs/%x_%j.err

REPO=/leonardo_scratch/large/userexternal/rdionisi/benchmark/OpenStaPLE
RUNS=/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs
module load /leonardo/home/userexternal/ecalore0/nvidia/hpc_sdk/modulefiles/nvhpc/20.9
MPIBIN=/leonardo/home/userexternal/ecalore0/nvidia/hpc_sdk/Linux_x86_64/20.9/comm_libs/openmpi/openmpi-3.1.5
export LD_LIBRARY_PATH=$MPIBIN/lib:$LD_LIBRARY_PATH
MPIRUN="$MPIBIN/bin/mpirun --mca btl_openib_warn_no_device_params_found 0"
export PGI_ACC_BUFFERSIZE=$((576*24*24*24*(2*2+32)))
NOSLURM='env $(env | grep -o "^SLURM_[A-Z0-9_]*" | sed "s/^/-u /")'
JR=$RUNS/baseline_24c24/job_$SLURM_JOB_ID; mkdir -p $JR
echo "job $SLURM_JOB_ID $(hostname) start $(date -u +%FT%TZ) git $(git -C $REPO rev-parse --short HEAD)"

echo "== a) 4 x 1 GPU   $(date -u +%T)"
for i in 1 2 3 4; do
	$REPO/tests/baseline/make_run.sh $JR/1gpu_s$i 1 3 400 1 100$i > /dev/null; cp $REPO/build_24c24_1r/tools/rgen $JR/1gpu_s$i/
	srun -N1 -n1 -c8 --gres=gpu:1 --mem=55G --exact bash -c \
		"cd $JR/1gpu_s$i; exec timeout 600 $REPO/build_24c24_1r/src/main input > out.txt 2> err.txt" &
done
wait
echo "   a) done $(date -u +%T)"
echo "== b) 2 x 2 GPU   $(date -u +%T)"
for i in 1 2; do
	$REPO/tests/baseline/make_run.sh $JR/2gpu_s$i 2 3 400 1 200$i > /dev/null; cp $REPO/build_24c24_2r/tools/rgen $JR/2gpu_s$i/
	srun -N1 -n1 -c16 --gres=gpu:2 --mem=110G --exact bash -c \
		"cd $JR/2gpu_s$i; exec $NOSLURM timeout 600 $MPIRUN -np 2 -x PGI_ACC_BUFFERSIZE -x LD_LIBRARY_PATH $REPO/build_24c24_2r/src/main input > out.txt 2> err.txt" &
done
wait
echo "   b) done $(date -u +%T)"
for d in $JR/*gpu_s*; do echo "$(basename $d): $(grep -h -E '^MDTIME|^TOTTIME' $d/md_diagnostics.dat* 2>/dev/null | tr '\n' ' ')"; done
echo "end $(date -u +%FT%TZ)"
