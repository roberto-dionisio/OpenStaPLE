#!/bin/bash
# Phase 0 baseline, job 1 (1 node, 4 GPUs), old stack (nvhpc 20.9 + OpenMPI 3.1.5):
#  a) hex_smearing_test 2 12345 (single-rank build build_24c24_1r, 1 GPU)
#  b) 24^4 production setup (new_LCP/L24_T24_b3.750), 4 ranks, production measurements (cooling/topology on)
#  c) same, cooling/topology measurements off (pure HMC cost)
#  d) same as c), 2 trajectories under Nsight Systems (SDK 20.9 nsys), per-rank reports
# usage: sbatch tests/baseline/job_p0_4gpu.sh
#SBATCH -A INF26_npqcd
#SBATCH -p boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time 00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=4
#SBATCH --mem=240000
#SBATCH --job-name=p0_4gpu
#SBATCH --output=/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs/baseline_24c24/logs/%x_%j.out
#SBATCH --error=/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs/baseline_24c24/logs/%x_%j.err

REPO=/leonardo_scratch/large/userexternal/rdionisi/benchmark/OpenStaPLE
RUNS=/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs/baseline_24c24
module load /leonardo/home/userexternal/ecalore0/nvidia/hpc_sdk/modulefiles/nvhpc/20.9
MPIBIN=/leonardo/home/userexternal/ecalore0/nvidia/hpc_sdk/Linux_x86_64/20.9/comm_libs/openmpi/openmpi-3.1.5
NSYS=/leonardo/home/userexternal/ecalore0/nvidia/hpc_sdk/Linux_x86_64/20.9/profilers/Nsight_Systems/bin/nsys
export LD_LIBRARY_PATH=$MPIBIN/lib:$LD_LIBRARY_PATH
MPIRUN="$MPIBIN/bin/mpirun --mca btl_openib_warn_no_device_params_found 0"
export PGI_ACC_BUFFERSIZE=$((576*24*24*24*(2*2+32)))   # as in new_LCP/sbatcher.sh
B1=$REPO/build_24c24_1r; B4=$REPO/build_24c24_4r
JR=$RUNS/job_$SLURM_JOB_ID; mkdir -p $JR
echo "job $SLURM_JOB_ID node $(hostname) start $(date -u +%FT%TZ) git $(git -C $REPO rev-parse --short HEAD)"
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv

echo "== a) hex_smearing_test 2 12345   $(date -u +%T)"
mkdir -p $JR/hex_test; cd $JR/hex_test
CUDA_VISIBLE_DEVICES=0 timeout 300 $B1/src/hex_smearing_test 2 12345 > out.txt 2> err.txt; echo "exit $?"
tail -8 out.txt

run4 () { # name ntraj maxrun meascool [prefix...]
	local d=$JR/$1; shift; local nt=$1 mt=$2 mc=$3; shift 3
	$REPO/tests/baseline/make_run.sh $d 4 $nt $mt $mc 12345 > /dev/null
	cp $B4/tools/rgen $d/
	cd $d
	echo "== $(basename $d): ntraj $nt meascool $mc   start $(date -u +%T)"
	timeout $((mt + 240)) $MPIRUN -np 4 -x PGI_ACC_BUFFERSIZE -x LD_LIBRARY_PATH "$@" $B4/src/main input > out.txt 2> err.txt
	echo "   exit $?  end $(date -u +%T)"
	grep -E "TOTTIME|MDTIME |ACCEPTED| D " md_diagnostics.dat* | head -40 | sed 's/^/   /' | grep -E "TOTTIME|MDTIME|ACC"
}
run4 4gpu_meas   8 540 1
run4 4gpu_nomeas 8 480 0
run4 4gpu_nsys   2 240 0 $NSYS profile -t cuda,openacc,nvtx,mpi -s none -o prof_r%q{OMPI_COMM_WORLD_RANK} -f true
echo "end $(date -u +%FT%TZ)"
