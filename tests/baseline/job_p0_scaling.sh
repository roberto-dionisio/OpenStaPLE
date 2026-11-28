#!/bin/bash
# Phase 0 baseline, job 3 (2 nodes x 4 GPUs), old stack: scaling references, measurements (cooling) off.
#  phase A (concurrent):  node0: 24^4 on 1 GPU (build_24c24_1r) and on 2 GPUs (build_24c24_2r)
#                         node1: 24^3x32 (finita_taglia/L24_T32_b3.86847 setup) on 4 GPUs (build_24c32_4r, LOC_N3=8)
#  phase C:               profiles of 24^4 on 4 GPUs (PGI_ACC_TIME on node0, nsys 2023.2 on node1)
#  phase B (last):        24^3x32 on 8 GPUs = 2 nodes (build_24c32_8r, LOC_N3=4), inter-node
# usage: sbatch tests/baseline/job_p0_scaling.sh
#SBATCH -A INF26_npqcd
#SBATCH -p boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time 00:30:00
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=4
#SBATCH --mem=240000
#SBATCH --job-name=p0_scal
#SBATCH --output=/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs/baseline_24c24/logs/%x_%j.out
#SBATCH --error=/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs/baseline_24c24/logs/%x_%j.err

REPO=/leonardo_scratch/large/userexternal/rdionisi/benchmark/OpenStaPLE
RUNS=/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs
module load /leonardo/home/userexternal/ecalore0/nvidia/hpc_sdk/modulefiles/nvhpc/20.9
MPIBIN=/leonardo/home/userexternal/ecalore0/nvidia/hpc_sdk/Linux_x86_64/20.9/comm_libs/openmpi/openmpi-3.1.5
export LD_LIBRARY_PATH=$MPIBIN/lib:$LD_LIBRARY_PATH
MPIRUN="$MPIBIN/bin/mpirun --mca btl_openib_warn_no_device_params_found 0"
NODES=($(scontrol show hostnames $SLURM_JOB_NODELIST))
JR=$RUNS/baseline_24c24/job_$SLURM_JOB_ID; mkdir -p $JR
echo "job $SLURM_JOB_ID nodes ${NODES[*]} start $(date -u +%FT%TZ) git $(git -C $REPO rev-parse --short HEAD)"
NOSLURM='env $(env | grep -o "^SLURM_[A-Z0-9_]*" | sed "s/^/-u /")'   # local (fork) mpirun inside an srun step

# 24^4, 1 GPU and 2 GPUs on node0
export PGI_ACC_BUFFERSIZE=$((576*24*24*24*(2*2+32)))
$REPO/tests/baseline/make_run.sh $JR/1gpu_nomeas 1 2 600 0 12345 > /dev/null
$REPO/tests/baseline/make_run.sh $JR/2gpu_nomeas 2 3 600 0 12345 > /dev/null
cp $REPO/build_24c24_1r/tools/rgen $JR/1gpu_nomeas/; cp $REPO/build_24c24_1r/tools/rgen $JR/2gpu_nomeas/
echo "== A: 24^4 1gpu, 2gpu (node0); 24^3x32 4gpu (node1)   $(date -u +%T)"
srun -N1 -n1 -w ${NODES[0]} -c8 --gres=gpu:1 --mem=60G --exact bash -c \
	"cd $JR/1gpu_nomeas; exec timeout 840 $REPO/build_24c24_1r/src/main input > out.txt 2> err.txt" &
srun -N1 -n1 -w ${NODES[0]} -c16 --gres=gpu:2 --mem=120G --exact bash -c \
	"cd $JR/2gpu_nomeas; exec $NOSLURM timeout 840 $MPIRUN -np 2 -x PGI_ACC_BUFFERSIZE -x LD_LIBRARY_PATH $REPO/build_24c24_2r/src/main input > out.txt 2> err.txt" &
# 24^3x32 (tmap=3 is the parallel direction), 4 GPUs on node1
REF32=$RUNS/baseline_24c32/ref
for n in 4 8; do
	[ $n = 4 ] && nt=4 mt=600 || nt=3 mt=450
	REF=$REF32 CONF=$REF32/stored_conf.51600 $REPO/tests/baseline/make_run.sh $JR/24c32_${n}gpu_nomeas $n $nt $mt 0 12345 > /dev/null
	cp $REPO/build_24c32_${n}r/tools/rgen $JR/24c32_${n}gpu_nomeas/
done
P32=$((576*24*24*24*(2*2+32)))   # as in finita_taglia/L24_T32_b3.86847/sbatcher.sh
srun -N1 -n1 -w ${NODES[1]} -c32 --gres=gpu:4 --mem=230G --exact bash -c \
	"cd $JR/24c32_4gpu_nomeas; export PGI_ACC_BUFFERSIZE=$P32; exec $NOSLURM timeout 840 $MPIRUN -np 4 -x PGI_ACC_BUFFERSIZE -x LD_LIBRARY_PATH $REPO/build_24c32_4r/src/main input > out.txt 2> err.txt" &
wait
echo "   A done $(date -u +%T)"
# phase C: profiles of the 24^4 4-GPU run (2 trajectories, no cooling), both nodes in parallel
#   node0: PGI_ACC_TIME=1 with the SDK CUPTI on LD_LIBRARY_PATH (without it kernels are timed on the host)
#   node1: Nsight Systems 2023.2 (cuda/12.2 module; the SDK 20.9 nsys 2020.3 records no CUDA data with driver 535)
echo "== C: 24^4 4gpu profiles (node0 PGI_ACC_TIME, node1 nsys 2023.2)   $(date -u +%T)"
CUPTI=/leonardo/home/userexternal/ecalore0/nvidia/hpc_sdk/Linux_x86_64/20.9/cuda/11.0/extras/CUPTI/lib64
NSYS=/leonardo/prod/opt/compilers/cuda/12.2/none/bin/nsys
export PGI_ACC_BUFFERSIZE=$((576*24*24*24*(2*2+32)))
for p in acctime nsys; do
	$REPO/tests/baseline/make_run.sh $JR/4gpu_$p 4 2 200 0 12345 > /dev/null; cp $REPO/build_24c24_4r/tools/rgen $JR/4gpu_$p/
done
srun -N1 -n1 -w ${NODES[0]} -c32 --gres=gpu:4 --mem=230G --exact bash -c \
	"cd $JR/4gpu_acctime; export LD_LIBRARY_PATH=$CUPTI:\$LD_LIBRARY_PATH; exec $NOSLURM timeout 400 $MPIRUN -np 4 -x PGI_ACC_BUFFERSIZE -x LD_LIBRARY_PATH $REPO/tests/baseline/acc_time_rank0.sh $REPO/build_24c24_4r/src/main input > out.txt 2> err.txt" &
srun -N1 -n1 -w ${NODES[1]} -c32 --gres=gpu:4 --mem=230G --exact bash -c \
	"cd $JR/4gpu_nsys; exec $NOSLURM timeout 400 $MPIRUN -np 4 -x PGI_ACC_BUFFERSIZE -x LD_LIBRARY_PATH $NSYS profile -t cuda,openacc,mpi,nvtx --mpi-impl=openmpi -s none --cpuctxsw=none -o prof_r%q{OMPI_COMM_WORLD_RANK} -f true $REPO/build_24c24_4r/src/main input > out.txt 2> err.txt" &
wait
echo "   C done $(date -u +%T)"

echo "== B: 24^3x32 8gpu (2 nodes)   $(date -u +%T)"
cd $JR/24c32_8gpu_nomeas
export PGI_ACC_BUFFERSIZE=$P32
timeout 600 $MPIRUN --mca btl_base_verbose 30 -np 8 --host ${NODES[0]}:4,${NODES[1]}:4 --mca plm_slurm_args "--gres=gpu:4 --cpus-per-task=32 --mem=230G" \
	-x PGI_ACC_BUFFERSIZE -x LD_LIBRARY_PATH -x PATH $REPO/build_24c32_8r/src/main input > out.txt 2> err.txt
echo "   B exit $? $(date -u +%T)"
for d in $JR/*_nomeas; do echo "$(basename $d): $(grep -h -E '^MDTIME|^TOTTIME' $d/md_diagnostics.dat* 2>/dev/null | tr '\n' ' ')"; done
echo "end $(date -u +%FT%TZ)"
