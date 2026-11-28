#!/bin/bash
# Independent validation of the QUDA multishift port (wip/quda-solver), 2 nodes:
#   node0 (4 GPUs, 24^4 Phase-0 setup, conf 7000, seed 12345, no cooling, 8 traj):
#     a)  build q4 (--with-quda), UseQuda 0                     -> vs old-stack Phase 0 (job 65414300, 4gpu_nomeas)
#     b1) build q4, UseQuda 1, QudaSloppyPrecision 0 (double)
#     b2) build q4, UseQuda 1, QudaSloppyPrecision 1 (single)
#     c)  build n4 (same stack, no --with-quda), 3 traj        -> must be bit-identical to the first 3 traj of a)
#   node1 (1 GPU each, concurrent; 24^4 NRANKS_D3=1, build q1): UseQuda 0 / 1 double / 1 single, 8 traj
# Source tree and builds: runs/qsolver_val/src (git archive wip/quda-solver + toolchain fixes, see SOURCE).
# usage: sbatch tests/quda/job_solver_val.sh
#SBATCH -A INF26_npqcd
#SBATCH -p boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time 00:30:00
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=4
#SBATCH --mem=240000
#SBATCH --job-name=qs_val
#SBATCH --output=/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs/qsolver_val/logs/%x_%j.out
#SBATCH --error=/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs/qsolver_val/logs/%x_%j.err
module purge > /dev/null 2>&1
module load profile/base gcc/12.2.0 nvhpc/24.5 hpcx-mpi/2.19 > /dev/null 2>&1
REPO=/leonardo_scratch/large/userexternal/rdionisi/benchmark/OpenStaPLE
V=/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs/qsolver_val
T=$V/src
TUNE=/leonardo_work/INF26_npqcd/rdionisi/quda/tunecache
export PGI_ACC_BUFFERSIZE=$((576*24*24*24*(2*2+32))) NVCOMPILER_ACC_BUFFERSIZE=$((576*24*24*24*(2*2+32)))
NODES=($(scontrol show hostnames $SLURM_JOB_NODELIST))
JR=$V/job_$SLURM_JOB_ID; mkdir -p $JR
echo "job $SLURM_JOB_ID nodes ${NODES[*]} start $(date -u +%FT%TZ) source: $(cat $T/SOURCE)"

mk () { # dir nranks ntraj maxrun usequda sloppy
	$REPO/tests/baseline/make_run.sh $1 $2 $3 $4 0 12345 > /dev/null
	sed -i "/^InverterTricks/a UseQuda                       $5\nQudaSloppyPrecision           $6\nQudaVerbosity                 1" $1/input
	mkdir -p $1/tunecache; cp $TUNE/* $1/tunecache/ 2>/dev/null; true
}
run4 () { # dir build
	local d=$1 b=$2
	(cd $d && QUDA_RESOURCE_PATH=$d/tunecache srun -N1 -n4 -w ${NODES[0]} --ntasks-per-node=4 -c8 --gres=gpu:4 --mem=200G --exact \
		timeout 900 $T/build_$b/src/main input > out.txt 2> err.txt)
	echo "   $(basename $d) [4 GPU, $b] exit $? $(date -u +%T)"
}
run1 () { # dir build
	local d=$1 b=$2
	(cd $d && QUDA_RESOURCE_PATH=$d/tunecache srun -N1 -n1 -w ${NODES[1]} -c8 --gres=gpu:1 --mem=55G --exact \
		timeout 1500 $T/build_$b/src/main input > out.txt 2> err.txt)
	echo "   $(basename $d) [1 GPU, $b] exit $? $(date -u +%T)"
}
mk $JR/r4_q0 4 8 420 0 0; mk $JR/r4_q1d 4 8 420 1 0; mk $JR/r4_q1s 4 8 420 1 1; mk $JR/r4_noquda 4 3 200 0 0
mk $JR/r1_q0 1 8 800 0 0; mk $JR/r1_q1d 1 8 800 1 0; mk $JR/r1_q1s 1 8 800 1 1
sed -i "/^UseQuda/d;/^QudaSloppyPrecision/d;/^QudaVerbosity/d" $JR/r4_noquda/input   # plain input for the plain build
( run4 $JR/r4_q0 q4; run4 $JR/r4_q1d q4; run4 $JR/r4_q1s q4; run4 $JR/r4_noquda n4 ) &
( run1 $JR/r1_q0 q1 & run1 $JR/r1_q1d q1 & run1 $JR/r1_q1s q1 & wait ) &
wait
for d in $JR/r*; do echo "$(basename $d): $(grep -h -E '^MDTIME|^TOTTIME' $d/md_diagnostics.dat* 2>/dev/null | tr '\n' ' ' | cut -c1-400)"; done
echo "end $(date -u +%FT%TZ)"
