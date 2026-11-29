#!/bin/bash
# Phase 3a validation: wip/quda-solver 9f02ba1 (QudaGaugeMD) vs quda-port 81a56a1, both built with
# scripts/quda_solver/build.sh (nvhpc 24.5 + HPC-X, --with-quda). 24^4 Phase-0 setup, seed 12345, no cooling,
# UseQuda 1 single sloppy.
#   node0 (4 GPU, sequential): g0 (QudaGaugeMD 0, 8 traj), g1 (QudaGaugeMD 1, 8 traj), ref (81a56a1, 3 traj)
#   node1 (1 GPU each, concurrent): g0, g1 (8 traj), ref (3 traj), rev (DoRevTest 1, QudaGaugeMD 1)
#SBATCH -A INF26_npqcd
#SBATCH -p boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time 00:30:00
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=4
#SBATCH --mem=240000
#SBATCH --job-name=gaugemd
#SBATCH --output=/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs/gaugemd/logs/%x_%j.out
#SBATCH --error=/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs/gaugemd/logs/%x_%j.err
module purge > /dev/null 2>&1
module load profile/base gcc/12.2.0 nvhpc/24.5 hpcx-mpi/2.19 > /dev/null 2>&1
REPO=/leonardo_scratch/large/userexternal/rdionisi/benchmark/OpenStaPLE
G=/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs/gaugemd
TUNE=/leonardo_work/INF26_npqcd/rdionisi/quda/tunecache
export PGI_ACC_BUFFERSIZE=$((576*24*24*24*36)) NVCOMPILER_ACC_BUFFERSIZE=$((576*24*24*24*36))
NODES=($(scontrol show hostnames $SLURM_JOB_NODELIST))
JR=$G/job_$SLURM_JOB_ID; mkdir -p $JR
echo "job $SLURM_JOB_ID nodes ${NODES[*]} start $(date -u +%FT%TZ)"
mk () { # dir nranks ntraj gaugemd [rev]
	$REPO/tests/baseline/make_run.sh $1 $2 $3 900 0 12345 > /dev/null
	sed -i "/^InverterTricks/a UseQuda                       1\nQudaSloppyPrecision           1\nQudaGaugeMD                   $4" $1/input
	[ "$4" = ref ] && sed -i "/^QudaGaugeMD/d" $1/input
	[ -n "$5" ] && sed -i "s/^DoRevTest .*/DoRevTest                     1/;s/^SaveAllAtEnd .*/SaveAllAtEnd                  0/" $1/input
	mkdir -p $1/tunecache; cp $TUNE/* $1/tunecache/ 2>/dev/null; true
}
mk $JR/r4_g0 4 8 0; mk $JR/r4_g1 4 8 1; mk $JR/r4_ref 4 3 ref
mk $JR/r1_g0 1 8 0; mk $JR/r1_g1 1 8 1; mk $JR/r1_ref 1 3 ref; mk $JR/r1_rev 1 1 1 rev
bin () { case $1 in *ref) echo $G/src_81a56a1/build_q$2/src/main;; *) echo $G/src_9f02ba1/build_q$2/src/main;; esac; }
(
	for r in g0 g1 ref; do
		( cd $JR/r4_$r && QUDA_RESOURCE_PATH=$PWD/tunecache srun -N1 -n4 -w ${NODES[0]} --ntasks-per-node=4 -c8 --gres=gpu:4 --mem=200G --exact \
		  timeout 900 $(bin $r 4) input > out.txt 2> err.txt ); echo "   r4_$r exit $? $(date -u +%T)"
	done
) &
(
	for r in g0 g1 ref rev; do
		( cd $JR/r1_$r && QUDA_RESOURCE_PATH=$PWD/tunecache srun -N1 -n1 -w ${NODES[1]} -c8 --gres=gpu:1 --mem=55G --exact \
		  timeout 1300 $(bin $r 1) input > out.txt 2> err.txt; echo "   r1_$r exit $? $(date -u +%T)" ) &
	done; wait
) &
wait
grep -h "Reversibility test" $JR/r1_rev/out.txt | head -1
echo "end $(date -u +%FT%TZ)"
