#!/bin/bash
# Production readiness of the new stack (PROGRESS 0.6), quda-port af337e8 built in runs/prod_ready/src.
#   node0: 24^4 Phase-0 setup (conf 7000, no cooling), 4 independent 1-GPU streams at the same time (seeds 1001..1004),
#          UseQuda 0, then UseQuda 1 double sloppy, then single sloppy (4 traj each)        -> traj/node-hour
#   node1: 24^3x32 (finita_taglia conf 51600) on 4 GPUs, UseQuda 0 and 1 single (3 traj each);
#          parallel tempering 12^4 (pt_scaling/test_fisher setup): 4 replicas x 1 rank and 2 replicas x 2 ranks,
#          old stack vs new stack, same seed, dS/dc on
#   both : 24^3x32 on 8 GPUs (2 nodes), UseQuda 0 and 1 single (3 traj each), UCX transport logged
# usage: sbatch tests/baseline/job_prod_ready.sh
#SBATCH -A INF26_npqcd
#SBATCH -p boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time 00:30:00
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=4
#SBATCH --mem=240000
#SBATCH --job-name=prodready
#SBATCH --output=/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs/prod_ready/logs/%x_%j.out
#SBATCH --error=/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs/prod_ready/logs/%x_%j.err
module purge > /dev/null 2>&1
module load profile/base gcc/12.2.0 nvhpc/24.5 hpcx-mpi/2.19 > /dev/null 2>&1
REPO=/leonardo_scratch/large/userexternal/rdionisi/benchmark/OpenStaPLE
RUNS=/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs
P=$RUNS/prod_ready; S=$P/src
TUNE=/leonardo_work/INF26_npqcd/rdionisi/quda/tunecache
OLDMPI=/leonardo/home/userexternal/ecalore0/nvidia/hpc_sdk/Linux_x86_64/20.9/comm_libs/openmpi/openmpi-3.1.5
OLDSDK=/leonardo/home/userexternal/ecalore0/nvidia/hpc_sdk/Linux_x86_64/20.9
OLDLD=$OLDMPI/lib:$OLDSDK/compilers/lib:$OLDSDK/cuda/lib64:$OLDSDK/math_libs/lib64   # old-stack runtime only (no nvhpc 24.5 libs)
B24=$((576*24*24*24*(2*2+32))); B12=$((576*12*12*12*(2*2+32)))
NODES=($(scontrol show hostnames $SLURM_JOB_NODELIST))
JR=$P/job_$SLURM_JOB_ID; mkdir -p $JR
echo "job $SLURM_JOB_ID nodes ${NODES[*]} start $(date -u +%FT%TZ) source $(cat $S/SOURCE)"

mk () { # dir nranks ntraj maxrun usequda sloppy seed [REF CONF env]
	$REPO/tests/baseline/make_run.sh $1 $2 $3 $4 0 $7 > /dev/null
	sed -i "/^InverterTricks/a UseQuda                       $5\nQudaSloppyPrecision           $6" $1/input
	mkdir -p $1/tunecache; cp $TUNE/* $1/tunecache/ 2>/dev/null; true
}
# ---------------- node0: 4 concurrent 1-GPU streams
thru () { # tag usequda sloppy
	for i in 1 2 3 4; do mk $JR/thru_$1_s$i 1 4 600 $2 $3 100$i; done
	for i in 1 2 3 4; do
		( cd $JR/thru_$1_s$i && QUDA_RESOURCE_PATH=$PWD/tunecache PGI_ACC_BUFFERSIZE=$B24 NVCOMPILER_ACC_BUFFERSIZE=$B24 \
		  srun -N1 -n1 -w ${NODES[0]} -c8 --gres=gpu:1 --mem=55G --exact --cpu-bind=cores bash -c \
		  'echo "step $SLURM_STEP_ID host $(hostname) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES $(grep Cpus_allowed_list /proc/self/status | tr -s "\t" " ") GPU $(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader)" > affinity.txt; exec timeout 900 '$S'/build_nq1/src/main input > out.txt 2> err.txt'
		  echo "   thru_$1_s$i exit $? $(date -u +%T)" ) &
	done
	sleep 90; ssh -o StrictHostKeyChecking=no -o BatchMode=yes -o ConnectTimeout=5 ${NODES[0]} nvidia-smi --query-compute-apps=pid,gpu_bus_id,used_memory --format=csv > $JR/thru_$1_nvsmi.txt 2>&1 || \
		srun -N1 -n1 -w ${NODES[0]} --overlap nvidia-smi --query-compute-apps=pid,gpu_bus_id,used_memory --format=csv > $JR/thru_$1_nvsmi.txt 2>&1
	wait
}
( thru q0 0 0; thru q1d 1 0; thru q1s 1 1 ) &

# ---------------- node1: 24^3x32 on 4 GPUs, then PT
R32=$RUNS/baseline_24c32/ref
run4 () { # dir build node
	( cd $1 && QUDA_RESOURCE_PATH=$1/tunecache PGI_ACC_BUFFERSIZE=$B24 NVCOMPILER_ACC_BUFFERSIZE=$B24 \
	  srun -N1 -n4 -w $3 --ntasks-per-node=4 -c8 --gres=gpu:4 --mem=200G --exact timeout 900 $S/build_$2/src/main input > out.txt 2> err.txt )
	echo "   $(basename $1) [4 GPU $2] exit $? $(date -u +%T)"
}
ptprep () { # dir variant(a|b)
	local src=/leonardo_scratch/large/userexternal/rdionisi/pt_scaling/test_fisher/${2}1
	mkdir -p $1; cp $src/input $src/*.REMEZ $1/; for f in $src/save_confreplica_*; do cp $f $1/; done
	sed -i -e "s/^Ntraj .*/Ntraj                         6/" -e "s/^ThermNtraj .*/ThermNtraj                    0/" \
	       -e "s/^MaxRunTimeS .*/MaxRunTimeS                   600/" $1/input
	[ $2 = a ] && sed -i "s/^cr_values .*/cr_values        1.000000 0.900000 0.800000 0.700000/" $1/input
	[ $2 = b ] && sed -i "s/^cr_values .*/cr_values        1.000000 0.800000/" $1/input
	true
}
(
	for q in 0 1; do
		REF=$R32 CONF=$R32/stored_conf.51600 mk $JR/c32_4gpu_q$q 4 3 400 $q $q 12345
		run4 $JR/c32_4gpu_q$q nq4c32 ${NODES[1]}
	done
	for v in a b; do for st in old new; do
		d=$JR/pt_${v}_$st; ptprep $d $v
		if [ $st = new ]; then
			b=$([ $v = a ] && echo npt4 || echo npt2x2)
			( cd $d && OPENSTAPLE_DSDC_EVERY=1 PGI_ACC_BUFFERSIZE=$B12 srun -N1 -n4 -w ${NODES[1]} --ntasks-per-node=4 -c8 --gres=gpu:4 --mem=200G --exact \
			  timeout 600 $S/build_$b/src/main input > out.txt 2> err.txt ); echo "   pt_${v}_new exit $? $(date -u +%T)"
		else
			b=$([ $v = a ] && echo opt4 || echo opt2x2)
			( cd $d && srun -N1 -n1 -w ${NODES[1]} -c32 --gres=gpu:4 --mem=200G --exact bash -c "export PATH=$OLDMPI/bin:\$PATH LD_LIBRARY_PATH=$OLDLD OPENSTAPLE_DSDC_EVERY=1 PGI_ACC_BUFFERSIZE=$B12; exec env \$(env | grep -o '^SLURM_[A-Z0-9_]*' | sed 's/^/-u /') timeout 600 $OLDMPI/bin/mpirun --mca btl_openib_warn_no_device_params_found 0 -np 4 -x LD_LIBRARY_PATH -x OPENSTAPLE_DSDC_EVERY -x PGI_ACC_BUFFERSIZE $S/build_$b/src/main input > out.txt 2> err.txt" )
			echo "   pt_${v}_old exit $? $(date -u +%T)"
		fi
	done; done
) &
wait
echo "== 8 GPUs, 2 nodes   $(date -u +%T)"
for q in 0 1; do
	REF=$R32 CONF=$R32/stored_conf.51600 mk $JR/c32_8gpu_q$q 8 3 400 $q $q 12345
	( cd $JR/c32_8gpu_q$q && QUDA_RESOURCE_PATH=$PWD/tunecache PGI_ACC_BUFFERSIZE=$B24 NVCOMPILER_ACC_BUFFERSIZE=$B24 \
	  UCX_PROTO_INFO=$([ $q = 0 ] && echo y || echo n) OMPI_MCA_pml_base_verbose=$([ $q = 0 ] && echo 10 || echo 0) \
	  srun -N2 -n8 --ntasks-per-node=4 -c8 --gres=gpu:4 --mem=200G timeout 600 $S/build_nq8c32/src/main input > out.txt 2> err.txt )
	echo "   c32_8gpu_q$q exit $? $(date -u +%T)"
done
srun -N1 -n1 -w ${NODES[0]} --overlap bash -c "module load profile/base hpcx-mpi/2.19 > /dev/null 2>&1; ucx_info -v; ucx_info -d | grep -E 'Transport|Device' | sort | uniq -c" > $JR/ucx_info.txt 2>&1
for d in $JR/thru_* $JR/c32_* $JR/pt_*; do [ -d $d ] && echo "$(basename $d): $(grep -h -E '^MDTIME|^TOTTIME' $d/md_diagnostics.dat* 2>/dev/null | tr '\n' ' ' | cut -c1-300)"; done
echo "end $(date -u +%FT%TZ)"
