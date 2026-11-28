#!/bin/bash
# Validation of wip/quda-solver head (device-resident spinors/gauge) + re-run of the PT old/new comparison, 2 nodes.
#   node0: 24^4 Phase-0 setup (conf 7000, seed 12345, no cooling, 8 traj) on 4 GPUs, build runs/qsolver_val2/src/build_q4:
#          q0 (UseQuda 0), s_dev1 (UseQuda 1 single, QudaDeviceSpinors 1 QudaDeviceGauge 1), s_dev0 (same with 0 0),
#          s_rc0 (device 1 1, QudaResidualCheck 0); then the PT runs (old vs new stack, prod_ready builds)
#   node1: the same four runs on 1 GPU each, concurrently (build_q1)
# usage: sbatch tests/quda/job_solver_val2.sh
#SBATCH -A INF26_npqcd
#SBATCH -p boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time 00:30:00
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=4
#SBATCH --mem=240000
#SBATCH --job-name=qs_val2
#SBATCH --output=/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs/qsolver_val2/logs/%x_%j.out
#SBATCH --error=/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs/qsolver_val2/logs/%x_%j.err
module purge > /dev/null 2>&1
module load profile/base gcc/12.2.0 nvhpc/24.5 hpcx-mpi/2.19 > /dev/null 2>&1
REPO=/leonardo_scratch/large/userexternal/rdionisi/benchmark/OpenStaPLE
RUNS=/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs
V=$RUNS/qsolver_val2; T=$V/src; PS=$RUNS/prod_ready/src
TUNE=/leonardo_work/INF26_npqcd/rdionisi/quda/tunecache
OLDMPI=/leonardo/home/userexternal/ecalore0/nvidia/hpc_sdk/Linux_x86_64/20.9/comm_libs/openmpi/openmpi-3.1.5
OLDSDK=/leonardo/home/userexternal/ecalore0/nvidia/hpc_sdk/Linux_x86_64/20.9
OLDLD=$OLDMPI/lib:$OLDSDK/compilers/lib:$OLDSDK/cuda/lib64:$OLDSDK/math_libs/lib64
B24=$((576*24*24*24*(2*2+32))); B12=$((576*12*12*12*(2*2+32)))
export PGI_ACC_BUFFERSIZE=$B24 NVCOMPILER_ACC_BUFFERSIZE=$B24
NODES=($(scontrol show hostnames $SLURM_JOB_NODELIST))
JR=$V/job_$SLURM_JOB_ID; mkdir -p $JR
echo "job $SLURM_JOB_ID nodes ${NODES[*]} start $(date -u +%FT%TZ) source $(cat $T/SOURCE)"
mk () { # dir nranks usequda sloppy devspin devgauge rescheck
	$REPO/tests/baseline/make_run.sh $1 $2 8 800 0 12345 > /dev/null
	sed -i "/^InverterTricks/a UseQuda                       $3\nQudaSloppyPrecision           $4\nQudaDeviceSpinors             $5\nQudaDeviceGauge               $6\nQudaResidualCheck             $7" $1/input
	mkdir -p $1/tunecache; cp $TUNE/* $1/tunecache/ 2>/dev/null; true
}
CASES="q0:0:0:1:1:1 s_dev1:1:1:1:1:1 s_dev0:1:1:0:0:1 s_rc0:1:1:1:1:0"
for c in $CASES; do IFS=: read n q s ds dg rc <<< "$c"; mk $JR/r4_$n 4 $q $s $ds $dg $rc; mk $JR/r1_$n 1 $q $s $ds $dg $rc; done
(
	for c in $CASES; do n=${c%%:*}
		( cd $JR/r4_$n && QUDA_RESOURCE_PATH=$PWD/tunecache srun -N1 -n4 -w ${NODES[0]} --ntasks-per-node=4 -c8 --gres=gpu:4 --mem=200G --exact \
		  timeout 900 $T/build_q4/src/main input > out.txt 2> err.txt ); echo "   r4_$n exit $? $(date -u +%T)"
	done
	# PT, old vs new stack (prod_ready builds of af337e8), restart from pt_scaling/test_fisher a1 (4 replicas x 1 rank), b1 (2 x 2)
	for v in a b; do for st in old new; do
		d=$JR/pt_${v}_$st; src=/leonardo_scratch/large/userexternal/rdionisi/pt_scaling/test_fisher/${v}1
		mkdir -p $d; cp $src/input $src/*.REMEZ $src/label_path.dat $src/save_confreplica_* $d/
		sed -i -e "s/^Ntraj .*/Ntraj                         6/" -e "s/^ThermNtraj .*/ThermNtraj                    0/" -e "s/^MaxRunTimeS .*/MaxRunTimeS                   600/" $d/input
		[ $v = a ] && sed -i "s/^cr_values .*/cr_values        1.000000 0.900000 0.800000 0.700000/" $d/input
		[ $v = b ] && sed -i "s/^cr_values .*/cr_values        1.000000 0.800000/" $d/input
		if [ $st = new ]; then b=$([ $v = a ] && echo npt4 || echo npt2x2)
			( cd $d && OPENSTAPLE_DSDC_EVERY=1 PGI_ACC_BUFFERSIZE=$B12 NVCOMPILER_ACC_BUFFERSIZE=$B12 srun -N1 -n4 -w ${NODES[0]} --ntasks-per-node=4 -c8 --gres=gpu:4 --mem=200G --exact \
			  timeout 600 $PS/build_$b/src/main input > out.txt 2> err.txt )
		else b=$([ $v = a ] && echo opt4 || echo opt2x2)
			( cd $d && srun -N1 -n1 -w ${NODES[0]} -c32 --gres=gpu:4 --mem=200G --exact bash -c "export PATH=$OLDMPI/bin:\$PATH LD_LIBRARY_PATH=$OLDLD OPENSTAPLE_DSDC_EVERY=1 PGI_ACC_BUFFERSIZE=$B12; exec env \$(env | grep -o '^SLURM_[A-Z0-9_]*' | sed 's/^/-u /') timeout 600 $OLDMPI/bin/mpirun --mca btl_openib_warn_no_device_params_found 0 -np 4 -x PATH -x LD_LIBRARY_PATH -x OPENSTAPLE_DSDC_EVERY -x PGI_ACC_BUFFERSIZE $PS/build_$b/src/main input > out.txt 2> err.txt" )
		fi
		echo "   pt_${v}_$st exit $? $(date -u +%T)"
	done; done
) &
(
	for c in $CASES; do n=${c%%:*}
		( cd $JR/r1_$n && QUDA_RESOURCE_PATH=$PWD/tunecache srun -N1 -n1 -w ${NODES[1]} -c8 --gres=gpu:1 --mem=55G --exact \
		  timeout 1200 $T/build_q1/src/main input > out.txt 2> err.txt; echo "   r1_$n exit $? $(date -u +%T)" ) &
	done; wait
) &
wait
for d in $JR/r* $JR/pt_*; do echo "$(basename $d): $(grep -h -E '^MDTIME|^TOTTIME' $d/md_diagnostics.dat* 2>/dev/null | tr '\n' ' ' | cut -c1-200)"; done
echo "end $(date -u +%FT%TZ)"
