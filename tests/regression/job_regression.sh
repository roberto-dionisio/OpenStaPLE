#!/bin/bash
# Old-stack regression suite, REF (git-archive export of master, see build_regression.sh) vs NEW (working tree),
# global lattice 8^4, 1 rank (LOC 8^4) and 2 ranks (LOC 8^3x4). Inputs are the tools/test templates
# (test.pg.DPSP.set.proto + fermion_parameters.set: 3 flavours with imaginary mu and background fields,
# 2 stout steps, TLSM), generated exactly as tools/test/prepare_tbps.sh does.
# Tests (same names as tools/test/regression.test.sh):
#   main/main-sp : 1 HMC trajectory with DoNoRandomTest (same conf, momenta, pseudofermions from files)
#                  in double and single precision MD, REF vs NEW and 1 rank vs 2 ranks
#   mainrev      : reversibility test (DoRevTest 1), dp and sp, REF and NEW
#   dirac        : deo_doe_test result vectors, REF vs NEW, 1 vs 2 ranks
#   inv          : inverter_multishift_test result vectors, REF vs NEW, 1 vs 2 ranks
# The comparison is done afterwards by tests/regression/compare_regression.py <jobdir>.
#SBATCH -A INF26_npqcd
#SBATCH -p boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time 00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=4
#SBATCH --mem=240000
#SBATCH --job-name=p0_regr
#SBATCH --output=/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs/regression/logs/%x_%j.out
#SBATCH --error=/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs/regression/logs/%x_%j.err

REPO=/leonardo_scratch/large/userexternal/rdionisi/benchmark/OpenStaPLE
WORK=/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs/regression
REFH=${REFH:-$(git -C $REPO rev-parse --short master)}
SRC=$WORK/src_$REFH
T=$REPO/tools/test
module load /leonardo/home/userexternal/ecalore0/nvidia/hpc_sdk/modulefiles/nvhpc/20.9
MPIBIN=/leonardo/home/userexternal/ecalore0/nvidia/hpc_sdk/Linux_x86_64/20.9/comm_libs/openmpi/openmpi-3.1.5
export LD_LIBRARY_PATH=$MPIBIN/lib:$LD_LIBRARY_PATH
MPIRUN="$MPIBIN/bin/mpirun --mca btl_openib_warn_no_device_params_found 0"
export PGI_ACC_BUFFERSIZE=$((576*8*8*8*(8+4)))
REFSRC=${REFSRC:-$SRC}; NEWSRC=${NEWSRC:-$REPO}   # source trees holding build_reg8_{1r,2r} (tests/regression/build_pair.sh)
declare -A B=( [ref_1r]=$REFSRC/build_reg8_1r/src [ref_2r]=$REFSRC/build_reg8_2r/src [new_1r]=$NEWSRC/build_reg8_1r/src [new_2r]=$NEWSRC/build_reg8_2r/src )
JR=$WORK/job_$SLURM_JOB_ID; C=$JR/common; mkdir -p $C
echo "job $SLURM_JOB_ID $(hostname) start $(date -u +%FT%TZ) REF=${B[ref_1r]} ($(cat $REFSRC/SOURCE 2>/dev/null || echo $REFH)) NEW=${B[new_1r]} ($(cat $NEWSRC/SOURCE 2>/dev/null || git -C $REPO rev-parse --short HEAD))"

mkset () { # mode(dp|sp) nranks revtest  -> test input on stdout (same substitutions as prepare_tbps.sh)
	local spmd=0; [ $1 = sp ] && spmd=1
	cat $T/fermion_parameters.set
	sed "s/SEDNRANKS/$2/;s/SEDNX/8/;s/SEDNY/8/;s/SEDNZ/8/;s/SEDNODEDIM/4/;s/SEDNT/8/;s/DPSP/$1/;s/SINGLEPRECISIONMD/$spmd/;s/SEDREVTEST/$3/" \
		$T/test.pg.DPSP.set.proto
	# the templates predate the mandatory TopoMeasuresSettings group (input parsing aborts without it)
	# cooling + stout topological charge measured after the trajectory (exercises Meas/gauge_meas.c)
	# (MeasStout only when MEASSTOUT=1: it aborts in compute_local_topological_charge, see the topo_stout step)
	printf '\nTopoMeasuresSettings\nMeasCool 1\nPathCool TopoCool\nCoolMeasSteps 20\nCoolMeasInterval 5\nCoolMeasEach 1\nMeasStout %d\nPathStout TopoStout\nStoutMeasSteps 6\nStoutMeasInterval 2\nStoutMeasEach 1\n' ${MEASSTOUT:-0}
}
run () { # dir build(ref_1r..) exe gpus   (input file 'input' and data already in dir)
	local d=$1 b=$2 exe=$3 gpus=$4
	cd $d
	if [[ $b == *_1r ]]; then
		CUDA_VISIBLE_DEVICES=$gpus timeout 600 ${B[$b]}/$exe input > out.txt 2> err.txt
	else
		CUDA_VISIBLE_DEVICES=$gpus timeout 600 $MPIRUN -np 2 -x CUDA_VISIBLE_DEVICES -x PGI_ACC_BUFFERSIZE -x LD_LIBRARY_PATH ${B[$b]}/$exe input > out.txt 2> err.txt
	fi
	echo "   $(basename $d) [$b $exe gpus $gpus] exit $? $(date -u +%T)"
}
prep () { # dir mode nranks revt
	mkdir -p $1; mkset $2 $3 $4 > $1/input; cp $T/ratapproxes/* $REPO/build_reg8_1r/tools/rgen $1/; cp $C/* $1/ 2>/dev/null; true
}

echo "== seed conf: 3 HMC trajectories from a cold (EpsGen) start, NEW 1r"
prep $JR/seed dp 1 0
sed -i "s/^DoNoRandomTest .*/DoNoRandomTest 0/;s/^Ntraj .*/Ntraj 3/;s/^SaveConfInterval .*/SaveConfInterval 1/;s/^SaveAllAtEnd .*/SaveAllAtEnd 1/;s/^MDDbgPrintMaxCount .*/MDDbgPrintMaxCount 0/" $JR/seed/input   # conf is saved only with SaveAllAtEnd 1
run $JR/seed new_1r main 0
cp $JR/seed/test.dp.gaugeconf_save $C/conf_norndtest || { echo "no seed conf, abort"; exit 1; }
cp $JR/seed/*.REMEZ $C/

echo "== generation of the *_norndtest files (momenta, pseudofermions, kloc), NEW 1r dp and sp"
for m in dp sp; do prep $JR/gen_$m $m 1 0; run $JR/gen_$m new_1r main 0; cp -n $JR/gen_$m/*_norndtest* $C/; done
ls $C

echo "== main (no-random) dp/sp, REF/NEW, 1r/2r"
for m in dp sp; do
	for v in ref new; do for g in 1r 2r; do prep $JR/main_${m}_${v}_$g $m ${g%r} 0; done; done
	run $JR/main_${m}_ref_1r ref_1r main 0 & run $JR/main_${m}_new_1r new_1r main 1 &
	run $JR/main_${m}_ref_2r ref_2r main 2,3 & wait
	run $JR/main_${m}_new_2r new_2r main 2,3
done

echo "== topo_stout: MeasStout 1 (stout-smeared topological charge after the trajectory), dp, REF/NEW 1r"
for v in ref new; do MEASSTOUT=1 prep $JR/topo_stout_$v dp 1 0; done
run $JR/topo_stout_ref ref_1r main 0 & run $JR/topo_stout_new new_1r main 1 & wait

echo "== mainrev (DoRevTest 1) dp/sp, REF/NEW 1r"
for m in dp sp; do for v in ref new; do prep $JR/rev_${m}_$v $m 1 1; done
	run $JR/rev_${m}_ref ref_1r main 0 & run $JR/rev_${m}_new new_1r main 1 & wait
done

echo "== dirac (deo_doe_test) and inv (inverter_multishift_test), REF/NEW, 1r/2r"
for x in dd inv; do for v in ref new; do for g in 1r 2r; do
	prep $JR/${x}_${v}_$g dp ${g%r} 0; cp $C/conf_norndtest $JR/${x}_${v}_$g/test.dp.gaugeconf_save
done; done; done
run $JR/dd_ref_1r ref_1r deo_doe_test 0; cp $JR/dd_ref_1r/test_fermion $C/
for x in dd inv; do for v in ref new; do for g in 1r 2r; do cp $C/test_fermion $JR/${x}_${v}_$g/; done; done; done
exe () { [ $1 = dd ] && echo deo_doe_test || echo inverter_multishift_test; }
for x in dd inv; do
	[ $x = inv ] && { run $JR/inv_ref_1r ref_1r $(exe $x) 0 & }
	run $JR/${x}_new_1r new_1r $(exe $x) 1 & run $JR/${x}_ref_2r ref_2r $(exe $x) 2,3 & wait
	run $JR/${x}_new_2r new_2r $(exe $x) 2,3
done
echo "== hex_smearing_test 2 12345, REF/NEW 1r"
for v in ref new; do mkdir -p $JR/hex_$v; done
( cd $JR/hex_ref; CUDA_VISIBLE_DEVICES=0 timeout 600 ${B[ref_1r]}/hex_smearing_test 2 12345 > out.txt 2> err.txt; echo "   hex_ref exit $?" ) &
( cd $JR/hex_new; CUDA_VISIBLE_DEVICES=1 timeout 600 ${B[new_1r]}/hex_smearing_test 2 12345 > out.txt 2> err.txt; echo "   hex_new exit $?" ) &
wait
echo "end $(date -u +%FT%TZ)"
python3 $REPO/tests/regression/compare_regression.py $JR 2>&1 || true
