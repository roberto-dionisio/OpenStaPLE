#!/bin/bash
# G-bit gate (Phase 4 R0): REF vs NEW, bitwise, for every geometry and stack of the build matrix.
# usage: REFM=<runs/matrix/<labelA>/src> NEWM=<runs/matrix/<labelB>/src> sbatch tests/matrix/job_gate.sh
# Per (stack, geometry): seed conf (REF, 2 traj from cold), *_norndtest files (REF), then with REF and NEW binaries:
#   main dp + sp 1 traj DoNoRandomTest (tools/test templates, as tests/regression), inverter_multishift_test;
#   compared as text (gauge obs, md_diagnostics action lines, shift solutions) -> PASS only if identical.
# Plus quda_ref_check (newq builds) on reference_data L8 charged (t8_1r/t8_2r) and L24 (t24_*).
# STATUS: R0 work in progress, not yet validated (see BENCHMARKS.md).
#SBATCH -A INF26_npqcd
#SBATCH -p boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time 00:30:00
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=4
#SBATCH --mem=240000
#SBATCH --job-name=gbit
#SBATCH --output=/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs/matrix/logs/%x_%j.out
REPO=/leonardo_scratch/large/userexternal/rdionisi/benchmark/OpenStaPLE
T=$REPO/tools/test
RD=/leonardo_scratch/large/userexternal/rdionisi/benchmark/reference_data
OLDMPI=/leonardo/home/userexternal/ecalore0/nvidia/hpc_sdk/Linux_x86_64/20.9/comm_libs/openmpi/openmpi-3.1.5
OLDSDK=/leonardo/home/userexternal/ecalore0/nvidia/hpc_sdk/Linux_x86_64/20.9
OLDLD=$OLDMPI/lib:$OLDSDK/compilers/lib:$OLDSDK/cuda/lib64:$OLDSDK/math_libs/lib64
module purge > /dev/null 2>&1; module load profile/base gcc/12.2.0 nvhpc/24.5 hpcx-mpi/2.19 > /dev/null 2>&1
JR=/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs/matrix/gate_$SLURM_JOB_ID; mkdir -p $JR
NODES=($(scontrol show hostnames $SLURM_JOB_NODELIST))
echo "G-bit $SLURM_JOB_ID REF=$(cat $REFM/SOURCE) NEW=$(cat $NEWM/SOURCE) $(date -u +%FT%TZ)"
mkset () { # mode nx ny nz nt nranks
	local spmd=0; [ $1 = sp ] && spmd=1
	cat $T/fermion_parameters.set
	sed "s/SEDNRANKS/$6/;s/SEDNX/$2/;s/SEDNY/$3/;s/SEDNZ/$4/;s/SEDNODEDIM/4/;s/SEDNT/$5/;s/DPSP/$1/;s/SINGLEPRECISIONMD/$spmd/;s/SEDREVTEST/0/" $T/test.pg.DPSP.set.proto
	printf '\nTopoMeasuresSettings\nMeasCool 0\nMeasStout 0\n'
}
# run <dir> <binary> <stack> <nranks> <node>
run () {
	local d=$1 b=$2 st=$3 n=$4 nd=$5
	if [ $st = old ]; then
		(cd $d && srun -N1 -n1 -w $nd -c$((8*n)) --gres=gpu:$n --mem=$((50*n))G --exact bash -c "export PATH=$OLDMPI/bin:\$PATH LD_LIBRARY_PATH=$OLDLD PGI_ACC_BUFFERSIZE=200000000; exec env \$(env | grep -o '^SLURM_[A-Z0-9_]*' | sed 's/^/-u /') timeout 600 $OLDMPI/bin/mpirun --mca btl_openib_warn_no_device_params_found 0 -np $n -x PATH -x LD_LIBRARY_PATH -x PGI_ACC_BUFFERSIZE $b input > out.txt 2> err.txt")
	else
		(cd $d && NVCOMPILER_ACC_BUFFERSIZE=200000000 srun -N1 -n$n -w $nd --ntasks-per-node=$n -c8 --gres=gpu:$n --mem=$((50*n))G --exact timeout 600 $b input > out.txt 2> err.txt)
	fi
}
cmpfiles () { # dirA dirB pattern...
	local a=$1 b=$2; shift 2; local ok=1 n=0
	for p in "$@"; do for f in $(cd $a && ls $p 2>/dev/null); do n=$((n+1)); cmp -s $a/$f $b/$f || ok=0; done; done
	[ $n -gt 0 ] && [ $ok = 1 ] && echo PASS || echo "FAIL($n files)"
}
gate () { # stack geom nd
	local st=$1 g=$2 nd=$3; local gd=$JR/${st}_$g; mkdir -p $gd
	local geo=$(grep -E "^(LOC_N[0-3]|NRANKS_D3) " $REFM/build_${st}_$g/geom_defines.txt | awk '{print $2}' | tr '\n' ' ')
	set -- $geo; local n0=$1 n1=$2 n2=$3 n3=$4 nr=$5
	local nx n_t; nx=$n0; n_t=$((n3*nr))
	for v in seed ref_dp new_dp ref_sp new_sp ref_inv new_inv; do mkdir -p $gd/$v; cp $T/ratapproxes/* $gd/$v/; done
	mkset dp $n0 $n1 $n2 $n_t $nr > $gd/seed/input
	sed -i "s/^DoNoRandomTest .*/DoNoRandomTest 0/;s/^Ntraj .*/Ntraj 2/;s/^SaveAllAtEnd .*/SaveAllAtEnd 1/;s/^MDDbgPrintMaxCount .*/MDDbgPrintMaxCount 0/" $gd/seed/input
	run $gd/seed $REFM/build_${st}_$g/src/main $st $nr $nd
	for v in ref_dp new_dp ref_sp new_sp ref_inv new_inv; do cp $gd/seed/test.dp.gaugeconf_save $gd/$v/conf_norndtest 2>/dev/null; cp $gd/seed/test.dp.gaugeconf_save $gd/$v/ 2>/dev/null; cp $gd/seed/*.REMEZ $gd/$v/ 2>/dev/null; done
	for m in dp sp; do
		mkset $m $n0 $n1 $n2 $n_t $nr > $gd/ref_$m/input; sed -i "s/^MDDbgPrintMaxCount .*/MDDbgPrintMaxCount 0/" $gd/ref_$m/input
		run $gd/ref_$m $REFM/build_${st}_$g/src/main $st $nr $nd    # first run generates the *_norndtest files ...
		cp $gd/ref_$m/*_norndtest* $gd/new_$m/ 2>/dev/null; cp $gd/ref_$m/input $gd/new_$m/
		rm -f $gd/ref_$m/test.* ; run $gd/ref_$m $REFM/build_${st}_$g/src/main $st $nr $nd   # ... second run reads them
		run $gd/new_$m $NEWM/build_${st}_$g/src/main $st $nr $nd
	done
	mkset dp $n0 $n1 $n2 $n_t $nr > $gd/ref_inv/input; cp $gd/ref_inv/input $gd/new_inv/
	run $gd/ref_inv $REFM/build_${st}_$g/src/inverter_multishift_test $st $nr $nd; cp $gd/ref_inv/test_fermion $gd/new_inv/ 2>/dev/null
	rm -f $gd/ref_inv/*fermion_shift*; run $gd/ref_inv $REFM/build_${st}_$g/src/inverter_multishift_test $st $nr $nd
	run $gd/new_inv $NEWM/build_${st}_$g/src/inverter_multishift_test $st $nr $nd
	echo "| $st | $g | $(cmpfiles $gd/ref_dp $gd/new_dp 'test.dp.gauge.dat*') | $(cmpfiles $gd/ref_sp $gd/new_sp 'test.sp.gauge.dat*') | $(cmpfiles $gd/ref_inv $gd/new_inv 'fermion_shift_*.dat' 'sp_fermion_shift_*.dat') |" >> $JR/table.md
}
echo "| stack | geometry | main dp | main sp | multishift dp+sp |" > $JR/table.md
echo "|---|---|---|---|---|" >> $JR/table.md
GEOMS=${GEOMS:-"t8_1r t8_2r d8_2r w8_2r t24_1r t24_2r t24_4r t32_4r t32_8r"}
i=0
for st in ${STACKS:-old new newq}; do for g in $GEOMS; do
	[ -x $REFM/build_${st}_$g/src/main ] && [ -x $NEWM/build_${st}_$g/src/main ] || { echo "| $st | $g | NOT BUILT | | |" >> $JR/table.md; continue; }
	gate $st $g ${NODES[$((i % 2))]} &
	i=$((i+1)); [ $((i % 4)) = 0 ] && wait
done; done; wait
# quda_ref_check on the reference data (new stack + QUDA builds of NEW)
for g in ${REFCHECK:-t8_1r t24_1r}; do
	ds=$([ $g = t8_1r ] && echo L8_b3.750_charged || echo L24_b3.750_conf7000)
	(cd $JR && srun -N1 -n1 -w ${NODES[0]} -c8 --gres=gpu:1 --exact timeout 600 $NEWM/build_newq_$g/src/quda_ref_check $RD/$ds/1r > refcheck_$g.txt 2>&1)
	echo "| newq | $g quda_ref_check | $(grep -q -E 'FAIL' $JR/refcheck_$g.txt && echo FAIL || (grep -q PASS $JR/refcheck_$g.txt && echo PASS || echo '?')) | | |" >> $JR/table.md
done
cat $JR/table.md
grep -q -E "FAIL|NOT BUILT|\?" $JR/table.md && echo "G-BIT: FAIL" || echo "G-BIT: PASS"
echo "end $(date -u +%FT%TZ)"
