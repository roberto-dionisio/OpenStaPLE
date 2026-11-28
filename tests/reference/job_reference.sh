#!/bin/bash
# Reference data for the QUDA port (tests/reference/README.md), old stack, 1 node / 4 GPUs. Chains run concurrently,
# srun steps wait for free GPUs:
#   A: MD reversibility test (DoRevTest 1) 24^4, 1 rank DP then 2 ranks DP     (lead's fix 36a8db5)
#   B: same, single-precision MD (SinglePrecMD 1, residue_md 1e-4)
#   C: 8^4 thermalisation (60 traj, cold start) -> dumps L8 charged TLSM 1r, DBW2 1r (gauge only), TLSM 2r, DBW2 2r
#   D: dumps L24 (conf 7000) 1r then 2r
# usage: sbatch tests/reference/job_reference.sh
#SBATCH -A INF26_npqcd
#SBATCH -p boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time 00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=4
#SBATCH --mem=240000
#SBATCH --job-name=ref_dump
#SBATCH --output=/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs/reference/logs/%x_%j.out
#SBATCH --error=/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs/reference/logs/%x_%j.err

REPO=/leonardo_scratch/large/userexternal/rdionisi/benchmark/OpenStaPLE
RUNS=/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs
OUT=/leonardo_scratch/large/userexternal/rdionisi/benchmark/reference_data
module load /leonardo/home/userexternal/ecalore0/nvidia/hpc_sdk/modulefiles/nvhpc/20.9
MPIBIN=/leonardo/home/userexternal/ecalore0/nvidia/hpc_sdk/Linux_x86_64/20.9/comm_libs/openmpi/openmpi-3.1.5
export LD_LIBRARY_PATH=$MPIBIN/lib:$LD_LIBRARY_PATH
MPIRUN="$MPIBIN/bin/mpirun --mca btl_openib_warn_no_device_params_found 0"
NOSLURM='env $(env | grep -o "^SLURM_[A-Z0-9_]*" | sed "s/^/-u /")'
JR=$RUNS/reference/job_$SLURM_JOB_ID; mkdir -p $JR
REF24=$RUNS/baseline_24c24/ref
echo "job $SLURM_JOB_ID $(hostname) start $(date -u +%FT%TZ) git $(git -C $REPO rev-parse --short HEAD)"

# step <dir> <nranks> <bufsize> <cmd...> : run cmd in dir on nranks GPUs of this node
step () {
	local d=$1 n=$2 buf=$3; shift 3
	if [ $n = 1 ]; then
		srun -N1 -n1 -c8 --gres=gpu:1 --mem=55G --exact bash -c "cd $d; export PGI_ACC_BUFFERSIZE=$buf; exec timeout 1200 $* > out.txt 2> err.txt"
	else
		srun -N1 -n1 -c$((8*n)) --gres=gpu:$n --mem=$((55*n))G --exact bash -c \
			"cd $d; export PGI_ACC_BUFFERSIZE=$buf; exec $NOSLURM timeout 1200 $MPIRUN -np $n -x PGI_ACC_BUFFERSIZE -x LD_LIBRARY_PATH $* > out.txt 2> err.txt"
	fi
	echo "   $(basename $d) [$n GPU] exit $? $(date -u +%T)"
}
B24=$((576*24*24*24*(2*2+32))); B8=$((576*8*8*8*12))

# ---- A, B: reversibility
revprep () { # dir nranks prec
	$REPO/tests/baseline/make_run.sh $1 $2 1 1200 0 4242 > /dev/null; cp $REPO/build_24c24_1r/tools/rgen $1/
	sed -i "s/^DoRevTest .*/DoRevTest                     1/;s/^SaveAllAtEnd .*/SaveAllAtEnd                  0/" $1/input
	[ $3 = sp ] && sed -i "s/^SinglePrecMD .*/SinglePrecMD                  1/;s/^residue_md .*/residue_md                    1.0e-4/" $1/input
	true
}
for p in dp sp; do revprep $JR/rev_1r_$p 1 $p; revprep $JR/rev_2r_$p 2 $p; done
( step $JR/rev_1r_dp 1 $B24 $REPO/build_24c24_1r/src/main input; step $JR/rev_2r_dp 2 $B24 $REPO/build_24c24_2r/src/main input ) &
( step $JR/rev_1r_sp 1 $B24 $REPO/build_24c24_1r/src/main input; step $JR/rev_2r_sp 2 $B24 $REPO/build_24c24_2r/src/main input ) &

# ---- dumps
dprep () { # dir dataset nranks remez_from
	mkdir -p $1; python3 $REPO/tests/reference/make_input.py $2 $3 $1/input; cp $4/*.REMEZ $1/ 2>/dev/null; cp $REPO/build_24c24_1r/tools/rgen $1/; true
}
# D: 24^4
D24=$OUT/L24_b3.750_conf7000
mkdir -p $OUT/L24_b3.750_conf7000 $OUT/L8_b3.750_charged $OUT/L8_b3.750_charged_DBW2
( dprep $JR/d24_1r L24 1 $REF24; step $JR/d24_1r 1 $B24 $REPO/build_24c24_1r/reference/dump_reference input $REF24/stored_conf.07000 $D24/1r
  dprep $JR/d24_2r L24 2 $REF24; step $JR/d24_2r 2 $B24 $REPO/build_24c24_2r/reference/dump_reference input $REF24/stored_conf.07000 $D24/2r ) &
# C: 8^4 thermalisation then dumps
D8=$OUT/L8_b3.750_charged; D8W=$OUT/L8_b3.750_charged_DBW2
(
	T=$JR/therm8; mkdir -p $T; python3 $REPO/tests/reference/make_input.py L8therm 1 $T/input
	sed -i -e "s/^Ntraj .*/Ntraj                         60/" -e "s/^ThermNtraj .*/ThermNtraj                    10/" \
	       -e "s/^StoreConfInterval .*/StoreConfInterval             20/" -e "s/^Seed .*/Seed                          777/" \
	       -e "s/^MaxRunTimeS .*/MaxRunTimeS                   900/" -e "s/^EpsGen .*/EpsGen                        0.25/" $T/input
	cp $REF24/*.REMEZ $REPO/build_ref8_1r/tools/rgen $T/
	step $T 1 $B8 $REPO/build_ref8_1r/src/main input
	C8=$(ls $T/stored_conf.* 2>/dev/null | sort | tail -1); [ -z "$C8" ] && C8=$T/save_conf
	mkdir -p $D8; cp $C8 $D8/conf_8x8x8x8.ildg; cp $T/gauge_obs* $D8/therm_gauge_obs.txt; cp $T/input $D8/therm_input.txt
	echo "   8^4 conf: $C8 -> $D8/conf_8x8x8x8.ildg, last obs: $(tail -1 $T/gauge_obs*)"
	dprep $JR/d8_1r L8q 1 $T; step $JR/d8_1r 1 $B8 $REPO/build_ref8_1r/reference/dump_reference input $D8/conf_8x8x8x8.ildg $D8/1r
	dprep $JR/d8w_1r L8q 1 $JR/d8_1r; step $JR/d8w_1r 1 $B8 $REPO/build_ref8dbw2_1r/reference/dump_reference input $D8/conf_8x8x8x8.ildg $D8W/1r --gauge-only
	dprep $JR/d8_2r L8q 2 $JR/d8_1r; step $JR/d8_2r 2 $B8 $REPO/build_ref8_2r/reference/dump_reference input $D8/conf_8x8x8x8.ildg $D8/2r
	dprep $JR/d8w_2r L8q 2 $JR/d8_1r; step $JR/d8w_2r 2 $B8 $REPO/build_ref8dbw2_2r/reference/dump_reference input $D8/conf_8x8x8x8.ildg $D8W/2r --gauge-only
) &
wait
echo "== reversibility"
for d in $JR/rev_*; do echo "$(basename $d): $(grep -h 'Reversibility test' $d/out.txt | head -1) $(grep -h -m1 'FATAL' $d/err.txt)"; done
echo "== dumps"
for d in $JR/d*_?r; do echo "$(basename $d): $(grep -h -E 'max true|replica vs|done|plaquette' $d/out.txt | tr '\n' ' ')"; done
echo "end $(date -u +%FT%TZ)"
