#!/bin/bash
# MD reversibility test (DoRevTest 1) on the 24^4 reference setup (new_LCP, conf 7000), old stack, after the
# DoRevTest allocation fix 36a8db5. One trajectory forward, momenta flipped, one backward; prints
# "Reversibility test: Conf_error: ..., momenta_error ...". 1 rank and 2 ranks, double-precision MD and
# single-precision MD (SinglePrecMD 1, residue_md 1e-4 as the input file recommends for SP).
# usage: sbatch tests/baseline/job_revtest.sh
#SBATCH -A INF26_npqcd
#SBATCH -p boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time 00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=4
#SBATCH --mem=240000
#SBATCH --job-name=p0_rev
#SBATCH --output=/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs/revtest/logs/%x_%j.out
#SBATCH --error=/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs/revtest/logs/%x_%j.err

REPO=/leonardo_scratch/large/userexternal/rdionisi/benchmark/OpenStaPLE
RUNS=/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs
module load /leonardo/home/userexternal/ecalore0/nvidia/hpc_sdk/modulefiles/nvhpc/20.9
MPIBIN=/leonardo/home/userexternal/ecalore0/nvidia/hpc_sdk/Linux_x86_64/20.9/comm_libs/openmpi/openmpi-3.1.5
export LD_LIBRARY_PATH=$MPIBIN/lib:$LD_LIBRARY_PATH
MPIRUN="$MPIBIN/bin/mpirun --mca btl_openib_warn_no_device_params_found 0"
export PGI_ACC_BUFFERSIZE=$((576*24*24*24*(2*2+32)))
NOSLURM='env $(env | grep -o "^SLURM_[A-Z0-9_]*" | sed "s/^/-u /")'
JR=$RUNS/revtest/job_$SLURM_JOB_ID; mkdir -p $JR
echo "job $SLURM_JOB_ID $(hostname) start $(date -u +%FT%TZ) git $(git -C $REPO rev-parse --short HEAD)"

prep () { # dir nranks prec
	$REPO/tests/baseline/make_run.sh $1 $2 1 1200 0 4242 > /dev/null
	cp $REPO/build_24c24_1r/tools/rgen $1/
	sed -i "s/^DoRevTest .*/DoRevTest                     1/;s/^SaveAllAtEnd .*/SaveAllAtEnd                  0/" $1/input
	[ $3 = sp ] && sed -i "s/^SinglePrecMD .*/SinglePrecMD                  1/;s/^residue_md .*/residue_md                    1.0e-4/" $1/input
	true
}
for p in dp sp; do prep $JR/rev_1r_$p 1 $p; prep $JR/rev_2r_$p 2 $p; done
run1 () { srun -N1 -n1 -c8 --gres=gpu:1 --mem=55G --exact bash -c "cd $1; exec timeout 900 $REPO/build_24c24_1r/src/main input > out.txt 2> err.txt"; echo "   $(basename $1) exit $? $(date -u +%T)"; }
run2 () { srun -N1 -n1 -c16 --gres=gpu:2 --mem=110G --exact bash -c "cd $1; exec $NOSLURM timeout 900 $MPIRUN -np 2 -x PGI_ACC_BUFFERSIZE -x LD_LIBRARY_PATH $REPO/build_24c24_2r/src/main input > out.txt 2> err.txt"; echo "   $(basename $1) exit $? $(date -u +%T)"; }
run1 $JR/rev_1r_dp & run1 $JR/rev_1r_sp & run2 $JR/rev_2r_dp & wait
run2 $JR/rev_2r_sp
for d in $JR/rev_*; do echo "$(basename $d): $(grep -h 'Reversibility test' $d/out.txt | head -1) $(grep -h -m1 'FATAL' $d/err.txt)"; done
echo "end $(date -u +%FT%TZ)"
