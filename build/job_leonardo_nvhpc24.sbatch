#!/bin/bash
# OpenStaPLE HMC run on Leonardo Booster with an nvhpc 24.5 + HPC-X 2.19 build
# (build/script_compile_Open_StaPLE_leo_nvhpc24.sh). For nvhpc 20.9 builds use build/job_leonardo_nvhpc20.sbatch.
# See doc/new_features_leonardo.md.
#
# usage: put 'input' (e.g. build/input_4HEX_2p1p1.example) in a run directory, set BUILD below, then from that
#        directory:   sbatch job_leonardo_nvhpc24.sbatch
#        chained:     sbatch --array=1-20%1 job_leonardo_nvhpc24.sbatch   (each job continues from save_conf)
#
# Ranks: NRANKS_D3 of the build = --nodes x --ntasks-per-node = NRanks in the input; NProcPerNode = 4.
# Keep MaxRunTimeS in the input ~10 min below --time, so the configuration is saved before the job is killed.
#SBATCH --account=INF26_npqcd
#SBATCH --partition=boost_usr_prod
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:4
#SBATCH --mem=480000
#SBATCH --job-name=ostaple
#SBATCH --output=log_%x_%j.out
#SBATCH --error=log_%x_%j.err

BUILD=/path/to/OpenStaPLE/build_4hex_4r      # build directory (contains src/main, rgen, geom_defines.txt)

module purge
module load profile/base nvhpc/24.5 hpcx-mpi/2.19

cd $SLURM_SUBMIT_DIR
[ -f input ] || { echo "no input file in $PWD"; exit 1; }
cp -u $BUILD/rgen .

# one double-precision gauge configuration of the local lattice (576 bytes per site):
# required on nvhpc 20.9 (otherwise a configuration read from file is zero on the GPU), harmless on 24.5
LOCVOL=$(awk '/^LOC_N[0-3] /{v = (v ? v : 1) * $2} END{print v}' $BUILD/geom_defines.txt)
export PGI_ACC_BUFFERSIZE=$((576 * LOCVOL))
export NVCOMPILER_ACC_BUFFERSIZE=$PGI_ACC_BUFFERSIZE
# export OPENSTAPLE_DSDC_EVERY=1             # parallel tempering builds only: dS/dc measurement period (0 = off)

run_main () {
	srun --ntasks-per-node=$SLURM_NTASKS_PER_NODE --cpus-per-task=$SLURM_CPUS_PER_TASK --cpu-bind=cores \
		$BUILD/src/main input
}

echo "start $(date)  nodes $SLURM_JOB_NODELIST  build $BUILD"
rm -f genappfiles.sh
run_main
rc=$?

# multi-rank builds cannot create missing rational approximations: main lists them in genappfiles.sh and stops
if [ -s genappfiles.sh ]; then
	echo "generating rational approximations: $(sort -u genappfiles.sh | grep -vc '^echo') file(s)"
	sort -u genappfiles.sh | grep -v '^echo' | sed 's/ *&$//' | bash
	rm -f genappfiles.sh
	run_main
	rc=$?
fi
echo "end $(date)  exit $rc"
exit $rc
