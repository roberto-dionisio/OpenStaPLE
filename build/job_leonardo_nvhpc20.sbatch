#!/bin/bash
# OpenStaPLE HMC run on Leonardo Booster with an nvhpc 20.9 build (build/script_compile_Open_StaPLE_leo.sh).
# For nvhpc 24.5 builds use build/job_leonardo_nvhpc24.sbatch. See doc/new_features_leonardo.md.
#
# usage: put 'input' in a run directory, set BUILD below, then from that directory:
#        sbatch job_leonardo_nvhpc20.sbatch
#        chained:  sbatch --array=1-20%1 job_leonardo_nvhpc20.sbatch   (each job continues from save_conf)
#
# Ranks: NRANKS_D3 x NREPLICAS of the build = --nodes x --ntasks-per-node = NRanks in the input; NProcPerNode = 4.
# Keep MaxRunTimeS in the input ~10 min below --time, so the configuration is saved before the job is killed.
#SBATCH --account=INF26_npqcd
#SBATCH --partition=boost_usr_prod
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=4
#SBATCH --mem=480000
#SBATCH --job-name=ostaple
#SBATCH --output=log_%x_%j.out
#SBATCH --error=log_%x_%j.err

BUILD=/path/to/OpenStaPLE/build_4hex_4r      # build directory (contains src/main, rgen, geom_defines.txt)

# main is linked against the OpenMPI 3.1.5 bundled with nvhpc 20.9, but is run against the system OpenMPI 4.1.6
# (same soname libmpi.so.40, same predefined objects; the same seed reproduces the plaquette bit for bit).
# The bundled 3.1.5 has no UCX: its openib BTL fails on Leonardo's ConnectX-6 and inter-node traffic falls back
# to TCP (2x slower per trajectory on 3 nodes, slower than 1 GPU on 2 nodes). The nvhpc 20.9 runtime is still
# needed for the OpenACC libraries.
module purge
module load profile/base gcc/12.2.0 openmpi/4.1.6--gcc--12.2.0-cuda-12.2
SDK=/leonardo/home/userexternal/ecalore0/nvidia/hpc_sdk/Linux_x86_64/20.9
export LD_LIBRARY_PATH=$SDK/compilers/lib:$LD_LIBRARY_PATH

cd $SLURM_SUBMIT_DIR
[ -f input ] || { echo "no input file in $PWD"; exit 1; }
cp -u $BUILD/rgen .

# one double-precision gauge configuration of the local lattice (576 bytes per site): required on nvhpc 20.9,
# otherwise a configuration read from file arrives on the GPU as zeros
LOCVOL=$(awk '/^LOC_N[0-3] /{v = (v ? v : 1) * $2} END{print v}' $BUILD/geom_defines.txt)
export PGI_ACC_BUFFERSIZE=$((576 * LOCVOL))
# export OPENSTAPLE_DSDC_EVERY=1             # parallel tempering builds only: dS/dc measurement period (0 = off)

# an empty program_status.txt (job killed while writing it) only triggers a warning: remove it
[ -f program_status.txt ] && [ ! -s program_status.txt ] && rm -f program_status.txt

run_main () {
	mpirun -np $SLURM_NTASKS $BUILD/src/main input    # under SLURM the environment reaches every node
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
