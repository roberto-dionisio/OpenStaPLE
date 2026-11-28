#!/bin/bash
# Out-of-tree build of OpenStaPLE with the OLD, production-proven stack
# (nvhpc 20.9 + bundled OpenMPI 3.1.5), same flags as build/script_compile_Open_StaPLE_leo.sh.
# usage: tests/baseline/build_old_stack.sh <name> <ACTION_TYPE> <LOC_N0> <LOC_N1> <LOC_N2> <LOC_N3> <NRANKS_D3> [make -j]
# creates <repo>/build_<name>/ (gitignored), writes geom_defines.txt there, configures and builds all
# bin_PROGRAMS. configure regenerates src/sp_* in the source tree, so configure steps are serialised
# with flock on <repo>/build_lock/configure.lock (never run two configures at the same time).
set -e
REPO=${SRCREPO:-$(cd "$(dirname "$0")/../.." && pwd)}   # SRCREPO: build another source tree (e.g. a git-archive export)
NAME=$1; ACT=$2; N0=$3; N1=$4; N2=$5; N3=$6; NR3=$7; J=${8:-8}
[ -z "$NR3" ] && { echo "usage: $0 name ACTION N0 N1 N2 LOC_N3 NRANKS_D3 [jobs]"; exit 1; }
[ $((N3 % 2)) -eq 0 ] || { echo "LOC_N3 must be even"; exit 1; }

module load /leonardo/home/userexternal/ecalore0/nvidia/hpc_sdk/modulefiles/nvhpc/20.9
OPENMPI_LIB=/leonardo/home/userexternal/ecalore0/nvidia/hpc_sdk/Linux_x86_64/20.9/comm_libs/openmpi/openmpi-3.1.5
export MPILIB=$OPENMPI_LIB/lib
export MPIINC=$OPENMPI_LIB/include
C_comp=pgcc
C_comp_flags="-acc=noautopar -v -O3 -Minfo=all -ta=tesla:cc80 -DUSE_MPI_CUDA_AWARE -I${MPIINC} -U__GNUC__"
linker_flags="-acc=noautopar -v -O3 -Minfo=all -ta=tesla:cc80 -lmpi -L${MPILIB}"
CXX_comp=pgc++
CXX_comp_flags="-O3 -U__GNUC__"

B=$REPO/build_$NAME
mkdir -p $B; cd $B
cat > geom_defines.txt <<GEOM
ACTION_TYPE $ACT
NREPLICAS ${NREP:-1}

LOC_N0 $N0
LOC_N1 $N1
LOC_N2 $N2
LOC_N3 $N3
NRANKS_D3 $NR3

DEODOETILE0 8
DEODOETILE1 8
DEODOETILE2 8
DEODOEGANG3 8

IMPSTAPTILE2 8
IMPSTAPTILE1 8
IMPSTAPTILE0 8
IMPSTAPGANG3 8

STAPTILE2 8
STAPTILE1 8
STAPTILE0 8
STAPGANG3 8

SIGMATILE2 8
SIGMATILE1 8
SIGMATILE0 8
SIGMAGANG3 8

COMPILER PGI
ARCH CC80
GEOM
echo "[$(date -u +%FT%TZ)] configure $NAME (git $(git -C $REPO rev-parse --short HEAD))"
mkdir -p $REPO/build_lock; flock $REPO/build_lock/configure.lock ../configure CC="${C_comp}" CFLAGS="${C_comp_flags}" LDFLAGS="${linker_flags}" \
	CXX="${CXX_comp}" CXXFLAGS="${CXX_comp_flags}" --prefix=$B > configure.log 2>&1
echo "[$(date -u +%FT%TZ)] make -j$J $NAME"
make -j$J > compile.log 2>&1 || { echo "BUILD FAILED, see $B/compile.log"; grep -n -E "PGC-S|PGC-F|error" compile.log | head -40; exit 2; }
echo "[$(date -u +%FT%TZ)] done $NAME"
ls -la src/ tools/ | grep -E "^-rwx"
