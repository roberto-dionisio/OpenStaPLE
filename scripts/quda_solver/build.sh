#!/bin/bash
# Out-of-tree build of OpenStaPLE + QUDA (nvhpc 24.5 + HPC-X 2.19, the stack libquda was built with).
# usage: scripts/quda_solver/build.sh <name> <ACTION_TYPE> <LOC_N0> <LOC_N1> <LOC_N2> <LOC_N3> <NRANKS_D3> [jobs] [noquda]
# creates <repo>/build_<name>/ (gitignored). Flags = build/script_compile_Open_StaPLE_leo_nvhpc24.sh
# (without -Minfo) + --with-quda=$QUDA_INSTALL unless the 9th argument is "noquda".
set -e
REPO=$(cd "$(dirname "$0")/../.." && pwd)
NAME=$1; ACT=$2; N0=$3; N1=$4; N2=$5; N3=$6; NR3=$7; J=${8:-8}; NOQUDA=$9
[ -z "$NR3" ] && { echo "usage: $0 name ACTION N0 N1 N2 LOC_N3 NRANKS_D3 [jobs] [noquda]"; exit 1; }
module purge
module load profile/base gcc/12.2.0 nvhpc/24.5 hpcx-mpi/2.19
QUDA_INSTALL=${QUDA_INSTALL:-/leonardo_work/INF26_npqcd/rdionisi/quda-install}
export OMPI_CC=nvc OMPI_CXX=nvc++
C_comp=nvc
C_comp_flags="-acc=noautopar -O3 -gpu=cc80 -DUSE_MPI_CUDA_AWARE -I${HPCX_MPI_INC} -U__GNUC__"
linker_flags="-acc=noautopar -O3 -gpu=cc80 -lmpi -L${HPCX_MPI_LIB}"
CXX_comp=nvc++
CXX_comp_flags="-O3 -U__GNUC__"
QUDA_OPT="--with-quda=${QUDA_INSTALL} --with-quda-cuda=${QUDA_CUDA_HOME:-$NVHPC_HOME/Linux_x86_64/24.5/cuda/12.4}"
[ "$NOQUDA" = "noquda" ] && QUDA_OPT=""

cd $REPO
if [ ! -f configure ] || [ configure.ac -nt configure ] || [ src/Makefile.am -nt configure ]; then
  autoreconf -f -i
fi
B=$REPO/build_$NAME
mkdir -p $B; cd $B
cat > geom_defines.txt <<GEOM
ACTION_TYPE $ACT
NREPLICAS 1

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
echo "[$(date -u +%FT%TZ)] configure $NAME (git $(git -C $REPO rev-parse --short HEAD)) $QUDA_OPT"
mkdir -p $REPO/build_lock
flock $REPO/build_lock/configure.lock ../configure CC="${C_comp}" CFLAGS="${C_comp_flags}" LDFLAGS="${linker_flags}" \
  CXX="${CXX_comp}" CXXFLAGS="${CXX_comp_flags}" $QUDA_OPT --prefix=${B} > configure.log 2>&1 || { tail -30 configure.log; exit 1; }
make -j $J > make.log 2>&1 || { grep -n -i "error" make.log | head -40; exit 1; }
echo "[$(date -u +%FT%TZ)] built $NAME: $(ls src/ | grep -c -v '\.')"
