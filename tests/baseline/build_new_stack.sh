#!/bin/bash
# Out-of-tree build with the NEW stack (nvhpc 24.5 + gcc 12.2 + HPC-X 2.19), flags of
# scripts/quda_solver/build.sh (= build/script_compile_Open_StaPLE_leo_nvhpc24.sh without -Minfo).
# usage: tests/baseline/build_new_stack.sh <name> <ACTION> <LOC_N0> <LOC_N1> <LOC_N2> <LOC_N3> <NRANKS_D3> [jobs] [quda]
# env: SRCREPO = source tree (default: this repo), NREP = NREPLICAS (default 1), QUDA_INSTALL.
set -e
REPO=${SRCREPO:-$(cd "$(dirname "$0")/../.." && pwd)}
NAME=$1; ACT=$2; N0=$3; N1=$4; N2=$5; N3=$6; NR3=$7; J=${8:-8}; Q=$9
[ -z "$NR3" ] && { echo "usage: $0 name ACTION N0 N1 N2 LOC_N3 NRANKS_D3 [jobs] [quda]"; exit 1; }
module purge > /dev/null 2>&1
module load profile/base gcc/12.2.0 nvhpc/24.5 hpcx-mpi/2.19 > /dev/null 2>&1
QUDA_INSTALL=${QUDA_INSTALL:-/leonardo_work/INF26_npqcd/rdionisi/quda-install}
export OMPI_CC=nvc OMPI_CXX=nvc++
CF="-acc=noautopar -O3 -gpu=cc80 -DUSE_MPI_CUDA_AWARE -I${HPCX_MPI_INC} -U__GNUC__"
LF="-acc=noautopar -O3 -gpu=cc80 -lmpi -L${HPCX_MPI_LIB}"
QO=""; [ "$Q" = quda ] && QO="--with-quda=${QUDA_INSTALL} --with-quda-cuda=${QUDA_CUDA_HOME:-$NVHPC_HOME/Linux_x86_64/24.5/cuda/12.4}"
B=$REPO/build_$NAME; mkdir -p $B; cd $B
{ printf "ACTION_TYPE %s\nNREPLICAS %s\n\nLOC_N0 %s\nLOC_N1 %s\nLOC_N2 %s\nLOC_N3 %s\nNRANKS_D3 %s\n\n" $ACT ${NREP:-1} $N0 $N1 $N2 $N3 $NR3
  for k in DEODOE IMPSTAP STAP SIGMA; do for d in 0 1 2; do echo "${k}TILE$d 8"; done; echo "${k}GANG3 8"; done
  printf "\nCOMPILER PGI\nARCH CC80\n"; } > geom_defines.txt
echo "[$(date -u +%FT%TZ)] configure $NAME (new stack) $QO NREPLICAS ${NREP:-1}"
mkdir -p $REPO/build_lock
flock $REPO/build_lock/configure.lock ../configure CC=nvc CFLAGS="$CF" LDFLAGS="$LF" CXX=nvc++ CXXFLAGS="-O3 -U__GNUC__" $QO --prefix=$B > configure.log 2>&1 \
	|| { tail -20 configure.log; exit 1; }
make -j$J > make.log 2>&1 || { grep -n -i "error" make.log | head -30; exit 1; }
echo "[$(date -u +%FT%TZ)] done $NAME"
