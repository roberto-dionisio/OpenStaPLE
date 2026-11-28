#!/bin/bash
# Build OpenStaPLE test executables (hex_smearing_test, deo_doe_test) with a given stack/flags variant,
# for the toolchain investigation (docs/BUILD_LEONARDO.md, "OpenStaPLE on the modern stack").
# usage: ostaple_variant_build.sh <name> <stack: old|nv245|nv2511> "<extra CFLAGS>" [targets...]
#   SRC (default: the wip/toolchain worktree), BASEFLAGS (override base C flags), GEOM (geom file)
set -e
name=$1; stack=$2; extra=$3; shift 3
targets=${@:-"hex_smearing_test deo_doe_test"}
SRC=${SRC:-/leonardo_scratch/large/userexternal/rdionisi/benchmark/wt-toolchain}
B=${SRC}/build_${name}
mkdir -p $B; cd $B
case $stack in
  old)  module load /leonardo/home/userexternal/ecalore0/nvidia/hpc_sdk/modulefiles/nvhpc/20.9
        MPI=/leonardo/home/userexternal/ecalore0/nvidia/hpc_sdk/Linux_x86_64/20.9/comm_libs/openmpi/openmpi-3.1.5
        MPIINC=$MPI/include; MPILIB=$MPI/lib; GPU="-ta=tesla:cc80"; CC=pgcc; CXX=pgc++ ;;
  nv245) module purge; module load profile/base nvhpc/24.5 hpcx-mpi/2.19
        MPIINC=$HPCX_MPI_INC; MPILIB=$HPCX_MPI_LIB; GPU="-gpu=cc80"; CC=nvc; CXX=nvc++ ;;
  nv2511) module purge; module load profile/base nvhpc/25.11 hpcx-mpi/2.25.1
        MPIINC=$HPCX_MPI_INC; MPILIB=$HPCX_MPI_LIB; GPU="-gpu=cc80"; CC=nvc; CXX=nvc++ ;;
esac
BASE=${BASEFLAGS:-"-acc=noautopar -O3 -Minfo=accel ${GPU} -DUSE_MPI_CUDA_AWARE -I${MPIINC} -U__GNUC__"}
CFL="$BASE $extra"
LDF=${LDFLAGS_OVERRIDE:-"-acc=noautopar -O3 ${GPU} -lmpi -L${MPILIB} $extra"}
GEOM=${GEOM:-/leonardo_scratch/large/userexternal/rdionisi/hex_discr/perf/nv24_1r/geom_defines.txt}
cp $GEOM geom_defines.txt
echo "variant $name stack $stack CFLAGS: $CFL" > variant.txt
echo "LDFLAGS: $LDF" >> variant.txt
[ -f Makefile ] || ${SRC}/configure CC="$CC" CFLAGS="$CFL" LDFLAGS="$LDF" CXX="$CXX" CXXFLAGS="-O3 -U__GNUC__" --prefix=$B > configure.log 2>&1
make -C src -j ${MAKEJ:-8} $targets > make.log 2>&1 && echo "BUILD OK $name" || { echo "BUILD FAILED $name"; tail -20 make.log; exit 1; }
