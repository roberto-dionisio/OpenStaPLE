#!/bin/bash
# Same as build/script_compile_Open_StaPLE_leo.sh, with the current Leonardo stack:
# nvhpc 24.5 + HPC-X 2.19 (OpenMPI 4.1 + UCX/UCC, CUDA-aware), instead of nvhpc 20.9 + its OpenMPI 3.1.5.
module purge
module load profile/base
module load nvhpc/24.5 hpcx-mpi/2.19
C_comp=nvc
C_comp_flags="-acc=noautopar -O3 -Minfo=accel -gpu=cc80 -DUSE_MPI_CUDA_AWARE -I${HPCX_MPI_INC} -U__GNUC__"
linker_flags="-acc=noautopar -O3 -gpu=cc80 -lmpi -L${HPCX_MPI_LIB}"
CXX_comp=nvc++
CXX_comp_flags="-O3 -U__GNUC__"
if [ ! -f ../configure ]; then (cd .. && autoreconf -f -i); fi
if [ -f Makefile ];then make clean;fi
../configure CC="${C_comp}" CFLAGS="${C_comp_flags}" LDFLAGS="${linker_flags}" CXX="${CXX_comp}" CXXFLAGS="${CXX_comp_flags}" --prefix=${PWD}
make -j 32
cp tools/rgen .
