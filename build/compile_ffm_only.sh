#!/bin/bash
# Same environment/flags as script_compile_Open_StaPLE_leo.sh, but builds only fermion_flow_meas.
# Run from a build directory one level below the repo root (containing geom_defines.txt).
module load /leonardo/home/userexternal/ecalore0/nvidia/hpc_sdk/modulefiles/nvhpc/20.9
OPENMPI_LIB=/leonardo/home/userexternal/ecalore0/nvidia/hpc_sdk/Linux_x86_64/20.9/comm_libs/openmpi/openmpi-3.1.5
export MPILIB=$OPENMPI_LIB/lib
export MPIINC=$OPENMPI_LIB/include
C_comp=pgcc
C_comp_flags="-acc=noautopar -v -O3 -Minfo=all -ta=tesla:cc80 -DUSE_MPI_CUDA_AWARE -I${MPIINC} -U__GNUC__"
linker_flags="-acc=noautopar -v -O3 -Minfo=all -ta=tesla:cc80 -lmpi -L${MPILIB}"
../configure CC="${C_comp}" CFLAGS="${C_comp_flags}" LDFLAGS="${linker_flags}" CXX=pgc++ CXXFLAGS="-O3 -U__GNUC__" --prefix=${PWD} || exit 1
make -C src -j 32 fermion_flow_meas || exit 1
cp src/fermion_flow_meas .
