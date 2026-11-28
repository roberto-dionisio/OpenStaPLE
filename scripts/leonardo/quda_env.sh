# Source this file: environment for building/running QUDA (and OpenStaPLE+QUDA) on Leonardo Booster.
# Stack "nvhpc245-hpcx219": nvcc 12.4 (bundled with nvhpc/24.5) + gcc 12.2 host compiler + HPC-X 2.19
# (OpenMPI 4.1.7, UCX, CUDA-aware, built against CUDA 12.4 by NVIDIA).  See docs/BUILD_LEONARDO.md.
module purge
module load profile/base gcc/12.2.0 nvhpc/24.5 hpcx-mpi/2.19 cmake/3.27.9 ninja/1.11.1

# nvhpc sets CC/CXX to nvc/nvc++; QUDA is built with nvcc + g++ as host compiler.
export CC=gcc CXX=g++
# use the real toolkit dir (Linux_x86_64/24.5/cuda/bin is a symlink farm without targets/ -> CMake cannot find cudart)
export CUDA_HOME=${NVHPC_HOME}/Linux_x86_64/24.5/cuda/12.4
export CUDACXX=${CUDA_HOME}/bin/nvcc
# The HPC-X wrappers default to nvc/nvc++: make them use gcc/g++ for QUDA (OpenStaPLE overrides this).
export OMPI_CC=gcc OMPI_CXX=g++

export QUDA_STACK=nvhpc245-hpcx219
export QUDA_SRC=/leonardo_work/INF26_npqcd/rdionisi/quda/src
export QUDA_BUILD=/leonardo_work/INF26_npqcd/rdionisi/quda/build-${QUDA_STACK}
export QUDA_INSTALL=/leonardo_work/INF26_npqcd/rdionisi/quda-install
export QUDA_RESOURCE_PATH=/leonardo_work/INF26_npqcd/rdionisi/quda/tunecache
export LD_LIBRARY_PATH=${QUDA_INSTALL}/lib:${LD_LIBRARY_PATH}
