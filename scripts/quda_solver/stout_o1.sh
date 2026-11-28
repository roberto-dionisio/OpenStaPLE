#!/bin/bash
# Interim workaround for nvhpc>=24.5 miscompile #2 (compute_sigma, docs/BUILD_LEONARDO.md): rebuild
# OpenAcc/stouting.o of an existing build directory with -O1 -Minline instead of -O3 and relink.
# usage: scripts/quda_solver/stout_o1.sh <build dir>
set -e
B=$(cd $1 && pwd)
module purge > /dev/null 2>&1
module load profile/base gcc/12.2.0 nvhpc/24.5 hpcx-mpi/2.19 > /dev/null 2>&1
cd $B/src
CF=$(grep "^CFLAGS = " Makefile | sed 's/^CFLAGS = //' | sed 's/-O3/-O1 -Minline/')
rm -f OpenAcc/stouting.o
make OpenAcc/stouting.o CFLAGS="$CF" > stout_o1.log 2>&1
make -j8 >> stout_o1.log 2>&1
echo "stouting.o rebuilt with: $CF"
