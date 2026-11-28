#!/bin/bash
# Builds tests/reference/dump_reference against the objects of an existing old-stack OpenStaPLE build
# (out-of-tree build dir made by tests/baseline/build_old_stack.sh), with the same compiler, DEFS and flags.
# usage: tests/reference/build_dump.sh <build_dir>      -> <build_dir>/reference/dump_reference
set -e
REPO=$(cd "$(dirname "$0")/../.." && pwd)
B=$(cd "$1" && pwd)
module load /leonardo/home/userexternal/ecalore0/nvidia/hpc_sdk/modulefiles/nvhpc/20.9
mk () { sed -n "s/^$1 = //p" $B/src/Makefile | head -1; }
CC=$(mk CC); DEFS=$(mk DEFS); CFLAGS=$(mk CFLAGS); LDFLAGS=$(mk LDFLAGS); LIBS=$(mk LIBS)
mkdir -p $B/reference
# library objects = everything except the objects that define main()
OBJS=$(cd $B/src && find . -name "*.o" | grep -v -E "^./OpenAcc/main.o$|^./tests_and_benchmarks/(deo_doe_test|hex_smearing_test|inverter_multishift_test).o$|^./tools/|^./RationalApprox/Remez/" | sort)
echo "compiling dump_reference against $B ($(echo $OBJS | wc -w) objects)"
eval $CC $DEFS -I$B/src -I$REPO/src $CFLAGS -c $REPO/tests/reference/dump_reference.c -o $B/reference/dump_reference.o > $B/reference/compile.log 2>&1 \
	|| { grep -E "PGC-S|PGC-F|error" $B/reference/compile.log | head -30; exit 1; }
(cd $B/src && eval $CC $CFLAGS $LDFLAGS -o $B/reference/dump_reference $B/reference/dump_reference.o $OBJS $LIBS) > $B/reference/link.log 2>&1 \
	|| { grep -i -E "error|undefined" $B/reference/link.log | head -30; exit 1; }
echo "built $B/reference/dump_reference"
