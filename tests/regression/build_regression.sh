#!/bin/bash
# Build step of the old-stack regression suite (wrapper around tools/test, which cannot be used as is:
# it is interactive and does `git checkout` in the working tree, forbidden in the shared quda-port tree).
# Builds, with the old stack (nvhpc 20.9 + OpenMPI 3.1.5) and the flags of build/script_compile_Open_StaPLE_leo.sh,
#   REF = <ref commit> exported with `git archive` (no checkout) into $WORK/src_<ref>
#   NEW = the current working tree (out-of-tree builds build_reg8_{1r,2r} in the repo)
# for two geometries with the same global lattice 8^4: LOC 8^4 NRANKS_D3=1 and LOC 8^3x4 NRANKS_D3=2.
# usage: tests/regression/build_regression.sh [ref_commit=master]
set -e
REPO=$(cd "$(dirname "$0")/../.." && pwd)
REF=${1:-master}
REFH=$(git -C $REPO rev-parse --short $REF)
WORK=/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs/regression
mkdir -p $WORK
SRC=$WORK/src_$REFH
if [ ! -f $SRC/configure ]; then
	rm -rf $SRC; mkdir -p $SRC
	git -C $REPO archive --format=tar $REFH | tar -x -C $SRC
	# configure.ac uses `git rev-parse HEAD` for COMMIT_HASH: give the export a fake .git-less hash
	sed -i "s/^COMMIT_HASH=.*/COMMIT_HASH=$(git -C $REPO rev-parse $REFH)/" $SRC/configure.ac
	(cd $SRC && autoreconf -f -i > autoreconf.log 2>&1)
fi
# out-of-tree builds of the exported tree: reuse build_old_stack.sh with REPO pointing to the export
for g in "1r 8 1" "2r 4 2"; do
	set -- $g
	echo "== REF $REFH $1"; SRCREPO=$SRC bash $REPO/tests/baseline/build_old_stack.sh reg8_$1 TLSM 8 8 8 $2 $3 8
	echo "== NEW $1";       bash $REPO/tests/baseline/build_old_stack.sh reg8_$1 TLSM 8 8 8 $2 $3 8
done
echo "REF=$SRC NEW=$REPO (git $(git -C $REPO rev-parse --short HEAD))" > $WORK/builds.txt
