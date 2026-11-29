#!/bin/bash
# G-bit build matrix (Phase 4 R0, docs/PHASE4_DESIGN.md §1.5): from a git ref, export the tree (no checkout) to
# runs/matrix/<label>/src and build every geometry with the old stack (nvhpc 20.9 + OpenMPI 3.1.5), the new stack
# (nvhpc 24.5 + HPC-X) and the new stack --with-quda.
# usage: tests/matrix/build_matrix.sh <git-ref> <label> [jobs]
# builds: <src>/build_<stack>_<geom>, stack in {old,new,newq}; list in GEOMS below. Log: runs/matrix/<label>/build.log
# STATUS: R0 work in progress — builds are scripted; the gate job (tests/matrix/job_gate.sh) is not validated yet.
set -e
REPO=$(cd "$(dirname "$0")/../.." && pwd)
REF=$1; L=$2; J=${3:-12}
M=/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs/matrix/$L; S=$M/src
GEOMS="t24_1r:TLSM:24:24:24:24:1 t24_2r:TLSM:24:24:24:12:2 t24_4r:TLSM:24:24:24:6:4 t32_4r:TLSM:24:24:24:8:4
t32_8r:TLSM:24:24:24:4:8 t8_1r:TLSM:8:8:8:8:1 t8_2r:TLSM:8:8:8:4:2 d8_2r:DBW2:8:8:8:4:2 w8_2r:WILSON:8:8:8:4:2"
mkdir -p $M
if [ ! -f $S/configure ]; then
	rm -rf $S; mkdir -p $S
	git -C $REPO archive $REF | tar -x -C $S
	git -C $REPO rev-parse $REF > $S/SOURCE
	sed -i "s/^COMMIT_HASH=.*/COMMIT_HASH=$(git -C $REPO rev-parse $REF)/" $S/configure.ac
	(cd $S && autoreconf -f -i > autoreconf.log 2>&1)
fi
export SRCREPO=$S
# ONLY="t8_1r t8_2r ...": build a subset; PAR=1: all geometries at once (default: one geometry at a time)
for g in $GEOMS; do IFS=: read n a n0 n1 n2 n3 nr <<< "$g"
	[ -n "$ONLY" ] && [[ " $ONLY " != *" $n "* ]] && continue
	( bash $REPO/tests/baseline/build_old_stack.sh old_$n $a $n0 $n1 $n2 $n3 $nr $J | grep -E "done|FAIL" ) >> $M/build.log 2>&1 &
	( bash $REPO/tests/baseline/build_new_stack.sh new_$n $a $n0 $n1 $n2 $n3 $nr $J | grep -E "done|rror" ) >> $M/build.log 2>&1 &
	( bash $REPO/tests/baseline/build_new_stack.sh newq_$n $a $n0 $n1 $n2 $n3 $nr $J quda | grep -E "done|rror" ) >> $M/build.log 2>&1 &
	[ "$PAR" = 1 ] || wait   # one geometry at a time (3 builds in parallel; configures are serialised by flock)
done; wait
echo "[$(date -u +%FT%TZ)] matrix $L ($REF) built: $(ls -d $S/build_*/src/main 2>/dev/null | wc -l) / 27 binaries" | tee -a $M/build.log
