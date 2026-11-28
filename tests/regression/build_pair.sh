#!/bin/bash
# Builds a REF/NEW pair of source trees for the old-stack regression suite, without touching the working tree.
# usage: tests/regression/build_pair.sh <label> <ref-spec> <new-spec>
#   spec = <commit-ish>          : `git archive` of that commit
#        = merge:<branch>         : HEAD + the src/ changes of <branch> since its merge-base with HEAD
#                                   (= what a merge of <branch> into quda-port would build)
# Trees go to runs/regression/<label>/{ref,new}; each gets build_reg8_1r (LOC 8^4) and build_reg8_2r (LOC 8^3x4).
# Then: REFSRC=.../ref NEWSRC=.../new sbatch tests/regression/job_regression.sh
set -e
REPO=$(cd "$(dirname "$0")/../.." && pwd)
L=$1; W=/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs/regression/$1
mkdir -p $W
export_tree () { # spec dir
	local spec=$1 d=$2 base
	rm -rf $d; mkdir -p $d
	if [[ $spec == merge:* ]]; then
		local br=${spec#merge:}
		git -C $REPO archive --format=tar HEAD | tar -x -C $d
		base=$(git -C $REPO merge-base HEAD $br)
		git -C $REPO diff $base $br -- src | (cd $d && patch -p1 --no-backup-if-mismatch > patch.log)
		echo "HEAD $(git -C $REPO rev-parse --short HEAD) + diff $(git -C $REPO rev-parse --short $base)..$(git -C $REPO rev-parse --short $br) -- src" > $d/SOURCE
	else
		git -C $REPO archive --format=tar $spec | tar -x -C $d
		echo "$(git -C $REPO rev-parse --short $spec)" > $d/SOURCE
	fi
	sed -i "s/^COMMIT_HASH=.*/COMMIT_HASH=$(git -C $REPO rev-parse HEAD)/" $d/configure.ac
	(cd $d && autoreconf -f -i > autoreconf.log 2>&1)
}
export_tree $2 $W/ref; export_tree $3 $W/new
for t in ref new; do for g in "1r 8 1" "2r 4 2"; do set -- $g
	SRCREPO=$W/$t bash $REPO/tests/baseline/build_old_stack.sh reg8_$1 TLSM 8 8 8 $2 $3 16 | grep -E "done|FAIL"
done; done
echo "REF: $(cat $W/ref/SOURCE)   NEW: $(cat $W/new/SOURCE)" | tee $W/SOURCES
