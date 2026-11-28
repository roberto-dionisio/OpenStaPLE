#!/bin/bash
# Prepare a baseline run directory from the user's production setup (copied, never modified in place).
# usage: tests/baseline/make_run.sh <rundir> <nranks> <ntraj> <maxruntime_s> <meascool 0|1> [seed] [nx ny nz nt]
# The reference files (input, *.REMEZ, stored_conf.07000) are copies in
#   /leonardo_scratch/large/userexternal/rdionisi/benchmark/runs/baseline_24c24/ref
# taken from new_LCP/L24_T24_b3.750/run1 (input unchanged except for the lines edited below).
set -e
RUNS=/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs
REF=${REF:-$RUNS/baseline_24c24/ref}
CONF=${CONF:-$REF/stored_conf.07000}
D=$1; NR=$2; NT=$3; MAXT=$4; COOL=$5; SEED=${6:-12345}
[ -z "$COOL" ] && { echo "usage: $0 rundir nranks ntraj maxruntime meascool [seed] [nx ny nz nt]"; exit 1; }
mkdir -p $D
cp $REF/*.REMEZ $D/
[ -n "$CONF" ] && [ "$CONF" != none ] && cp $CONF $D/save_conf
NPN=$(( NR < 4 ? NR : 4 ))
sed -e "s/^Ntraj .*/Ntraj                         $NT/" \
    -e "s/^ThermNtraj .*/ThermNtraj                    0/" \
    -e "s/^MaxRunTimeS .*/MaxRunTimeS                   $MAXT/" \
    -e "s/^Seed .*/Seed                          $SEED/" \
    -e "s/^MeasCool .*/MeasCool                      $COOL/" \
    -e "s/^NProcPerNode .*/NProcPerNode                  $NPN/" \
    -e "s/^NRanks .*/NRanks                        $NR/" \
    $REF/input > $D/input
if [ -n "${10}" ]; then
	sed -i -e "s/^nx .*/nx                            $7/" -e "s/^ny .*/ny                            $8/" \
	       -e "s/^nz .*/nz                            $9/" -e "s/^nt .*/nt                            ${10}/" $D/input
fi
diff $REF/input $D/input || true
