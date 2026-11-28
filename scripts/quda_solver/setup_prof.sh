#!/bin/bash
# Profile run directories: production 24^4 setup (NmdSteps 14, residues 1e-7/1e-8, 2 stout), Ntraj 3,
# no cooling measurement, UseQuda 0/1, 1 and 4 ranks: runs/quda_solver/prof_r{1,4}_q{0,1}[_tag]
# usage: setup_prof.sh [tag] [extra sed expression applied to the input]
set -e
BENCH=/leonardo_scratch/large/userexternal/rdionisi/benchmark
REF=$BENCH/runs/baseline_24c24/ref
RUNS=$BENCH/runs/quda_solver
TAG=${1:+_$1}; EXTRA=${2:-s/^\$//}
for NR in 1 4; do for Q in 0 1; do
  D=$RUNS/prof_r${NR}_q$Q$TAG; mkdir -p $D; cp $REF/*.REMEZ $D/
  cp $REF/stored_conf.07000 $D/save_conf; rm -f $D/rgstatus.bin* $D/md_diagnostics* $D/gauge_obs* $D/input?*
  sed -e "s#^NRanks .*#NRanks                        $NR#" \
      -e "s#^Ntraj .*#Ntraj                         3#" \
      -e "s#^ThermNtraj .*#ThermNtraj                    0#" \
      -e "s#^StoreConfInterval .*#StoreConfInterval             1000#" \
      -e "s#^MeasCool .*#MeasCool                      0#" \
      -e "s#^MeasStout .*#MeasStout                     0#" \
      -e "s#^Seed .*#Seed                          12345#" \
      -e "s#^mixedPrecisionDelta .*#mixedPrecisionDelta           1.000000e-01\nUseQuda                       $Q\nQudaSloppyPrecision           0\nQudaReliableDelta             0.1\nQudaVerbosity                 1#" \
      -e "$EXTRA" $REF/input > $D/input
  [ $NR = 1 ] && sed -i "s/^device_choice .*/device_choice                 $((2+Q))/" $D/input
done; done
ls -d $RUNS/prof_*$TAG
