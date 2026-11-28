#!/bin/bash
# Creates run directories for quda_solver_test under $RUNS (default benchmark/runs/quda_solver):
#   conf_r{1,2,4}: 24^4 reference conf (read only), Charge 0, MuOverPiT 0 (production setup)
#   rnd_r{1,2,4} : random conf (EpsGen 0.25, generated in memory), Charge/MuOverPiT/bz/ex nonzero
# Inputs derived from the validator's reference input (runs/baseline_24c24/ref/input); REMEZ files copied.
set -e
BENCH=/leonardo_scratch/large/userexternal/rdionisi/benchmark
REF=$BENCH/runs/baseline_24c24/ref
RUNS=${RUNS:-$BENCH/runs/quda_solver}
mkdir -p $RUNS
for NR in 1 2 4; do
  for KIND in conf rnd; do
    D=$RUNS/${KIND}_r$NR; mkdir -p $D
    cp $REF/*.REMEZ $D/
    if [ $KIND = conf ]; then CONF=$REF/stored_conf.07000; else CONF=$D/no_such_conf_random_start; fi
    sed -e "s#^SaveConfName .*#SaveConfName                  $CONF#" \
        -e "s#^NRanks .*#NRanks                        $NR#" \
        -e "s#^VerbosityLv .*#VerbosityLv                   2#" \
        -e "s#^MaxCGIterations .*#MaxCGIterations               10000#" \
        -e "s#^SaveAllAtEnd .*#SaveAllAtEnd                  0#" \
        -e "s#^mixedPrecisionDelta .*#mixedPrecisionDelta           1.000000e-01\nUseQuda                       1\nQudaSloppyPrecision           0\nQudaReliableDelta             0.1\nQudaVerbosity                 1#" \
        $REF/input > $D/input
    if [ $KIND = rnd ]; then
      # light: Charge 2, MuOverPiT 0.3; strange: Charge -1, MuOverPiT 0.15; bz = 3 quanta, ex = 1 quantum
      python3 - $D/input <<'PY'
import sys
p=sys.argv[1]; L=open(p).read().split('\n'); out=[]; fl=-1
for l in L:
    if l.startswith('FlavourParameters'): fl+=1
    if l.startswith('Charge') and fl>=0: l='Charge                        %s' % ('2' if fl==0 else '-1')
    if l.startswith('MuOverPiT') and fl>=0: l='MuOverPiT                     %s' % ('0.3' if fl==0 else '0.15')
    if l.startswith('bz '): l='bz                            3.000000e+00'
    if l.startswith('ex '): l='ex                            1.000000e+00'
    out.append(l)
open(p,'w').write('\n'.join(out))
PY
    fi
  done
done
grep -n "SaveConfName\|NRanks\|Charge\|MuOverPiT\|^bz\|^ex\|UseQuda\|QudaVerb" $RUNS/rnd_r2/input

# HMC runs with main (UseQuda 0 vs 1), 1 short trajectory from the reference conf (copied: main overwrites it)
for NR in 1 4; do
  for Q in 0 1; do
    D=$RUNS/hmc_r${NR}_q$Q; mkdir -p $D
    cp $REF/*.REMEZ $D/
    [ -f $D/save_conf ] || cp $REF/stored_conf.07000 $D/save_conf
    sed -e "s#^NRanks .*#NRanks                        $NR#" \
        -e "s#^Ntraj .*#Ntraj                         1#" \
        -e "s#^ThermNtraj .*#ThermNtraj                    0#" \
        -e "s#^NmdSteps .*#NmdSteps                      4#" \
        -e "s#^StoreConfInterval .*#StoreConfInterval             1000#" \
        -e "s#^MeasCool .*#MeasCool                      0#" \
        -e "s#^MeasStout .*#MeasStout                     0#" \
        -e "s#^SaveAllAtEnd .*#SaveAllAtEnd                  0#" \
        -e "s#^MaxCGIterations .*#MaxCGIterations               10000#" \
        -e "s#^mixedPrecisionDelta .*#mixedPrecisionDelta           1.000000e-01\nUseQuda                       $Q\nQudaSloppyPrecision           0\nQudaReliableDelta             0.1\nQudaVerbosity                 1#" \
        $REF/input > $D/input
  done
done
