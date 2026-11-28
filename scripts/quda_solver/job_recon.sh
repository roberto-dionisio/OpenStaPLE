#!/bin/bash
#SBATCH -A INF26_npqcd
#SBATCH -p boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time 00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=4
#SBATCH --mem=240000
#SBATCH --job-name=qs_recon
#SBATCH --output=/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs/quda_solver/logs/recon_%j.out
# Phase 2.2 item 4: QUDA's own multishift CG on 24^4 (1 GPU) and 24^3x6 x 4 GPUs, recon (precise:sloppy) pairs x sloppy
# double/single/half, 11 shifts with the masses of the production light approx_md, tol 1e-7.
source /leonardo_scratch/large/userexternal/rdionisi/benchmark/wt-solver/scripts/leonardo/quda_env.sh > /dev/null 2>&1
B=${QUDA_BUILD}/tests
MASSES="1.420202e-02 1.903907e-02 3.003114e-02 5.096973e-02 8.887921e-02 1.564789e-01 2.767971e-01 4.928443e-01 8.936126e-01 1.720436e+00 4.212479e+00"
echo "$(date -u +%FT%TZ)"
for NR in 1 4; do
  if [ $NR = 1 ]; then DIM="24 24 24 24"; GRID="1 1 1 1"; else DIM="24 24 24 6"; GRID="1 1 1 4"; fi
  # naive staggered instantiates recon 18/13/9 only (include/instantiate.h ReconstructStaggered); 12/8 abort
  for rr in ${RECONS:-"18:18" "13:13" "18:13" "18:9" "9:9"}; do rc=${rr%%:*}; rs=${rr##*:}; for ps in ${SLOPPY:-double single half}; do
    [ $rc = 18 ] && [ $rs = 18 ] && [ -n "$SKIP1818" ] && continue
    echo "######## NR=$NR recon=$rc recon_sloppy=$rs sloppy=$ps"
    srun -n $NR --ntasks-per-node=$NR -c 8 --gres=gpu:4 $B/staggered_invert_test --dslash-type staggered --dim $DIM --gridsize $GRID \
      --prec double --prec-sloppy $ps --recon $rc --recon-sloppy $rs --inv-type cg --solve-type direct-pc --solution-type mat-pc \
      --matpc even-even --tol 1e-7 --niter 20000 --mass 0.013399 --multishift 11 --multishift-masses $MASSES --nsrc 3 \
      --reliable-delta 0.1 --verify false --verbosity summarize 2>&1 | grep -E "solves, mean|ERROR"
    echo "######## exit ${PIPESTATUS[0]}"
  done; done
done
echo "done $(date -u +%FT%TZ)"
