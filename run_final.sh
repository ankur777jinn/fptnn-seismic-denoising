#!/usr/bin/env bash
# Final runs: (a) redo the 5 4-D sweep runs whose JSON was lost to the disk quota,
# (b) field data with the reproducing setting (eps = 0.1 sigma), semi-synthetic test
#     with and without fresh noise; the raw field run is always plain SURE (no clean data).
# Usage:  CUDA_VISIBLE_DEVICES=1 bash run_final.sh
set -uo pipefail
cd "$(dirname "$0")"
L=results/logs; mkdir -p $L/old_quota
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# 4-D runs that printed a result but could not save it -> move the logs so run_sweep.sh redoes them
for s in -5 -2.5 5 7.5 10; do
  f=$L/sweep_hyper4d_s${s}_scr_fresh_eps1e-1.log
  j=results/sweep_s${s}_scr_fresh_eps1e-1_ablation_hyper4d.json
  [[ -s $j ]] || { rm -f $j; [[ -f $f ]] && mv $f $L/old_quota/; }   # -s: an empty file means the save failed
done
NET="--depth 17 --width 64 --steps ${STEPS:-10000} --batch 128 --div_probes 4 --eps_rel 0.1 --fptnn_only"
(cd experiments && python run_field.py $NET --tag fld_eps   > ../$L/field_eps.log 2>&1) & p1=$!
(cd experiments && python run_field.py $NET --tag fld_fresh --fresh_semi > ../$L/field_fresh.log 2>&1) & p2=$!
MAXJOBS=${MAXJOBS:-5} bash run_sweep.sh > $L/final_sweep.log 2>&1 & p3=$!
echo "[$(date +%H:%M:%S)] started: 2 field runs + 4-D re-runs (logs: results/logs/field_*.log, final_sweep.log)"
fail=0; for p in $p1 $p2 $p3; do wait $p || fail=1; done
echo "[$(date +%H:%M:%S)] finished (fail=$fail)"
grep -h -E "semi-synthetic|\{'fptnn'|^fptnn" $L/field_*.log
grep -h -E "===|-> " $L/sweep_hyper4d_*.log
