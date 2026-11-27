#!/usr/bin/env bash
# Full noise sweep with the setting that reproduces the paper's SURE numbers:
# fresh noise on the clean slices every batch + divergence step eps = 0.1 sigma.
# 5-D at the paper's 5 levels, 4-D at 7 levels, plus an eps = 0.3 check (5-D, 0 and 5 dB).
# One run per lane, all side by side on one GPU.
# Usage:  CUDA_VISIBLE_DEVICES=1 bash run_sweep.sh
set -uo pipefail
cd "$(dirname "$0")/experiments"
L=../results/logs; mkdir -p $L
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
NET="--depth 17 --width 64 --steps ${STEPS:-10000} --batch 128 --div_probes 4"
pids=()
run() {  # data snr variant
  python run_ablation.py $NET --data $1 --snr $2 --tag "sweep_s$2_$3" --variants $3 > $L/sweep_$1_s$2_$3.log 2>&1 &
  pids+=($!)
}
for s in -5 -2.5 0 2.5 5; do run synth5d $s scr_fresh_eps1e-1; done
for s in -5 -2.5 0 2.5 5 7.5 10; do run hyper4d $s scr_fresh_eps1e-1; done
for s in 0 5; do run synth5d $s scr_fresh_eps3e-1; done
echo "[$(date +%H:%M:%S)] started ${#pids[@]} lanes (logs: results/logs/sweep_*.log)"
fail=0; for p in "${pids[@]}"; do wait $p || fail=1; done
echo "[$(date +%H:%M:%S)] finished (fail=$fail)"
grep -h -E "===|-> " $L/sweep_*.log
