#!/usr/bin/env bash
# Full noise sweep with the setting that reproduces the paper's SURE numbers:
# fresh noise on the clean slices every batch + divergence step eps = 0.1 sigma.
# 5-D at the paper's 5 levels, 4-D at 7 levels, plus an eps = 0.3 check (5-D, 0 and 5 dB).
# At most MAXJOBS runs at a time on one GPU (each takes 10-14 GB); runs whose log
# already ends with a result are skipped, so a crashed sweep can simply be restarted.
# Usage:  CUDA_VISIBLE_DEVICES=1 MAXJOBS=5 bash run_sweep.sh
set -uo pipefail
cd "$(dirname "$0")/experiments"
L=../results/logs; mkdir -p $L
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
NET="--depth 17 --width 64 --steps ${STEPS:-10000} --batch 128 --div_probes 4"
MAXJOBS=${MAXJOBS:-5}
fail=0; n=0
run() {  # data snr variant
  local log=$L/sweep_$1_s$2_$3.log
  if grep -q -- "-> " "$log" 2>/dev/null; then echo "skip $1 $2 $3 (done)"; return; fi
  while (( $(jobs -rp | wc -l) >= MAXJOBS )); do wait -n || fail=1; done
  echo "[$(date +%H:%M:%S)] start $1 $2 dB $3"
  python run_ablation.py $NET --data $1 --snr $2 --tag "sweep_s$2_$3" --variants $3 > "$log" 2>&1 &
  n=$((n + 1))
}
for s in 0 2.5 -5 -2.5 5 7.5 10; do run hyper4d $s scr_fresh_eps1e-1; done
for s in -5 -2.5 0 2.5 5; do run synth5d $s scr_fresh_eps1e-1; done
for s in 0 5; do run synth5d $s scr_fresh_eps3e-1; done
while (( $(jobs -rp | wc -l) > 0 )); do wait -n || fail=1; done
echo "[$(date +%H:%M:%S)] finished $n runs (fail=$fail)"
grep -l -E "Traceback|Error" $L/sweep_*.log
grep -h -E "===|-> " $L/sweep_*.log
