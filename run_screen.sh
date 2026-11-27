#!/usr/bin/env bash
# Screen of unstated training details that could explain the paper's SURE numbers.
# 5-D synthetic, 0 and 5 dB input, 17x64 DnCNN, 10k steps x batch 128, 4-probe central SURE.
# 6 lanes side by side on one GPU; each lane writes its own results file.
# Usage:  CUDA_VISIBLE_DEVICES=1 bash run_screen.sh
#         SCREEN=2 CUDA_VISIBLE_DEVICES=1 bash run_screen.sh   (eps / fresh+eps follow-up, one variant per lane)
# Result: grep -h -- "->" results/logs/screen_*.log
set -uo pipefail
cd "$(dirname "$0")/experiments"
L=../results/logs; mkdir -p $L
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
NET="--data synth5d --depth 17 --width 64 --steps ${STEPS:-10000} --batch 128 --div_probes 4"
pids=()
[[ "${SCREEN:-1}" == "2" ]] && LANES="scr_eps3e-2 scr_eps1e-1 scr_fresh_eps1e-2 scr_fresh_eps1e-1"
for s in 0 5; do
  for pair in ${LANES:-"scr_base,scr_fresh" "scr_epsmax,scr_skiplp" "scr_eps1e-2,scr_eps1e-4"}; do
    pair=${pair//,/ }
    name="s${s}_${pair%% *}"
    python run_ablation.py $NET --snr $s --tag "screen_${name}" --variants $pair > $L/screen_${name}.log 2>&1 &
    pids+=($!)
  done
done
echo "[$(date +%H:%M:%S)] started ${#pids[@]} lanes (logs: results/logs/screen_*.log)"
fail=0; for p in "${pids[@]}"; do wait $p || fail=1; done
echo "[$(date +%H:%M:%S)] finished (fail=$fail)"
grep -h -E "===|->" $L/screen_*.log
