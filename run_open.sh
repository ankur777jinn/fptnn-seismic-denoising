#!/usr/bin/env bash
# Course datasets: 2 SEG synthetic models + 2D/3D land/marine field data (experiments/prep_open.py).
# Per dataset, two runs side by side (input SNR 0 dB for the noise-added test):
#   holdout : hold-out SURE, eps 0.1, NO clean data + TNN/SGK/PATCHUNET; raw data too for field sets
#   fresh   : fresh noise on the clean cube every batch + eps 0.1 (the setting that reproduces the paper)
# Datasets are spread over the GPUs in $GPUS.  Datasets whose cube is missing are skipped.
# Training uses random 32x32 patches of the frontal slices (DnCNN practice); inference on full slices.
# Usage:  STEPS=5000 GPUS="0 1 2" DATASETS="overthrust mobil2d poland2d marine3d" bash run_open.sh
set -uo pipefail
cd "$(dirname "$0")"
L=results/logs; mkdir -p $L
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
read -ra G <<< "${GPUS:-0 1 2}"
echo "[$(date +%H:%M:%S)] preparing cubes"
DS=${DATASETS:-overthrust salt mobil2d stratton3d poland2d marine3d}
(cd experiments && python prep_open.py $DS) 2>&1 | tee $L/prep_open.log
NET="--depth 17 --width 64 --steps ${STEPS:-10000} --batch 128 --div_probes 4 --eps_rel 0.1 --snr_in 0 --crop ${CROP:-32 32}"
pids=(); i=0
for d in $DS; do
  [[ -f data/raw/open/$d.npy ]] || { echo "skip $d (no cube)"; continue; }
  raw=""; [[ $d == overthrust || $d == salt ]] && raw="--skip_raw"     # synthetic: no raw-data test
  g=${G[$((i % ${#G[@]}))]}; i=$((i + 1))
  (cd experiments && CUDA_VISIBLE_DEVICES=$g python run_field.py --data $d $NET --val_frac 0.1 $raw --tag open_holdout) > $L/open_holdout_$d.log 2>&1 & pids+=($!)
  (cd experiments && CUDA_VISIBLE_DEVICES=$g python run_field.py --data $d $NET --fptnn_only --fresh_semi --skip_raw --tag open_fresh) > $L/open_fresh_$d.log 2>&1 & pids+=($!)
  echo "[$(date +%H:%M:%S)] started $d on GPU $g"
done
fail=0; for p in "${pids[@]}"; do wait $p || fail=1; done
echo "[$(date +%H:%M:%S)] finished (fail=$fail)"
grep -l -E "Traceback|Error" $L/open_*.log
grep -H -E "^\{|^(tnn|sgk|patchunet|fptnn) " $L/open_*.log
