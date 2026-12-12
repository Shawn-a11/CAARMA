#!/bin/bash
# P3 Frozen Checkpoint Synthetic Speaker Quality Diagnostic (400 virtual IDs x 8 recordings = 3,200 views).
#SBATCH --job-name=vox1-100-p3-diag
#SBATCH --account=bcey-delta-gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48g
#SBATCH --gres=gpu:1
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

set -euo pipefail
HERE="$(pwd)"
OUT="$HERE/out"; mkdir -p "$OUT"
DATA_DIR=/u/sge2/data
ENV_DIR=/u/sge2/envs/caarma-pt28
CONFIG_PATH="${CAARMA_CONFIG:?set CAARMA_CONFIG}"
CKPT_PATH="${CAARMA_CKPT:?set CAARMA_CKPT}"
OUT_JSON="${CAARMA_DIAG_OUT:-$OUT/p3_synthetic_quality.json}"

export HF_HOME=/u/sge2/hf_cache
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$HERE/src:$HERE"
module reset >/dev/null 2>&1
module load pytorch-conda/2.8
source "$ENV_DIR/bin/activate"

LOCAL_VOX="/tmp/caarma_vox1_sge2"
mkdir -p "$LOCAL_VOX"
(
  flock -x 200
  if [ ! -f "$LOCAL_VOX/.ready" ]; then
    rm -rf "$LOCAL_VOX/dev" "$LOCAL_VOX/test"
    mkdir -p "$LOCAL_VOX/dev" "$LOCAL_VOX/test"
    unzip -q "$DATA_DIR/vox1_dev_wav.zip" -d "$LOCAL_VOX/dev"
    unzip -q "$DATA_DIR/vox1_test_wav.zip" -d "$LOCAL_VOX/test"
    touch "$LOCAL_VOX/.ready"
  fi
) 200>"$LOCAL_VOX/.lock"

DEV_ROOT="$LOCAL_VOX/dev/wav"
TRIAL_PATH="$DATA_DIR/veri_test.txt"
MANIFEST_CSV="$LOCAL_VOX/vox1_100_manifest.csv"
python tools/build_vox1_subset_manifest.py \
  --dev-root "$DEV_ROOT" \
  --trial-path "$TRIAL_PATH" \
  --num-speakers 100 \
  --seed 42 \
  --global-batch-size 200 \
  --out "$MANIFEST_CSV" >/dev/null

export CAARMA_TRAIN_MANIFEST="$MANIFEST_CSV"
export CAARMA_TRIAL_PATH="$TRIAL_PATH"
export CAARMA_VOX1_EVAL_ROOT="$LOCAL_VOX/test/wav"
export CAARMA_HUBERT_CACHE="$HF_HOME"
export CAARMA_RUN_ROOT="${CAARMA_RUN_ROOT:-/u/sge2/runs_vox1_100}"

python tools/diag_synthetic_quality.py \
  --config "$CONFIG_PATH" \
  --checkpoint "$CKPT_PATH" \
  --manifest "$MANIFEST_CSV" \
  --num-identities "${CAARMA_NUM_IDENTITIES:-400}" \
  --recordings-per-identity "${CAARMA_RECORDINGS_PER_ID:-8}" \
  --out "$OUT_JSON"
