#!/bin/bash
# Run matched-epoch 2-video Fair Eval + Frozen Checkpoint Layer Diagnostics + Shared Gradient Diagnostics on Delta.
# Reuses /tmp/caarma_vox1_sge2 and saved checkpoints without cancelling or disturbing any running jobs.
#SBATCH --job-name=v1-2v-diag
#SBATCH --account=bcey-delta-gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48g
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

set -euo pipefail
HERE="$(pwd)"
OUT="${DIAG_OUT_DIR:-/u/sge2/runs_vox1_scarce2v/diag_outputs}"
mkdir -p "$OUT"
DATA_DIR=/u/sge2/data
ENV_DIR=/u/sge2/envs/caarma-pt28
export HF_HOME=/u/sge2/hf_cache PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$HERE/src:$HERE"

module reset >/dev/null 2>&1
module load pytorch-conda/2.8
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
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
EVAL_ROOT="$LOCAL_VOX/test/wav"
TRIAL_PATH="$DATA_DIR/veri_test.txt"
MANIFEST_CSV="$LOCAL_VOX/vox1_scarce2v_1211_manifest.csv"
python tools/build_vox1_subset_manifest.py \
  --dev-root "$DEV_ROOT" --trial-path "$TRIAL_PATH" \
  --num-speakers 1211 --max-videos-per-speaker 2 --min-videos-per-speaker 2 \
  --seed 42 --global-batch-size 200 --out "$MANIFEST_CSV" >/dev/null

export CAARMA_TRAIN_MANIFEST="$MANIFEST_CSV"
export CAARMA_TRIAL_PATH="$TRIAL_PATH"
export CAARMA_VOX1_EVAL_ROOT="$EVAL_ROOT"
export CAARMA_HUBERT_CACHE="$HF_HOME"
export CAARMA_RUN_ROOT=/u/sge2/runs_vox1_scarce2v

B0_RUN="/u/sge2/runs_vox1_scarce2v/vox1_scarce2v_b0-e10ca691"
PPHL_RUN="/u/sge2/runs_vox1_scarce2v/vox1_scarce2v_prepool_hl-9f1d108b"

echo "== 1. Fair Matched-Epoch Evaluation + Per-Trial Scores + Paired Bootstrap =="
python -u tools/diag_2v_suite.py fair-eval \
  --b0-run "$B0_RUN" \
  --cand-run "$PPHL_RUN" \
  --trial-path "$TRIAL_PATH" \
  --eval-root "$EVAL_ROOT" \
  --out-dir "$OUT/fair_eval" \
  --epochs "${DIAG_EPOCHS:-44,49,54,55,56,57,58,59}" \
  --device cuda

echo "== 2. Frozen Layer-by-Layer Variance & Geometry Diagnostics (matched epoch) =="
B0_CKPT="${DIAG_B0_CKPT:-$B0_RUN/checkpoints/last5_eepoch=59.ckpt}"
test -s "$B0_CKPT" || B0_CKPT="$B0_RUN/checkpoints/last.ckpt"
PPHL_CKPT="${DIAG_PPHL_CKPT:-$PPHL_RUN/checkpoints/last5_eepoch=59.ckpt}"
test -s "$PPHL_CKPT" || PPHL_CKPT="$PPHL_RUN/checkpoints/last.ckpt"

python -u tools/diag_2v_suite.py layer-diag \
  --config configs/experiments/vox1_scarce2v_b0.yaml \
  --checkpoint "$B0_CKPT" \
  --train-manifest "$MANIFEST_CSV" \
  --trial-path "$TRIAL_PATH" \
  --eval-root "$EVAL_ROOT" \
  --out-json "$OUT/layer_diag_b0.json" \
  --device cuda

python -u tools/diag_2v_suite.py layer-diag \
  --config configs/experiments/vox1_scarce2v_prepool_hl.yaml \
  --checkpoint "$PPHL_CKPT" \
  --train-manifest "$MANIFEST_CSV" \
  --trial-path "$TRIAL_PATH" \
  --eval-root "$EVAL_ROOT" \
  --out-json "$OUT/layer_diag_prepool_hl.json" \
  --device cuda

echo "== 3. Shared Encoder Gradient Diagnostics on Pre-Pool HL checkpoint =="
python -u tools/diag_2v_suite.py grad-diag \
  --config configs/experiments/vox1_scarce2v_prepool_hl.yaml \
  --checkpoint "$PPHL_CKPT" \
  --num-batches "${DIAG_GRAD_BATCHES:-5}" \
  --out-json "$OUT/grad_diag_prepool_hl.json" \
  --device cuda
