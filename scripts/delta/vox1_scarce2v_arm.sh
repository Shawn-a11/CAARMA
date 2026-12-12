#!/bin/bash
# Reusable 2-video scarce-session 1,211-speaker VoxCeleb1 launcher for NCSA Delta (1 x A100/A40):
#   - Default config: configs/experiments/vox1_scarce2v_b0.yaml (Pure MFA + Cosine Ep 32->59, saves before_ep16.ckpt)
#   - Branch Pre-Pool High-Leverage arm from B0 ep-15 via env vars:
#       CAARMA_CONFIG=configs/experiments/vox1_scarce2v_prepool_hl.yaml
#       CAARMA_RESUME_CKPT=/u/sge2/runs_vox1_scarce2v/vox1_scarce2v_b0-<hash8>/checkpoints/before_ep16.ckpt
#       CAARMA_RESUME_MODE=branch
#SBATCH --job-name=vox1-2v-arm
#SBATCH --account=bcey-delta-gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=60g
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

set -euo pipefail
HERE="$(pwd)"
test -f "$HERE/tools/build_vox1_subset_manifest.py" -a -d "$HERE/src/caarma" || { echo "WRONG_WORKDIR $HERE"; exit 2; }
OUT="$HERE/out"; mkdir -p "$OUT"
DATA_DIR=/u/sge2/data
RUN_DIR="${CAARMA_RUN_ROOT:-/u/sge2/runs_vox1_scarce2v}"
mkdir -p "$DATA_DIR" "$RUN_DIR"
ENV_DIR=/u/sge2/envs/caarma-pt28
CONFIG_PATH="${CAARMA_CONFIG:-configs/experiments/vox1_scarce2v_b0.yaml}"
MAX_VIDEOS="${CAARMA_MAX_VIDEOS:-2}"

export HF_HOME=/u/sge2/hf_cache
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$HERE/src:$HERE"
export NCCL_DEBUG=WARN
echo "COMMIT $(cat COMMIT 2>/dev/null || echo unknown)  CONFIG $CONFIG_PATH  MAX_VIDEOS $MAX_VIDEOS  NODE $(hostname)  START $(date -u +%FT%TZ)"

module reset >/dev/null 2>&1
module load pytorch-conda/2.8
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
df -h /u/sge2 /tmp
source "$ENV_DIR/bin/activate"

DEV_ZIP="$DATA_DIR/vox1_dev_wav.zip"
TEST_ZIP="$DATA_DIR/vox1_test_wav.zip"
TRIAL_PATH="${CAARMA_TRIAL_PATH:-$DATA_DIR/veri_test.txt}"

echo "== 1. Verify pre-staged VoxCeleb1 zips and Vox1-O trial list"
test -s "$DEV_ZIP" || { echo "MISSING_DEV_ZIP $DEV_ZIP"; exit 3; }
test -s "$TEST_ZIP" || { echo "MISSING_TEST_ZIP $TEST_ZIP"; exit 3; }
test -s "$TRIAL_PATH" || { echo "MISSING_TRIAL_LIST $TRIAL_PATH"; exit 3; }

echo "== 2. Unpack VoxCeleb1 archives onto compute-node local NVMe /tmp/caarma_vox1_sge2"
LOCAL_VOX="/tmp/caarma_vox1_sge2"
mkdir -p "$LOCAL_VOX"
(
  flock -x 200
  if [ ! -f "$LOCAL_VOX/.ready" ]; then
    rm -rf "$LOCAL_VOX/dev" "$LOCAL_VOX/test"
    mkdir -p "$LOCAL_VOX/dev" "$LOCAL_VOX/test"
    T_UNZIP0=$(date +%s)
    unzip -q "$DEV_ZIP" -d "$LOCAL_VOX/dev"
    unzip -q "$TEST_ZIP" -d "$LOCAL_VOX/test"
    touch "$LOCAL_VOX/.ready"
    echo "UNZIP_WALL_SECONDS $(($(date +%s) - T_UNZIP0))"
  else
    echo "REUSING_LOCAL_NVME_VOX1 $LOCAL_VOX"
  fi
) 200>"$LOCAL_VOX/.lock"

DEV_ROOT="$LOCAL_VOX/dev/wav"
EVAL_ROOT="$LOCAL_VOX/test/wav"
MANIFEST_CSV="$LOCAL_VOX/vox1_scarce${MAX_VIDEOS}v_1211_manifest.csv"
test -d "$DEV_ROOT" -a -d "$EVAL_ROOT" || { echo "UNEXPECTED_UNZIP_LAYOUT $DEV_ROOT $EVAL_ROOT"; exit 4; }

echo "== 3. Build deterministic scarce-${MAX_VIDEOS}-video 1,211-speaker VoxCeleb1 manifest (zero test overlap)"
python tools/build_vox1_subset_manifest.py \
  --dev-root "$DEV_ROOT" \
  --trial-path "$TRIAL_PATH" \
  --num-speakers 1211 \
  --max-videos-per-speaker "$MAX_VIDEOS" \
  --min-videos-per-speaker 2 \
  --seed 42 \
  --global-batch-size 200 \
  --out "$MANIFEST_CSV" | tee "$OUT/vox1_scarce${MAX_VIDEOS}v_manifest_summary.json"

export CAARMA_TRAIN_MANIFEST="$MANIFEST_CSV"
export CAARMA_TRIAL_PATH="$TRIAL_PATH"
export CAARMA_VOX1_EVAL_ROOT="$EVAL_ROOT"
export CAARMA_HUBERT_CACHE="$HF_HOME"
export CAARMA_RUN_ROOT="$RUN_DIR"

echo "== 4. Fail-fast pre-flight check: real WAV decoding, 1211 speakers, scarce manifest"
python - "$CONFIG_PATH" <<'PYEOF' | tee "$OUT/decode_check.json"
import json, sys
from caarma.config import load_config, run_id
from caarma.registry import build
from caarma.train import count_speakers
import caarma.components  # noqa: F401

cfg = load_config(sys.argv[1], validate_components=True)
n_spk = count_speakers(cfg.data.train_manifest)
assert n_spk == 1211, f"Expected 1211 Vox1 dev speakers, got {n_spk}"
ds = build("dataset", cfg.dataset.name, cfg.dataset.params)
rep = ds.check_decoding(cfg.data, per_format=4)
rep["num_speakers"] = n_spk
rep["run_id"] = run_id(cfg)
print(json.dumps(rep, indent=2))
PYEOF

echo "== 5. Launch scarce-${MAX_VIDEOS}-video training ($CONFIG_PATH)"
EXTRA_OVERRIDES=()
if [ -n "${CAARMA_RESUME_CKPT:-}" ]; then
  test -s "$CAARMA_RESUME_CKPT" || { echo "MISSING_RESUME_CKPT $CAARMA_RESUME_CKPT"; exit 5; }
  EXTRA_OVERRIDES+=("resume_checkpoint=$CAARMA_RESUME_CKPT" "resume_mode=${CAARMA_RESUME_MODE:-branch}")
fi
if [ -n "${CAARMA_EXTRA_OVERRIDES:-}" ]; then
  # shellcheck disable=SC2206
  EXTRA_OVERRIDES+=(${CAARMA_EXTRA_OVERRIDES})
fi

T0=$(date +%s)
python -m caarma.train --config "$CONFIG_PATH" \
  output.save_top_k="${CAARMA_SAVE_TOP_K:-1}" \
  ${EXTRA_OVERRIDES[@]+"${EXTRA_OVERRIDES[@]}"} \
  2>&1 | tee "$OUT/train.log"
T1=$(date +%s)
echo "TRAIN_WALL_SECONDS $((T1 - T0))" | tee -a "$OUT/train.log"
df -h /u/sge2 /tmp
echo "DONE $(date -u +%FT%TZ)"
