#!/bin/bash
# Reusable 100-speaker VoxCeleb1 launcher for NCSA Delta (deterministic seed=42 subset, zero test overlap):
#   Arm A (B0, 1 GPU):           CAARMA_CONFIG=configs/experiments/vox1_100_b0.yaml sbatch --gres=gpu:1 ...
#   Arm B (CAARMA 3.11, 4 GPU):  CAARMA_CONFIG=configs/experiments/vox1_100_caarma3p11.yaml sbatch --gres=gpu:4 ...
#   Arm C (Pre-Pool HL, 1 GPU):  CAARMA_CONFIG=configs/experiments/vox1_100_prepool_hl.yaml sbatch --gres=gpu:1 ...
#SBATCH --job-name=vox1-100-arm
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
RUN_DIR="${CAARMA_RUN_ROOT:-/u/sge2/runs_vox1_100}"
mkdir -p "$DATA_DIR" "$RUN_DIR"
ENV_DIR=/u/sge2/envs/caarma-pt28
CONFIG_PATH="${CAARMA_CONFIG:-configs/experiments/vox1_100_b0.yaml}"

export HF_HOME=/u/sge2/hf_cache
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$HERE/src:$HERE"
export NCCL_DEBUG=WARN
echo "COMMIT $(cat COMMIT 2>/dev/null || echo unknown)  CONFIG $CONFIG_PATH  NODE $(hostname)  START $(date -u +%FT%TZ)"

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

NUM_SPK="${CAARMA_NUM_SPEAKERS:-100}"
DEV_ROOT="$LOCAL_VOX/dev/wav"
EVAL_ROOT="$LOCAL_VOX/test/wav"
MANIFEST_CSV="$LOCAL_VOX/vox1_${NUM_SPK}_manifest.csv"
test -d "$DEV_ROOT" -a -d "$EVAL_ROOT" || { echo "UNEXPECTED_UNZIP_LAYOUT $DEV_ROOT $EVAL_ROOT"; exit 4; }

echo "== 3. Build deterministic ${NUM_SPK}-speaker manifest (seed=42, zero veri_test.txt overlap)"
python tools/build_vox1_subset_manifest.py \
  --dev-root "$DEV_ROOT" \
  --trial-path "$TRIAL_PATH" \
  --num-speakers "$NUM_SPK" \
  --seed 42 \
  --global-batch-size 200 \
  --out "$MANIFEST_CSV" | tee "$OUT/vox1_${NUM_SPK}_manifest_summary.json"
sha256sum "$MANIFEST_CSV" | tee "$OUT/vox1_${NUM_SPK}_manifest.sha256"

export CAARMA_TRAIN_MANIFEST="$MANIFEST_CSV"
export CAARMA_TRIAL_PATH="$TRIAL_PATH"
export CAARMA_VOX1_EVAL_ROOT="$EVAL_ROOT"
export CAARMA_HUBERT_CACHE="$HF_HOME"
export CAARMA_RUN_ROOT="$RUN_DIR"

echo "== 4. Fail-fast pre-flight check: real WAV decoding, exact ${NUM_SPK} speakers, GPU count"
python - "$CONFIG_PATH" "$NUM_SPK" <<'PYEOF' | tee "$OUT/decode_check.json"
import json, sys, torch
from caarma.config import load_config, run_id
from caarma.registry import build
from caarma.train import count_speakers
import caarma.components  # noqa: F401

cfg = load_config(sys.argv[1], validate_components=True)
expected_spk = int(sys.argv[2])
n_spk = count_speakers(cfg.data.train_manifest)
assert n_spk == expected_spk, f"Expected {expected_spk} Vox1 dev speakers, got {n_spk}"
n_gpu = torch.cuda.device_count()
assert n_gpu >= int(cfg.compute.devices), f"Need {cfg.compute.devices} GPUs, saw {n_gpu}"
ds = build("dataset", cfg.dataset.name, cfg.dataset.params)
rep = ds.check_decoding(cfg.data, per_format=4)
rep["num_speakers"] = n_spk
rep["visible_gpus"] = n_gpu
rep["run_id"] = run_id(cfg)
print(json.dumps(rep, indent=2))
PYEOF

echo "== 5. Launch 100-speaker training ($CONFIG_PATH)"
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
WALL=$((T1 - T0))
echo "TRAIN_WALL_SECONDS $WALL" | tee -a "$OUT/train.log"

python - "$CONFIG_PATH" "$OUT/vox1_${NUM_SPK}_manifest_summary.json" "$OUT/train.log" "$WALL" "$RUN_DIR" <<'PYEOF' | tee "$OUT/run_accounting.json"
import json, re, sys
from pathlib import Path
from caarma.config import load_config, run_id

cfg = load_config(sys.argv[1])
manifest_sum = json.loads(Path(sys.argv[2]).read_text())
log_text = Path(sys.argv[3]).read_text()
wall = int(sys.argv[4])
run_dir = Path(sys.argv[5]) / run_id(cfg)
res_path = run_dir / "result.json"
res = json.loads(res_path.read_text()) if res_path.exists() else {}
gen_stats = [json.loads(m.group(1)) for m in re.finditer(r"^GENERATOR_STATS (\{.*\})$", log_text, flags=re.M)]
last_gen = gen_stats[-1] if gen_stats else {}
out = {
    "config": sys.argv[1],
    "run_id": run_id(cfg),
    "num_speakers": manifest_sum.get("selected_speakers"),
    "num_utterances": manifest_sum.get("selected_utterances"),
    "num_videos": manifest_sum.get("selected_videos"),
    "train_wall_seconds": wall,
    "gpu_hours": round((wall * int(cfg.compute.devices)) / 3600.0, 4),
    "best_eer": res.get("best_eer"),
    "avg_last_5_eer": res.get("avg_last_5_eer"),
    "swa_last_5_eer": res.get("swa_last_5_eer"),
    "swa_last_5_min_dcf_1e2": res.get("swa_last_5_min_dcf_1e2"),
    "swa_last_5_breakdown": res.get("swa_last_5_breakdown"),
    "last_epoch": (res.get("epoch_history") or [{}])[-1] if res.get("epoch_history") else {},
    "last_generator_stats": last_gen,
}
print(json.dumps(out, indent=2))
PYEOF
