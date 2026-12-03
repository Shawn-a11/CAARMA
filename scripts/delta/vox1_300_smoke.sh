#!/bin/bash
# Vox1-300 pre-flight smoke on NCSA Delta (1 x A40, 20 min max <= 0.17 SU):
#   1. Fetch official cleaned Vox1-O trial list veri_test2.txt to /u/sge2/data/ if absent;
#   2. Build deterministic 300-speaker manifest from Massa's authorized 336-speaker Vox1 dev copy
#      with zero-overlap assertion against veri_test2.txt + compute exact 2.7-epoch scaled warmup_steps;
#   3. Real WAV decoding check through ManifestAudio;
#   4. Run new P0/P1 GPU unit tests (Full Resume 1+1 parity, Euclidean ablation, ep-16 CenterLoss fit);
#   5. Run 1 real-audio epoch of vox1_300_b0 (with Vox1-O validation + global-threshold cross-video FRR)
#      to measure exact wall-clock seconds/epoch before submitting the 30-epoch B0 + 3 branched arms.
#SBATCH --job-name=vox1-300-smoke
#SBATCH --account=bcey-delta-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=60g
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

set -euo pipefail
HERE="$(pwd)"
test -f "$HERE/tools/build_vox1_subset_manifest.py" -a -d "$HERE/src/caarma" || { echo "WRONG_WORKDIR $HERE"; exit 2; }
OUT="$HERE/out"; mkdir -p "$OUT"
DATA_DIR=/u/sge2/data
RUN_DIR=/u/sge2/runs_smoke
mkdir -p "$DATA_DIR" "$RUN_DIR"
ENV_DIR=/u/sge2/envs/caarma-pt28
export HF_HOME=/u/sge2/hf_cache CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$HERE/src:$HERE"
echo "COMMIT $(cat COMMIT 2>/dev/null || echo unknown)  NODE $(hostname)  START $(date -u +%FT%TZ)"

module reset >/dev/null 2>&1
module load pytorch-conda/2.8
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
source "$ENV_DIR/bin/activate"

DEV_ROOT=/work/hdd/bcey/mbaali/speaker_ver_explainability/vox_data/VoxCeleb1/vox1_dev_wav/wav
EVAL_ROOT=/work/hdd/bcey/mbaali/speaker_ver_explainability/vox_data/VoxCeleb1/vox1_test_wav/wav
TRIAL_PATH="$DATA_DIR/veri_test2.txt"
MANIFEST_CSV="$DATA_DIR/vox1_300_manifest.csv"

echo "== 1. Ensure official cleaned Vox1-O trial list (veri_test2.txt)"
if [ ! -s "$TRIAL_PATH" ]; then
  curl -fsSL -m 30 -o "$TRIAL_PATH" "https://www.robots.ox.ac.uk/~vgg/data/voxceleb/meta/veri_test2.txt" \
    || { echo "FAILED_TO_FETCH_VERI_TEST2"; exit 3; }
fi
wc -l "$TRIAL_PATH"

echo "== 2. Build deterministic 300-speaker manifest (zero overlap with veri_test2.txt) + scaled warmup"
python tools/build_vox1_subset_manifest.py \
  --dev-root "$DEV_ROOT" \
  --trial-path "$TRIAL_PATH" \
  --num-speakers 300 \
  --seed 42 \
  --global-batch-size 200 \
  --out "$MANIFEST_CSV" | tee "$OUT/vox1_300_manifest_summary.json"

echo "== 3. Real WAV decoding check through ManifestAudio"
export CAARMA_TRAIN_MANIFEST="$MANIFEST_CSV"
export CAARMA_TRIAL_PATH="$TRIAL_PATH"
export CAARMA_VOX1_EVAL_ROOT="$EVAL_ROOT"
export CAARMA_HUBERT_CACHE="$HF_HOME"
export CAARMA_RUN_ROOT="$RUN_DIR"

python - <<'PYEOF' | tee "$OUT/decode_check.json"
import json
from caarma.config import load_config
from caarma.registry import build
import caarma.components  # noqa: F401
cfg = load_config("configs/experiments/vox1_300_b0.yaml", validate_components=True)
ds = build("dataset", cfg.dataset.name, cfg.dataset.params)
rep = ds.check_decoding(cfg.data, per_format=4)
print(json.dumps(rep, indent=2))
PYEOF

echo "== 4. Run new P0/P1 GPU unit tests (Full Resume 1+1 parity, Euclidean ablation, ep-16 CenterLoss fit)"
python -m unittest -v \
  tests.test_modern_packaging \
  tests.test_geovirt \
  tests.test_trainer_smoke 2>&1 | tee "$OUT/unit_tests_p0p1.txt"

echo "== 5. Run 1 full real-WAV epoch of vox1_300_b0 (1xA40 timing + Vox1-O validation + global-threshold FRR)"
T0=$(date +%s)
python -m caarma.train --config configs/experiments/vox1_300_b0.yaml \
  optim.epochs=1 compute.devices=1 output.rerun_tag="smoke1ep_$(date +%Y%m%d_%H%M%S)" \
  2>&1 | tee "$OUT/b0_1ep_smoke.log"
T1=$(date +%s)
echo "ONE_EPOCH_WALL_SECONDS $((T1 - T0))" | tee -a "$OUT/b0_1ep_smoke.log"
echo "DONE $(date -u +%FT%TZ)"
