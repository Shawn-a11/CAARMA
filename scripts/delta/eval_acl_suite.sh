#!/bin/bash
# Fast 1xA40 ACL Evaluation & Paired Bootstrap / McNemar Runner on NCSA Delta (~2 min wall, <0.25 SU).
# Never uses $(dirname "$0") under Slurm; resolves everything via SLURM_SUBMIT_DIR.
#
# Usage:
#   sbatch --export=ALL,EVAL_REF_RUN=/u/sge2/runs_vox1_full/no_synthetic-70ab69d5,\
#     EVAL_CAND_RUNS="/u/sge2/runs_vox1_full/delta-retry-25052758/caarma_3p09-d28f3df4" \
#     scripts/delta/eval_acl_suite.sh
#SBATCH --job-name=vox1-acl-eval
#SBATCH --account=bcey-delta-gpu
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=32g
#SBATCH --time=00:20:00
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err

set -euo pipefail
ROOT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$ROOT_DIR"
test -f "$ROOT_DIR/tools/eval_acl_suite.py" || { echo "MISSING eval_acl_suite.py in $ROOT_DIR"; exit 2; }

OUT_DIR="${EVAL_OUT_DIR:-/u/sge2/runs_vox1_full/acl_eval_outputs}"
mkdir -p "$OUT_DIR"

export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$ROOT_DIR/src:$ROOT_DIR"

module reset >/dev/null 2>&1
module load pytorch-conda/2.8
source /u/sge2/envs/caarma-pt28/bin/activate
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

DATA_DIR=/u/sge2/data
TEST_ZIP="$DATA_DIR/vox1_test_wav.zip"
TRIAL_PATH="${CAARMA_TRIAL_PATH:-$DATA_DIR/veri_test.txt}"
LOCAL_EVAL="/tmp/caarma_vox1_eval_sge2"
mkdir -p "$LOCAL_EVAL"
(
  flock -x 201
  if [ ! -f "$LOCAL_EVAL/.ready" ]; then
    rm -rf "$LOCAL_EVAL/test"
    mkdir -p "$LOCAL_EVAL/test"
    unzip -q "$TEST_ZIP" -d "$LOCAL_EVAL/test"
    touch "$LOCAL_EVAL/.ready"
  fi
) 201>"$LOCAL_EVAL/.lock"

EVAL_ROOT="$LOCAL_EVAL/test/wav"
test -d "$EVAL_ROOT" || { echo "MISSING $EVAL_ROOT"; exit 3; }

REF_RUN="${EVAL_REF_RUN:-/u/sge2/runs_vox1_full/no_synthetic-70ab69d5}"
CAND_RUNS="${EVAL_CAND_RUNS:-}"

SCORE_ARGS=(--run-dir "$REF_RUN")
IFS=',' read -ra CAND_ARR <<< "$CAND_RUNS"
for r in "${CAND_ARR[@]}"; do
  [ -n "$r" ] && SCORE_ARGS+=(--run-dir "$r")
done

echo "== 1. Scoring checkpoints on Vox1-O (37,720 trials) =="
python -u tools/eval_acl_suite.py score \
  "${SCORE_ARGS[@]}" \
  --trial-path "$TRIAL_PATH" \
  --eval-root "$EVAL_ROOT" \
  --out-dir "$OUT_DIR" \
  --suite-name vox1o \
  --device cuda

REF_TAG="$(basename "$REF_RUN")"
REF_NPZ="$OUT_DIR/${REF_TAG}_vox1o_best.npz"

if [ "${#CAND_ARR[@]}" -gt 0 ]; then
  CMP_ARGS=(--ref "$REF_NPZ")
  for r in "${CAND_ARR[@]}"; do
    if [ -n "$r" ]; then
      CTAG="$(basename "$r")"
      CMP_ARGS+=(--cand "$OUT_DIR/${CTAG}_vox1o_best.npz")
    fi
  done
  echo "== 2. Running 10,000-resample Stratified Paired Bootstrap & McNemar =="
  python -u tools/eval_acl_suite.py compare \
    "${CMP_ARGS[@]}" \
    --resamples "${EVAL_RESAMPLES:-10000}" \
    --seed 42 \
    --out-json "$OUT_DIR/paired_stats_vox1o.json"

  echo "== 3. Rendering ACL LaTeX table =="
  python -u tools/eval_acl_suite.py report \
    "${SCORE_ARGS[@]}" \
    --compare-json "$OUT_DIR/paired_stats_vox1o.json" \
    --out-tex "$OUT_DIR/acl_table_vox1o.tex"
fi

# Optional Blind Vox2-92 evaluation if VOX2_EVAL_ROOT & VOX2_TRIAL_PATH are supplied
if [ -n "${VOX2_EVAL_ROOT:-}" ] && [ -n "${VOX2_TRIAL_PATH:-}" ]; then
  echo "== 4. Scoring Blind Vox2-92 (strict 0-overlap guard) =="
  python -u tools/eval_acl_suite.py score \
    "${SCORE_ARGS[@]}" \
    --trial-path "$VOX2_TRIAL_PATH" \
    --eval-root "$VOX2_EVAL_ROOT" \
    --out-dir "$OUT_DIR" \
    --suite-name vox2_92 \
    --device cuda
fi

echo "DONE_ACL_EVAL $(date -u +%FT%TZ)"
