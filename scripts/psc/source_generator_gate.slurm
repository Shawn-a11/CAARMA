#!/bin/bash
# Pre-submit GPU gate for the source track on PSC (used when the Kaggle 2 x T4 quota is exhausted; user's choice
# 2026-11-09). Same steps as the Kaggle gate except the guard (run locally: the staged tree has no .git): the slot and
# GAN-control unit tests, the offline check on the 3.11 training embeddings (Job 49937140), and the 2-GPU DDP
# rehearsal of the real entry with the real HuBERT Mixup Discriminator. No training run, no production checkpoint.
#SBATCH --account=cis220031p
#SBATCH --job-name=vox1-src-gate
#SBATCH --partition=GPU-shared
#SBATCH --gpus=v100-32:2
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=10
#SBATCH --time=01:30:00
#SBATCH --output=/ocean/projects/cis220031p/sge2/logs/%x-%j.out
#SBATCH --error=/ocean/projects/cis220031p/sge2/logs/%x-%j.err

set -uo pipefail

REPO_ROOT="${CAARMA_JOB_REPO:-${SLURM_SUBMIT_DIR:?SLURM_SUBMIT_DIR is required}}"
module load anaconda3
source /jet/home/sge2/caarma_psc_env.sh
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CAARMA_CONDA_ENV"
cd "$REPO_ROOT" || exit 1

set -e
test -f .caarma_commit
test "${CAARMA_METHOD_COMMIT:?}" = "$(tr -d '\n' < .caarma_commit)"
EMBEDDINGS="$CAARMA_RUN_ROOT/train_embeddings_20261027_49937140"
test -f "$EMBEDDINGS/embeddings.npy"
test -d "$CAARMA_HUBERT_CACHE"
GATE_DIR="$CAARMA_RUN_ROOT/vox1_source_generator_gate_${SLURM_JOB_ID:?}"
test ! -e "$GATE_DIR" || { echo "Refusing to overwrite $GATE_DIR" >&2; exit 1; }
mkdir -p "$GATE_DIR/offline"
set +e

export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export XDG_CACHE_HOME="$CAARMA_RUN_ROOT/cache"
export HF_HUB_OFFLINE=1

python -m unittest -v tests.test_slot_repulsor_diffusion_generator tests.test_gan_controls > "$GATE_DIR/tests.txt" 2>&1
tests=$?
echo "GATE_TESTS returncode=$tests"; grep -E "^(Ran |OK|FAILED)" "$GATE_DIR/tests.txt"

python -u tools/source_generator_offline_check.py --data "$EMBEDDINGS" --out "$GATE_DIR/offline" \
  > "$GATE_DIR/offline/log.txt" 2>&1
offline=$?
echo "GATE_OFFLINE returncode=$offline"; grep -E "^OFFLINE_|Error|Traceback" "$GATE_DIR/offline/log.txt"

SLURM_JOB_NAME=bash python -u tools/source_generator_rehearsal.py --work "$GATE_DIR/rehearsal" --devices 2 \
  > "$GATE_DIR/rehearsal_driver.txt" 2>&1
rehearsal=$?
echo "GATE_REHEARSAL returncode=$rehearsal"; grep -E "^SOURCE_REHEARSAL|Error|Traceback" "$GATE_DIR/rehearsal_driver.txt"

if [ $tests -eq 0 ] && [ $offline -eq 0 ] && [ $rehearsal -eq 0 ]; then echo "GATE PASS"; exit 0; fi
echo "GATE FAIL"; exit 1
