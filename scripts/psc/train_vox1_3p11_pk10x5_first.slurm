#!/bin/bash
# Vox1 3.11 Full CAARMA (control Job 44709891) from scratch; P x K sampler (10 x 5), synthetic anchors: first_per_speaker (1 per class).
#SBATCH --account=cis220031p
#SBATCH --job-name=vox1-3p11-pk10x5-first
#SBATCH --partition=GPU-shared
#SBATCH --gpus=v100-32:4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=4
#SBATCH --time=14:00:00
#SBATCH --output=/ocean/projects/cis220031p/sge2/logs/%x-%j.out
#SBATCH --error=/ocean/projects/cis220031p/sge2/logs/%x-%j.err

set -euo pipefail

REPO_ROOT="${CAARMA_JOB_REPO:-${SLURM_SUBMIT_DIR:?SLURM_SUBMIT_DIR is required}}"
module load anaconda3
source /jet/home/sge2/caarma_psc_env.sh
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CAARMA_CONDA_ENV"
cd "$REPO_ROOT"

test -f .caarma_commit
test "${CAARMA_METHOD_COMMIT:?}" = "$(tr -d '\n' < .caarma_commit)"
test -f "$CAARMA_TRAIN_MANIFEST"
test -f "$CAARMA_TRIAL_PATH"
test -d "$CAARMA_VOX1_EVAL_ROOT"
export CAARMA_RUN_DIR="$CAARMA_RUN_ROOT/vox1_3p11_pk10x5_first_${SLURM_JOB_ID:?}"
test ! -e "$CAARMA_RUN_DIR" || {
  echo "Refusing to overwrite existing run directory: $CAARMA_RUN_DIR" >&2
  exit 1
}
mkdir -p "$CAARMA_RUN_DIR/checkpoints"

export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
export NCCL_BLOCKING_WAIT=1
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export NCCL_DEBUG=WARN
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_BLOCKING_WAIT=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export XDG_CACHE_HOME="$CAARMA_RUN_ROOT/cache"
export MASTER_ADDR=127.0.0.1
export MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000))
mkdir -p "$XDG_CACHE_HOME"

python - <<'PY'
import os
from transformers import HubertModel
model = HubertModel.from_pretrained(
    "facebook/hubert-large-ls960-ft",
    cache_dir=os.environ["CAARMA_HUBERT_CACHE"],
)
print("HuBERT cache ready:", model.config.hidden_size)
PY

echo "Vox1 3.11 Full CAARMA, P x K sampler 10 x 5, synthetic anchors first_per_speaker, from scratch"
echo "Controls: Full Job 44709891 (3.11), pure MFA Job 44671054 (3.27)"
echo "Main: lr=2e-3, 2000 warmup, 0.5x at Epoch 16; D: lr=2e-4, 0.5x at Epoch 16"
echo "Batch: 50 per GPU x 4 GPUs; source-dtype AMP scoring"
python -u train_caarma_vox1_3p11_pk.py --prepare-only \
  --config config_psc_vox1_3p11_pk10x5_first.yaml --expected-commit "$CAARMA_METHOD_COMMIT"
srun python -u tools/verify_nccl_allreduce.py \
  --expected-world-size 4 \
  --numel 19991936 \
  --timeout-seconds 180
srun --kill-on-bad-exit=1 python -u train_caarma_vox1_3p11_pk.py \
  --config config_psc_vox1_3p11_pk10x5_first.yaml --expected-commit "$CAARMA_METHOD_COMMIT"
