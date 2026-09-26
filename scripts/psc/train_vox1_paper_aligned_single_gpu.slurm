#!/bin/bash
# Single-GPU validation of the historical Full CAARMA schedule.
# Physical batch 200 matches the historical four-GPU global batch, while
# single-GPU BN/data ordering differences remain an explicit limitation.
#SBATCH --account=cis220031p
#SBATCH --job-name=vox1-full309-sg
#SBATCH --partition=GPU-shared
#SBATCH --gpus=v100-32:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=20:00:00
#SBATCH --output=/ocean/projects/cis220031p/sge2/logs/%x-%j.out
#SBATCH --error=/ocean/projects/cis220031p/sge2/logs/%x-%j.err

set -euo pipefail

REPO_ROOT="${CAARMA_JOB_REPO:-${SLURM_SUBMIT_DIR:?SLURM_SUBMIT_DIR is required}}"
module load anaconda3
source /jet/home/sge2/caarma_psc_env.sh
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CAARMA_CONDA_ENV"
cd "$REPO_ROOT"

test -f train_paper_aligned.py
test -f config_psc_vox1_paper_aligned_single_gpu.yaml
test -f "$CAARMA_TRAIN_MANIFEST"
test -f "$CAARMA_TRIAL_PATH"
test -d "$CAARMA_VOX1_EVAL_ROOT"
RUN_DIR="$CAARMA_RUN_ROOT/vox1_full309_single_gpu_equalbatch"
test ! -e "$RUN_DIR" || {
  echo "Refusing to overwrite existing run directory: $RUN_DIR" >&2
  exit 1
}
mkdir -p "$RUN_DIR/checkpoints"

export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export XDG_CACHE_HOME="$CAARMA_RUN_ROOT/cache"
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

echo "CAARMA job repo: $REPO_ROOT"
echo "CAARMA method commit: ${CAARMA_METHOD_COMMIT:-archive-snapshot}"
echo "Single-GPU validation of historical Full CAARMA schedule"
echo "Reference: Job 44709891, four GPUs, global batch 200, best EER 3.11%"
echo "Main schedule: lr=2e-3, 2000-update warmup, one 0.5x decay at Epoch 16"
echo "D schedule: lr=2e-4, no warmup, one 0.5x decay at Epoch 16"
echo "Batch semantics: one GPU, physical batch 200, dynamic adversarial weighting"
srun python -u train_paper_aligned.py \
  --config config_psc_vox1_paper_aligned_single_gpu.yaml \
  --devices 1
