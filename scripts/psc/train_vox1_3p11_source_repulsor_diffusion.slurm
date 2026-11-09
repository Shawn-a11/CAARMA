#!/bin/bash
# Full CAARMA 3.11 from scratch, generator arm repulsor_diffusion (copy of train_vox1_paper_aligned.slurm: entry,
# config, run directory, job name, commit check and 12 h walltime differ; 44709891 took 7 h 18 m; node exclusions
# are given per submission by the runner, as for every pipeline launcher).
#SBATCH --account=cis220031p
#SBATCH --job-name=vox1-src-repdiff
#SBATCH --partition=GPU-shared
#SBATCH --gpus=v100-32:4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=4
#SBATCH --time=12:00:00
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
test -f train_caarma_vox1_3p11_source.py
test -f config_psc_vox1_3p11_source_repulsor_diffusion.yaml
test -f .caarma_commit
test "${CAARMA_METHOD_COMMIT:?}" = "$(tr -d '\n' < .caarma_commit)"
test -f tools/verify_nccl_allreduce.py
test -f "$CAARMA_TRAIN_MANIFEST"
test -f "$CAARMA_TRIAL_PATH"
test -d "$CAARMA_VOX1_EVAL_ROOT"
RUN_DIR="$CAARMA_RUN_ROOT/vox1_3p11_source_repulsor_diffusion"
test ! -e "$RUN_DIR" || {
  echo "Refusing to overwrite existing run directory: $RUN_DIR" >&2
  exit 1
}
mkdir -p "$RUN_DIR/checkpoints"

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

echo "CAARMA job repo: $REPO_ROOT"
echo "CAARMA method commit: ${CAARMA_METHOD_COMMIT:-archive-snapshot}"
echo "Full CAARMA 3.11 recipe (train_paper_aligned.py unchanged), synthetic-speaker generator replaced from epoch index 16:"
echo "  ParamRepulsor placement + conditional diffusion samples (pipeline/arms.py SOURCE_ARMS repulsor_diffusion)"
echo "Baseline: Job 44709891 (same recipe, source mixup generator), best EER 3.11%"
echo "HuBERT layers: h7, h9, h11, h12"
echo "Main schedule: lr=2e-3, 2000-update warmup, one 0.5x decay at Epoch 16"
echo "D schedule: lr=2e-4, no warmup, one 0.5x decay at Epoch 16"
echo "Batch semantics: 50 samples per GPU, 4 GPUs, global batch 200"
srun python -u tools/verify_nccl_allreduce.py \
  --expected-world-size 4 \
  --numel 19991936 \
  --timeout-seconds 180
srun python -u train_caarma_vox1_3p11_source.py \
  --config config_psc_vox1_3p11_source_repulsor_diffusion.yaml \
  --devices 4
