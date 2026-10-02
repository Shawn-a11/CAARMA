#!/bin/bash
# Vox1 single-GPU: historical 3.11 Full CAARMA schedule plus corrected CRP R1.
# Physical batch 200 matches the historical four-GPU global batch.
# The CRP package is the only scientific method change.
#SBATCH --account=cis220031p
#SBATCH --job-name=vox1-3p11-crp-sg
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
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export CAARMA_TRAIN_MANIFEST="$CAARMA_RUN_ROOT/manifests/vox1_train.csv"
export CAARMA_TRIAL_PATH="$CAARMA_RUN_ROOT/manifests/voxceleb1_test_v2.txt"
export CAARMA_VOX1_EVAL_ROOT=/ocean/projects/cis220031p/shared/raw/data/VoxCeleb1/wav
export CAARMA_RUN_DIR="$CAARMA_RUN_ROOT/vox1_3p11_full_crp_single_gpu_${SLURM_JOB_ID:?}"
export CAARMA_SCRATCH_RUN_DIR="$CAARMA_RUN_DIR"
mkdir -p "$CAARMA_RUN_DIR/checkpoints"

test -f .caarma_commit
test "${CAARMA_METHOD_COMMIT:?}" = "$(tr -d '\n' < .caarma_commit)"
echo "Vox1 Full CAARMA 3.11 schedule + professor-corrected fresh-both CRP R1"
echo "Control: Job 44709891; lr=2e-3; warmup=2000; decay=0.5 at epoch 16"
echo "Single GPU; physical/global batch=200; 30 epochs; 20 GPU-hour ceiling"

python -u train_caarma_vox1_3p11_full_crp_single_gpu.py --prepare-only \
  --config config_psc_vox1_3p11_full_crp_single_gpu.yaml \
  --expected-commit "$CAARMA_METHOD_COMMIT"
srun --kill-on-bad-exit=1 python -u train_caarma_vox1_3p11_full_crp_single_gpu.py \
  --config config_psc_vox1_3p11_full_crp_single_gpu.yaml \
  --expected-commit "$CAARMA_METHOD_COMMIT"
