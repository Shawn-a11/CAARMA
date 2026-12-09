#!/bin/bash
# Full 1,211-speaker VoxCeleb1 — Arm B3_decoupled_diffusion (Subspace-Diffusion + Decoupled GeoVirt + Riemannian PT).
set -euo pipefail
export CAARMA_CONFIG="configs/experiments/vox1_full_b3_decoupled_diffusion.yaml"
ROOT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
if [ -f "${ROOT_DIR}/scripts/delta/vox1_full_arm.sh" ]; then
  ARM_SCRIPT="${ROOT_DIR}/scripts/delta/vox1_full_arm.sh"
else
  ARM_SCRIPT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/vox1_full_arm.sh"
fi
exec bash "${ARM_SCRIPT}" "$@"
