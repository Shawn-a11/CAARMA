#!/bin/bash
# Full 1,211-speaker VoxCeleb1 — Arm B2_center_loss (CenterLoss control, ep-16 empirical mu_y fit).
set -euo pipefail
export CAARMA_CONFIG="configs/experiments/vox1_full_b2_center_loss.yaml"
exec bash "$(dirname "$0")/vox1_full_arm.sh" "$@"
