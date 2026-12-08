#!/bin/bash
# Full 1,211-speaker VoxCeleb1 — Arm B3_decoupled (Decoupled GeoVirt + Active-Spectrum Tempering + Riemannian PT).
set -euo pipefail
export CAARMA_CONFIG="configs/experiments/vox1_full_b3_decoupled.yaml"
exec bash "$(dirname "$0")/vox1_full_arm.sh" "$@"
