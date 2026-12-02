#!/bin/bash
# Combined Stage 0 (unit tests + fp32/fp16 golden trace parity) + Stage 1 (GeoVirt offline subspace & 1M packing check)
# on NCSA Delta: 1 x A40, 30 min max (<= 0.25 SU on gpuA40x4).
#SBATCH --job-name=caarma-geovirt-s0s1
#SBATCH --account=bcey-delta-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=60g
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

set -euo pipefail
HERE="$(pwd)"
test -f "$HERE/tools/golden_trace.py" -a -f "$HERE/tools/geovirt_subspace_offline_check.py" -a -d "$HERE/src/caarma" \
  || { echo "WRONG_WORKDIR $HERE"; exit 2; }
OUT="$HERE/out"; mkdir -p "$OUT/stage1"
ENV_DIR=/u/sge2/envs/caarma-pt28
export HF_HOME=/u/sge2/hf_cache CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$HERE/src:$HERE"
echo "COMMIT $(cat COMMIT 2>/dev/null || echo unknown)  NODE $(hostname)  START $(date -u +%FT%TZ)"

module reset >/dev/null 2>&1
module load pytorch-conda/2.8
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

if [ ! -x "$ENV_DIR/bin/python" ]; then
  python -m venv --system-site-packages "$ENV_DIR"
fi
source "$ENV_DIR/bin/activate"
python - <<'EOF' > "$OUT/missing.txt"
import importlib
for module, spec in (("pydantic", "pydantic>=2.7.0"), ("omegaconf", "omegaconf>=2.3.0"), ("typer", "typer>=0.12.0")):
    try:
        importlib.import_module(module)
    except Exception:
        print(spec)
EOF
if [ -s "$OUT/missing.txt" ]; then pip install --quiet $(cat "$OUT/missing.txt"); fi
python - <<'EOF' | tee "$OUT/env.txt"
import torch, torchaudio, pytorch_lightning, transformers, speechbrain, yaml, pydantic, omegaconf, typer
print("torch", torch.__version__, "cuda", torch.version.cuda, "torchaudio", torchaudio.__version__,
      "lightning", pytorch_lightning.__version__, "transformers", transformers.__version__,
      "speechbrain", speechbrain.__version__, "pydantic", pydantic.__version__,
      "omegaconf", omegaconf.__version__, "typer", typer.__version__)
EOF

FAIL=0

echo "== preflight imports"
python -c "import train_paper_aligned, caarma.cli, caarma.protocols, caarma.schemas, caarma.train, caarma.components, caarma.components.lora, feature.fbanks, model.model_build, model.discriminator_mix, functions.loader, tools.fresh_crp_state, tools.geovirt_subspace_offline_check" \
  || { echo "PREFLIGHT_IMPORT_FAILED"; exit 3; }

echo "== Stage 0a: unit tests (including tests.test_geovirt and tests.test_modern_packaging)"
if [ "${STAGE1_ONLY:-0}" = "1" ]; then
  if ! python -m unittest -v tests.test_geovirt 2>&1 | tee "$OUT/unit_tests.txt"; then
    echo "UNIT_TESTS_FAILED"
    FAIL=1
  fi
else
  if ! python -m unittest -v \
      tests.test_config_system tests.test_experiment_arms tests.test_modern_packaging tests.test_component_parity \
      tests.test_new_slots tests.test_reparam_speaker_generator tests.test_crp_generator \
      tests.test_remaining_components tests.test_identity_diffusion tests.test_geovirt \
      tests.test_trainer_smoke 2>&1 | tee "$OUT/unit_tests.txt"; then
    echo "UNIT_TESTS_FAILED"
    FAIL=1
  fi

  echo "== Stage 0b: golden trace fp32"
  if ! python tools/golden_trace.py --out "$OUT" --precision 32-true --cache "$HF_HOME" 2>&1 | tee "$OUT/trace_fp32.log"; then
    echo "TRACE_FP32_FAILED"
    FAIL=1
  fi

  echo "== Stage 0c: golden trace 16-mixed"
  if ! python tools/golden_trace.py --out "$OUT" --precision 16-mixed --cache "$HF_HOME" 2>&1 | tee "$OUT/trace_fp16.log"; then
    echo "TRACE_FP16_FAILED"
    FAIL=1
  fi
fi

echo "== Stage 1: GeoVirt offline subspace, Law 1, 1k->1M packing, and Module B check"
if [ -f "$HERE/data_3p11/embeddings.npy" ]; then
  if ! python tools/geovirt_subspace_offline_check.py \
      --data "$HERE/data_3p11" \
      --out "$OUT/stage1" \
      --dims 16,32,64,192 \
      --scales 1000,10000,100000,1000000 \
      --held-speakers 120 \
      --iters 1500 \
      --seed 42 2>&1 | tee "$OUT/stage1.log"; then
    echo "STAGE1_FAILED"
    FAIL=1
  fi
else
  echo "STAGE1_SKIPPED_NO_DATA"
  FAIL=1
fi

echo "DONE $(date -u +%FT%TZ) FAIL=$FAIL"
exit "$FAIL"
