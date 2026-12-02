#!/bin/bash
# Refactor step 0 + step 3 parity on NCSA Delta: unit tests, then old-vs-new golden trace (fp32 and 16-mixed).
# One A40, synthetic audio, no dataset needed. Submitted through the delta-ncsa skill (account bcey-delta-gpu).
#SBATCH --job-name=caarma-golden
#SBATCH --account=bcey-delta-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=60g
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

set -euo pipefail
# Slurm starts the job in --chdir (the staged folder). SLURM_SUBMIT_DIR is where sbatch was called (the home
# directory), so it must not be used (incident 2026-11-29, job 24729087).
HERE="$(pwd)"
test -f "$HERE/tools/golden_trace.py" -a -d "$HERE/src/caarma" || { echo "WRONG_WORKDIR $HERE"; exit 2; }
OUT="$HERE/out"; mkdir -p "$OUT"
ENV_DIR=/u/sge2/envs/caarma-pt28
export HF_HOME=/u/sge2/hf_cache CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$HERE/src:$HERE"
echo "COMMIT $(cat COMMIT 2>/dev/null || echo unknown)  NODE $(hostname)  START $(date -u +%FT%TZ)"

module reset >/dev/null 2>&1
module load pytorch-conda/2.8
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# fail fast (minutes, not the whole allocation) if compute nodes cannot reach PyPI / Hugging Face
curl -sS -m 20 -o /dev/null -w "pypi %{http_code}\n" https://pypi.org/simple/pytorch-lightning/
curl -sS -m 20 -o /dev/null -w "hf %{http_code}\n" https://huggingface.co/facebook/hubert-large-ls960-ft/resolve/main/config.json

if [ ! -x "$ENV_DIR/bin/python" ]; then
  python -m venv --system-site-packages "$ENV_DIR"
fi
source "$ENV_DIR/bin/activate"
python - <<'EOF' > "$OUT/missing.txt"
import importlib
need = {"pytorch_lightning": "pytorch_lightning==2.5.0.post0", "transformers": "transformers==4.47.1",
        "speechbrain": "speechbrain==1.0.3", "soundfile": "soundfile", "sklearn": "scikit-learn",
        "scipy": "scipy", "pandas": "pandas", "yaml": "PyYAML", "librosa": "librosa>=0.10.2",
        "asteroid_filterbanks": "asteroid_filterbanks==0.4.0",
        "pydantic": "pydantic>=2.7.0", "omegaconf": "omegaconf>=2.3.0", "typer": "typer>=0.12.0"}
for module, spec in need.items():
    try:
        importlib.import_module(module)
    except Exception:
        print(spec)
EOF
if [ -s "$OUT/missing.txt" ]; then pip install --quiet $(cat "$OUT/missing.txt"); fi
python -c "import torchaudio" 2>/dev/null || pip install --quiet --no-deps "torchaudio==$(python -c 'import torch;print(torch.__version__.split("+")[0])')"
python - <<'EOF' | tee "$OUT/env.txt"
import torch, torchaudio, pytorch_lightning, transformers, speechbrain, pydantic, omegaconf, typer
print("torch", torch.__version__, "cuda", torch.version.cuda, "torchaudio", torchaudio.__version__,
      "lightning", pytorch_lightning.__version__, "transformers", transformers.__version__,
      "speechbrain", speechbrain.__version__, "pydantic", pydantic.__version__,
      "omegaconf", omegaconf.__version__, "typer", typer.__version__)
EOF

echo "== preflight: import every module the tests and trainers use (incident 2026-11-29, job 24745143)"
python -c "import train_paper_aligned, caarma.cli, caarma.protocols, caarma.schemas, caarma.train, caarma.components, caarma.components.lora, feature.fbanks, model.model_build, model.discriminator_mix, functions.loader, tools.fresh_crp_state" \
  || { echo "PREFLIGHT_IMPORT_FAILED"; exit 3; }

echo "== unit tests"
python -m unittest -v tests.test_config_system tests.test_experiment_arms tests.test_modern_packaging tests.test_component_parity tests.test_new_slots tests.test_reparam_speaker_generator tests.test_crp_generator tests.test_remaining_components tests.test_identity_diffusion tests.test_geovirt tests.test_trainer_smoke 2>&1 | tee "$OUT/unit_tests.txt" || echo "UNIT_TESTS_FAILED"

if [ "${TESTS_ONLY:-0}" = "1" ]; then echo "TESTS_ONLY: golden trace skipped"; echo "DONE $(date -u +%FT%TZ)"; exit 0; fi
echo "== golden trace fp32"
python tools/golden_trace.py --out "$OUT" --precision 32-true --cache "$HF_HOME" 2>&1 | tee "$OUT/trace_fp32.log" || echo "TRACE_FP32_FAILED"
echo "== golden trace 16-mixed"
python tools/golden_trace.py --out "$OUT" --precision 16-mixed --cache "$HF_HOME" 2>&1 | tee "$OUT/trace_fp16.log" || echo "TRACE_FP16_FAILED"
echo "DONE $(date -u +%FT%TZ)"
