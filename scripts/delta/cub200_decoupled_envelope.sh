#!/bin/bash
# Track A (0.125 SU max on NCSA Delta 1 x A40 gpuA40x4-preempt, 30 min):
#   1. Verify GPU PyTorch tests/test_geovirt.py (11/11 PASS);
#   2. Cache CUB_200_2011.tgz under /u/sge2/data/ and unpack onto node-local NVMe /tmp/cub200_sge2;
#   3. Run anti-strawman 5-arm 10-epoch ResNet-50 CUB-200 benchmark:
#        base | decoupled_geovirt | decoupled_euc_grad | center_loss_low (w=0.5) | center_loss_high (w=4.0)
#      Per-arm JSON outputs persist in /u/sge2/runs_cub200_envelope/ so preempted runs resume cleanly.
#SBATCH --job-name=cub200-envelope
#SBATCH --account=bcey-delta-gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=60g
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

set -euo pipefail
HERE="$(pwd)"
test -f "$HERE/tools/geovirt_vision_benchmark.py" -a -d "$HERE/src/caarma" || { echo "WRONG_WORKDIR $HERE"; exit 2; }
DATA_DIR=/u/sge2/data
OUT_DIR=/u/sge2/runs_cub200_envelope
ENV_DIR=/u/sge2/envs/caarma-pt28
export TORCH_HOME=/u/sge2/torch_cache
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$HERE/src:$HERE"
mkdir -p "$DATA_DIR" "$OUT_DIR" "$TORCH_HOME"

echo "COMMIT $(cat COMMIT 2>/dev/null || echo unknown)  NODE $(hostname)  START $(date -u +%FT%TZ)"
module reset >/dev/null 2>&1
module load pytorch-conda/2.8
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
source "$ENV_DIR/bin/activate"

echo "== 1. GPU Unit Tests: tests/test_geovirt.py (11/11 PASS gate)"
python -m unittest discover -s tests -p "test_geovirt.py" -v

echo "== 2. Ensure CUB_200_2011.tgz cached in $DATA_DIR and unpacked on local NVMe /tmp/cub200_sge2"
CUB_TGZ="$DATA_DIR/CUB_200_2011.tgz"
if [ ! -s "$CUB_TGZ" ]; then
  echo "Downloading CUB_200_2011.tgz (~1.1 GB) from Caltech Data..."
  curl -fL --retry 3 -o "$CUB_TGZ.tmp" "https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz?download=1"
  mv "$CUB_TGZ.tmp" "$CUB_TGZ"
fi
ls -lh "$CUB_TGZ"

LOCAL_CUB="/tmp/cub200_sge2"
mkdir -p "$LOCAL_CUB"
(
  flock -x 200
  if [ ! -f "$LOCAL_CUB/.ready" ]; then
    rm -rf "$LOCAL_CUB/CUB_200_2011"
    T0=$(date +%s)
    tar -xzf "$CUB_TGZ" -C "$LOCAL_CUB"
    touch "$LOCAL_CUB/.ready"
    echo "CUB_UNTAR_SECONDS $(($(date +%s) - T0))"
  else
    echo "REUSING_LOCAL_NVME_CUB $LOCAL_CUB"
  fi
) 200>"$LOCAL_CUB/.lock"

echo "== 3. Run 5-arm anti-strawman Decoupled CUB-200 Envelope Benchmark"
T0=$(date +%s)
python -u tools/geovirt_vision_benchmark.py \
  --dataset cub200 \
  --data-root "$LOCAL_CUB" \
  --out "$OUT_DIR" \
  --arms base,decoupled_geovirt,decoupled_euc_grad,center_loss_low,center_loss_high \
  --seeds 42 \
  --epochs 10 \
  --start-epoch 3 \
  --eval-every 2 \
  --syn-weight 0.5 \
  --center-low-weight 0.5 \
  --center-high-weight 4.0 \
  --neg-classes 512 \
  --workers 4
echo "BENCH_WALL_SECONDS $(($(date +%s) - T0))"
echo "DONE $(date -u +%FT%TZ)"
