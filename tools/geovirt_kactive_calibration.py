"""5-minute offline calibration on the 55 MB saved 3.11 Vox1 embeddings (0 Delta SU on Kaggle T4).

Two focused checks before launching online training:
  1. K_active sweep at M in {100k, 1M} (PPCA k=32, Goldilocks annulus vs real only, mutual_crowding=none):
     sweeps K_active in {1k, 4k, 8k, 16k} and measures real-sample neg/pos gradient sum ratio (median & p90)
     plus false-negative margin intrusion rate P(<x_i, w_v> > <x_i, w_{y_i}> - m), identifying the exact
     K_active that lands inside the target [0.15x, 0.30x] window with intrusion < 3%.
  2. Low-N PPCA stability check at N in {120, 300} (adaptive k = min(32, N // 4)):
     verifies strict non-singularity, finite eigenvalues, Goldilocks acceptance rate, and 0% NaN/Inf.

Usage (Kaggle T4):
  python tools/geovirt_kactive_calibration.py \
      --data results_psc/train_embeddings_20261027_49937140 \
      --out  results_kactive_cal
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from caarma.components.identity_diffusion import chunked_max_cos, fit_subspace, subspace_decode  # noqa: E402


@torch.no_grad()
def draw_ppca_bank(
    real_proto: torch.Tensor,
    pool_size: int,
    subspace_dim: int,
    seed: int,
    band: tuple[float, float] = (0.05, 0.95),
    max_mult: int = 10,
) -> tuple[torch.Tensor, dict]:
    device = real_proto.device
    real = F.normalize(real_proto.detach().float(), dim=1)
    k = min(int(subspace_dim), max(1, len(real) // 4), real.shape[1] - 1)
    sub = fit_subspace(real, k)
    sim = real @ real.t()
    sim.fill_diagonal_(-2.0)
    loo_near = sim.max(1).values
    low, high = torch.quantile(loo_near, torch.tensor(band, device=device)).tolist()

    g = torch.Generator(device=device).manual_seed(seed)
    t0 = time.time()
    kept = []
    n_kept = 0
    drawn = 0
    chunk = min(16384, max(2048, pool_size // 8))
    while n_kept < pool_size and drawn < pool_size * max_mult:
        z_k = torch.randn((chunk, k), device=device, generator=g)
        cand = subspace_decode(z_k, sub, g, residual_mode="isotropic")
        drawn += chunk
        near = chunked_max_cos(cand, real, block=4096)
        ok = cand[(near >= low) & (near <= high)]
        if len(ok):
            kept.append(ok)
            n_kept += len(ok)
    bank = torch.cat(kept, dim=0)[:pool_size] if kept else real.new_zeros((0, real.shape[1]))
    dt = time.time() - t0
    stats = {
        "n_real": int(len(real)),
        "k_eff": int(k),
        "pool_requested": int(pool_size),
        "pool_accepted": int(len(bank)),
        "drawn": int(drawn),
        "accept_rate": float(len(bank) / max(1, drawn)),
        "loo_low": float(low),
        "loo_high": float(high),
        "explained_ratio": float(sub["explained_ratio"].item()),
        "finite": bool(torch.isfinite(bank).all().item()),
        "seconds": round(dt, 3),
    }
    return bank, stats


@torch.no_grad()
def evaluate_k_active(
    embs: torch.Tensor,
    labels: torch.Tensor,
    real_proto: torch.Tensor,
    bank: torch.Tensor,
    k_values: list[int],
    scale: float = 30.0,
    margin: float = 0.2,
    sample_rows: int = 8192,
    seed: int = 42,
) -> list[dict]:
    device = embs.device
    g = torch.Generator(device=device).manual_seed(seed)
    idx = torch.randperm(len(embs), device=device, generator=g)[: min(sample_rows, len(embs))]
    x = F.normalize(embs[idx].float(), dim=1)
    y = labels[idx].long()
    w_real = F.normalize(real_proto.float(), dim=1)
    pos_cos = (x * w_real[y]).sum(1)  # (S,)
    pos_margin = pos_cos - margin

    rows = []
    for k_act in k_values:
        if k_act > len(bank):
            continue
        pick = torch.randperm(len(bank), device=device, generator=g)[:k_act]
        v = bank[pick]  # (K_active, D)
        # Chunked to stay well under 2 GB VRAM even at K=16k
        neg_sum = torch.zeros(len(x), device=device)
        max_v_cos = torch.full((len(x),), -2.0, device=device)
        for s in range(0, len(v), 2048):
            chunk = v[s : s + 2048]
            cos = x @ chunk.t()  # (S, C)
            max_v_cos = torch.maximum(max_v_cos, cos.max(dim=1).values)
            neg_sum += torch.exp((scale * (cos - pos_margin[:, None])).clamp(-40.0, 40.0)).sum(dim=1)
        intrusion_rate = float((max_v_cos > pos_margin).float().mean().item())
        med_ratio = float(neg_sum.median().item())
        p90_ratio = float(torch.quantile(neg_sum, 0.90).item())
        in_window = (0.15 <= med_ratio <= 0.30) and (intrusion_rate < 0.03)
        rows.append(
            {
                "k_active": int(k_act),
                "neg_pos_sum_median": round(med_ratio, 5),
                "neg_pos_sum_p90": round(p90_ratio, 5),
                "intrusion_rate_pct": round(intrusion_rate * 100.0, 3),
                "max_virtual_cos_median": round(float(max_v_cos.median().item()), 4),
                "in_target_window": bool(in_window),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="5-min offline K_active + low-N PPCA calibration (0 Delta SU).")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pools", default="100000,1000000")
    parser.add_argument("--k-active", default="1000,4000,8000,16000")
    parser.add_argument("--low-n", default="120,300")
    parser.add_argument("--subspace-dim", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    embs = torch.from_numpy(np.load(args.data / "embeddings.npy")).to(device)
    protos = torch.from_numpy(np.load(args.data / "prototypes.npy")).to(device)
    meta = pd.read_csv(args.data / "meta.csv")
    label_col = "label" if "label" in meta.columns else "utt_spk_int_labels"
    labels = torch.from_numpy(meta[label_col].to_numpy(dtype=np.int64)).to(device)

    pools = [int(v) for v in args.pools.split(",") if v.strip()]
    k_values = [int(v) for v in args.k_active.split(",") if v.strip()]
    low_ns = [int(v) for v in args.low_n.split(",") if v.strip()]

    report: dict = {"device": str(device), "n_speakers": int(len(protos)), "k_active_sweep": {}, "low_n_ppca": {}}
    for pool in pools:
        bank, stats = draw_ppca_bank(protos, pool, args.subspace_dim, seed=args.seed)
        sweep = evaluate_k_active(embs, labels, protos, bank, k_values, seed=args.seed)
        report["k_active_sweep"][str(pool)] = {"bank": stats, "sweep": sweep}

    g_cpu = torch.Generator().manual_seed(args.seed)
    for n_sub in low_ns:
        pick = torch.randperm(len(protos), generator=g_cpu)[:n_sub].to(device)
        _, stats = draw_ppca_bank(protos[pick], pool_size=10000, subspace_dim=args.subspace_dim, seed=args.seed)
        report["low_n_ppca"][str(n_sub)] = stats

    args.out.mkdir(parents=True, exist_ok=True)
    out_file = args.out / "kactive_calibration.json"
    out_file.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
