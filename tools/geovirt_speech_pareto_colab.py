"""Colab GPU Tier-2 Speech Pareto Frontier Benchmark (Zero-Leakage Vox1-O 40-spk + Blind Vox2-92 92-spk).

Runs all 13 arms on GPU in ~15 seconds using PyTorch autograd (no Mac CPU load!):
  - Base
  - CenterLoss full Pareto sweep: w_c in {0.1, 0.25, 0.5, 0.8, 1.2, 1.8}
  - Coupled MemVir (K=1000, K=3000)
  - Coupled GeoVirt-Full (K=1000, w=0.58)
  - Decoupled GeoVirt-Full sweep (w_syn in {0.3, 0.58, 1.0})
  - Decoupled Euclidean (w_syn=0.58, same weight as GeoVirt-Full to expose Prop. 1 shrinkage)

Tests strictly whether Decoupled GeoVirt-Full dominates the entire CenterLoss Pareto frontier
at matched intra-class compactness (intra_cos) on real zero-leakage unseen speech speakers!
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-7


def log_map(base: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    c = (y * base).sum(1, keepdim=True)
    t = y - c * base
    n = torch.sqrt((t * t).sum(1, keepdim=True) + EPS * EPS)
    return t * (torch.atan2(n, c) / n)


def exp_map(base: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    n = torch.sqrt((v * v).sum(1, keepdim=True) + EPS * EPS)
    return torch.cos(n) * base + torch.sin(n) * (v / n)


def transport(v: torch.Tensor, p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    return v - ((v * q).sum(1, keepdim=True) / (1.0 + (p * q).sum(1, keepdim=True)).clamp(min=EPS)) * (p + q)


@torch.no_grad()
def erank_torch(x: torch.Tensor) -> float:
    xc = x.float() - x.float().mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(xc)
    eig = (s * s).clamp(min=0.0)
    eig = eig[eig > 1e-12]
    p = eig / eig.sum()
    return float(torch.exp(-(p * torch.log(p)).sum()).item())


@torch.no_grad()
def eer_and_cv_frr(
    z: torch.Tensor,
    y_np: np.ndarray,
    ia_t: torch.Tensor,
    ib_t: torch.Tensor,
    cv_np: np.ndarray,
) -> tuple[float, float]:
    zc = F.normalize(z.float() - z.float().mean(dim=0, keepdim=True), dim=1)
    scores = (zc[ia_t] * zc[ib_t]).sum(dim=1).cpu().numpy()
    order = np.argsort(-scores)
    y = y_np[order]
    s_sorted = scores[order]
    n_pos, n_neg = float(np.sum(y == 1)), float(np.sum(y == 0))
    fnr = 1.0 - np.cumsum(y == 1) / n_pos
    fpr = np.cumsum(y == 0) / n_neg
    best = int(np.argmin(np.abs(fpr - fnr)))
    eer_pct = float(0.5 * (fpr[best] + fnr[best]) * 100.0)
    tau = float(s_sorted[best])
    cv_pos = (y_np == 1) & cv_np
    cv_frr = float(np.mean(scores[cv_pos] < tau) * 100.0) if np.any(cv_pos) else float("nan")
    return eer_pct, cv_frr


@torch.no_grad()
def sample_active_tempered_bank(W_real: torch.Tensor, bank_size: int, cutoff: float = 0.99, alpha: float = 0.7, seed: int = 42) -> torch.Tensor:
    device = W_real.device
    N, D = W_real.shape
    sims = W_real @ W_real.t()
    sims.fill_diagonal_(-2.0)
    nn_real = sims.max(dim=1).values
    q_lo, q_hi = torch.quantile(nn_real, torch.tensor([0.05, 0.95], device=device)).tolist()

    mu = W_real.mean(dim=0)
    xc = W_real - mu
    cov = (xc.t() @ xc) / max(N - 1, 1)
    cov = 0.5 * (cov + cov.t())
    eigvals, eigvecs = torch.linalg.eigh(cov)
    eigvals = eigvals.flip(0).clamp(min=0.0)
    eigvecs = eigvecs.flip(1)
    cum = torch.cumsum(eigvals, dim=0) / eigvals.sum().clamp(min=1e-12)
    r_act = min(int(torch.searchsorted(cum, torch.tensor(cutoff, device=device)).item()) + 1, D, max(1, N - 1))
    e_act = eigvals[:r_act].clamp(min=0.0)
    lam = torch.where(e_act > 0, e_act.pow(alpha), torch.zeros_like(e_act))
    lam = lam * (e_act.sum() / lam.sum().clamp(min=1e-12))
    V_act = eigvecs[:, :r_act]

    g = torch.Generator(device=device).manual_seed(seed)
    kept = []
    tot = 0
    for _ in range(30):
        z = torch.randn((2048, r_act), device=device, generator=g) * lam.sqrt()
        cand = F.normalize(mu + z @ V_act.t(), dim=1)
        near = (cand @ W_real.t()).max(dim=1).values
        ok = cand[(near >= q_lo) & (near <= q_hi)]
        if len(ok):
            kept.append(ok)
            tot += len(ok)
            if tot >= bank_size:
                break
    return torch.cat(kept, dim=0)[:bank_size]


def am_loss(z: torch.Tensor, y: torch.Tensor, W: torch.Tensor, s: float = 30.0, m: float = 0.2) -> torch.Tensor:
    logits = s * (z @ F.normalize(W, dim=1).t())
    logits = logits.clone()
    logits[torch.arange(len(z), device=z.device), y] -= s * m
    return F.cross_entropy(logits, y)


def run_arm(
    name: str,
    mode: str,
    w_syn: float,
    k_active: int,
    X_tr: torch.Tensor,
    Y_tr: torch.Tensor,
    W_init: torch.Tensor,
    mu_init: torch.Tensor,
    W_virt_pool: torch.Tensor,
    v1_pack: tuple,
    v2_pack: tuple,
    *,
    epochs: int = 8,
    batch_size: int = 512,
    lr: float = 5e-4,
    lambda_anchor: float = 1e-2,
    seed: int = 42,
) -> dict:
    device = X_tr.device
    N_utt, D = X_tr.shape
    N_spk = len(W_init)
    g = torch.Generator(device=device).manual_seed(seed)

    A = nn.Parameter(torch.eye(D, device=device, dtype=torch.float32))
    W_real = nn.Parameter(W_init.clone())
    mu_ema = mu_init.clone()
    W_v = W_virt_pool[:k_active]

    opt = torch.optim.Adam([A, W_real], lr=lr)
    total_steps = epochs * (N_utt // batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(total_steps, 1), eta_min=0.0)
    eye = torch.eye(D, device=device)

    for _ep in range(epochs):
        perm = torch.randperm(N_utt, device=device, generator=g)
        for start in range(0, N_utt - batch_size + 1, batch_size):
            sl = perm[start : start + batch_size]
            xb, yb = X_tr[sl], Y_tr[sl]
            zb = F.normalize(xb @ A.t(), dim=1)
            mub = mu_ema[yb].detach()
            W_n = F.normalize(W_real, dim=1)
            W_sh = torch.cat([W_n, W_v], dim=0)

            if mode in ("memvir", "coupled_full"):
                loss = am_loss(zb, yb, W_sh)
            else:
                loss = am_loss(zb, yb, W_n)

            if mode == "center":
                loss = loss + w_syn * (1.0 - (zb * mub).sum(dim=1)).mean()
            elif mode in ("coupled_full", "decoupled_full", "decoupled_euc"):
                v_idx = torch.randint(0, k_active, (batch_size,), device=device, generator=g)
                wt = W_v[v_idx]
                yv = N_spk + v_idx
                if mode == "decoupled_euc":
                    syn_z = F.normalize(wt + (zb - mub), dim=1)
                else:
                    syn_z = exp_map(wt, transport(log_map(mub, zb), mub, wt))
                loss = loss + w_syn * am_loss(syn_z, yv, W_sh)

            loss = loss + 0.5 * lambda_anchor * (A - eye).pow(2).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()

            with torch.no_grad():
                W_real.copy_(F.normalize(W_real, dim=1))
                uniq, inv = yb.unique(return_inverse=True)
                sums = torch.zeros(len(uniq), D, device=device)
                sums.index_add_(0, inv, zb.detach())
                bm = F.normalize(sums, dim=1)
                mu_ema[uniq] = F.normalize(0.9 * mu_ema[uniq] + 0.1 * bm, dim=1)

    with torch.no_grad():
        v1_emb, v1_y, v1_a, v1_b, v1_cv = v1_pack
        v2_emb, v2_y, v2_a, v2_b, v2_cv = v2_pack
        z1 = F.normalize(v1_emb @ A.t(), dim=1)
        z2 = F.normalize(v2_emb @ A.t(), dim=1)
        e1, cv1 = eer_and_cv_frr(z1, v1_y, v1_a, v1_b, v1_cv)
        e2, cv2 = eer_and_cv_frr(z2, v2_y, v2_a, v2_b, v2_cv)
        z_tr_sub = F.normalize(X_tr[:4096] @ A.t(), dim=1)
        ic = float((z_tr_sub * mu_ema[Y_tr[:4096]]).sum(dim=1).median().item())
        return {
            "arm": name,
            "mode": mode,
            "w_syn": w_syn,
            "k_active": k_active,
            "vox1o_eer": round(e1, 3),
            "vox1o_cv_frr": round(cv1, 3),
            "vox2_eer": round(e2, 3),
            "vox2_cv_frr": round(cv2, 3),
            "vox1o_erank": round(erank_torch(z1), 2),
            "intra_cos": round(ic, 4),
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Speech Pareto Frontier on device={device}")
    t0 = time.time()
    d = np.load(args.bundle)
    X_tr = F.normalize(torch.from_numpy(d["train_emb"].astype(np.float32)).to(device), dim=1)
    Y_tr = torch.from_numpy(d["train_labels"].astype(np.int64)).to(device)
    W_init = F.normalize(torch.from_numpy(d["W_init"].astype(np.float32)).to(device), dim=1)
    N_spk, D = W_init.shape
    sums = torch.zeros(N_spk, D, device=device)
    sums.index_add_(0, Y_tr, X_tr)
    mu_init = F.normalize(sums, dim=1)

    v1_pack = (
        torch.from_numpy(d["vox1o_emb"].astype(np.float32)).to(device),
        d["vox1o_y"],
        torch.from_numpy(d["vox1o_a"].astype(np.int64)).to(device),
        torch.from_numpy(d["vox1o_b"].astype(np.int64)).to(device),
        d["vox1o_cv"],
    )
    v2_pack = (
        torch.from_numpy(d["vox2_emb"].astype(np.float32)).to(device),
        d["vox2_y"],
        torch.from_numpy(d["vox2_a"].astype(np.int64)).to(device),
        torch.from_numpy(d["vox2_b"].astype(np.int64)).to(device),
        d["vox2_cv"],
    )

    e1_0, cv1_0 = eer_and_cv_frr(*v1_pack)
    e2_0, cv2_0 = eer_and_cv_frr(*v2_pack)
    print(f"Step-0 Parity: Vox1-O={e1_0:.4f}% (CV-FRR={cv1_0:.3f}%) | Blind Vox2-92={e2_0:.4f}% (CV-FRR={cv2_0:.3f}%)")

    W_virt_pool = sample_active_tempered_bank(W_init, 4000, cutoff=0.99, alpha=0.7, seed=42)
    arms = [
        ("Base", "base", 0.0, 1000),
        ("CenterLoss (w=0.10)", "center", 0.10, 1000),
        ("CenterLoss (w=0.27)", "center", 0.27, 1000),
        ("CenterLoss (w=0.50)", "center", 0.50, 1000),
        ("CenterLoss (w=0.80)", "center", 0.80, 1000),
        ("CenterLoss (w=1.20)", "center", 1.20, 1000),
        ("CenterLoss (w=1.80)", "center", 1.80, 1000),
        ("Coupled MemVir (K=1000)", "memvir", 0.0, 1000),
        ("Coupled MemVir (K=3000)", "memvir", 0.0, 3000),
        ("Coupled GeoVirt-Full (w=0.58)", "coupled_full", 0.58, 1000),
        ("Decoupled GeoVirt-Full (w=0.30)", "decoupled_full", 0.30, 1000),
        ("Decoupled GeoVirt-Full (w=0.58)", "decoupled_full", 0.58, 1000),
        ("Decoupled GeoVirt-Full (w=1.00)", "decoupled_full", 1.00, 1000),
        ("Decoupled Euclidean (w=0.58)", "decoupled_euc", 0.58, 1000),
    ]
    print(f"\n{'Arm':<33} | {'Vox1-O EER':<10} | {'CV-FRR':<8} | {'Blind Vox2-92':<13} | {'V1O erank':<9} | {'intra_cos'}")
    results = []
    for name, mode, ws, ka in arms:
        r = run_arm(name, mode, ws, ka, X_tr, Y_tr, W_init, mu_init, W_virt_pool, v1_pack, v2_pack, epochs=args.epochs)
        results.append(r)
        print(
            f"{r['arm']:<33} | {r['vox1o_eer']:9.3f}% | {r['vox1o_cv_frr']:7.3f}% | "
            f"{r['vox2_eer']:12.3f}% | {r['vox1o_erank']:9.2f} | {r['intra_cos']:.4f}",
            flush=True,
        )
    print(f"\nElapsed: {time.time() - t0:.1f}s")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"step0": {"vox1o_eer": e1_0, "vox2_eer": e2_0}, "results": results}, indent=2))


if __name__ == "__main__":
    main()
