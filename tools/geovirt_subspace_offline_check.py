"""Stage 1 offline verification for GeoVirt on the frozen 3.11 Vox1 embedding space.

Run on GPU (Kaggle T4 or Delta/PSC compute node; never on the local CPU unless --allow-cpu is passed explicitly).
Inputs: results_psc/train_embeddings_20261027_49937140 (embeddings.npy, prototypes.npy, meta.csv).

Checks four pre-registered questions before spending cluster training SU:
  1. Goldilocks Annulus & Law 1 calibration:
     - PCA spectrum of real speaker directions;
     - Leave-one-out (LOO) nearest-neighbor band [q05, q95] vs held-out unseen real speakers;
     - Exact sample-to-prototype intrusion rate P(<x_i, w_syn> > <x_i, w_yi> - m) and negative-logit mass
       across Midpoints, Goldilocks Annulus, and finite-M isotropic vectors.
  2. Module A placement showdown (held-out unseen speakers, 192-D):
     - Subspace-Diffusion vs Subspace-Gaussian (isotropic PPCA & anisotropic residual) across k in {16, 32, 64, 192};
     - Reports raw acceptance/copy/outlier rates, rank-(1,2,4,8,16,32) profile match, RBF MMD^2 vs held-out real
       speakers, and 1-NN coverage of held-out speakers.
  3. 1k -> 10k -> 100k -> 1M packing capacity inside the Goldilocks annulus:
     - Throughput, annulus acceptance rate, and pairwise crowding (share with nearest other virtual speaker > tau_high).
  4. Module B utterance-distribution check on held-out speakers:
     - Prototype-to-mean offset energy share;
     - Utterance-level MMD^2 of Riemannian Tangent Transport (from empirical mean mu_y) vs Euclidean shift vs
       fitted tangent Gaussian vs midpoint vs real-split floor.

Usage:
  python tools/geovirt_subspace_offline_check.py \
      --data results_psc/train_embeddings_20261027_49937140 \
      --out  results_geovirt_stage1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from caarma.components.identity_diffusion import (  # noqa: E402
    Denoiser,
    chunked_max_cos,
    fit_subspace,
    subspace_decode,
    subspace_encode,
)
from criterion.reparam_speaker_generator import (  # noqa: E402
    exp_map,
    fit_speaker_distribution,
    log_map,
    project,
    psd_factor,
    transport,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def quantiles(x: torch.Tensor) -> Dict[str, float]:
    arr = x.detach().float().cpu().numpy()
    return {
        "p05": float(np.percentile(arr, 5)),
        "p25": float(np.percentile(arr, 25)),
        "median": float(np.median(arr)),
        "p75": float(np.percentile(arr, 75)),
        "p95": float(np.percentile(arr, 95)),
    }


@torch.no_grad()
def rank_profile(points: torch.Tensor, ref: torch.Tensor, exclude_self: bool = False,
                 ranks: Tuple[int, ...] = (1, 2, 4, 8, 16, 32)) -> Dict[str, Dict[str, float]]:
    sims = points @ ref.t()
    if exclude_self:
        sims.fill_diagonal_(-2.0)
    top = sims.topk(max(ranks), dim=1).values
    return {str(r): quantiles(top[:, r - 1]) for r in ranks}


@torch.no_grad()
def rbf_mmd2(x: torch.Tensor, y: torch.Tensor, sigmas: Tuple[float, ...] = (0.25, 0.5, 1.0, 2.0)) -> float:
    """Unbiased multi-scale RBF MMD^2 on unit vectors (subsampled to <=2048 per set for speed)."""
    x, y = x.float(), y.float()
    if len(x) > 2048:
        x = x[:2048]
    if len(y) > 2048:
        y = y[:2048]
    dxx = torch.cdist(x, x).pow(2)
    dyy = torch.cdist(y, y).pow(2)
    dxy = torch.cdist(x, y).pow(2)
    nx, ny = len(x), len(y)
    eye_x = torch.eye(nx, dtype=torch.bool, device=x.device)
    eye_y = torch.eye(ny, dtype=torch.bool, device=y.device)
    total = 0.0
    for s in sigmas:
        denom = 2.0 * s * s
        kxx = torch.exp(-dxx / denom).masked_fill(eye_x, 0.0).sum() / max(1, nx * (nx - 1))
        kyy = torch.exp(-dyy / denom).masked_fill(eye_y, 0.0).sum() / max(1, ny * (ny - 1))
        kxy = torch.exp(-dxy / denom).mean()
        total += float((kxx + kyy - 2.0 * kxy).item())
    return total / len(sigmas)


def train_denoiser(data: torch.Tensor, dim: int, unit: bool, hidden: int, steps: int,
                   iterations: int, batch_size: int, lr: float, seed: int) -> Tuple[Denoiser, List[float]]:
    device = data.device
    with torch.random.fork_rng(devices=[]):
        model = Denoiser(dim, hidden, steps, cond_dim=0, unit=unit).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    g = torch.Generator(device=device).manual_seed(seed)
    cond = torch.zeros((batch_size, 0), device=device)
    losses = []
    n = len(data)
    model.train()
    for _ in range(iterations):
        idx = torch.randint(0, n, (batch_size,), device=device, generator=g)
        opt.zero_grad()
        loss = model.loss(data[idx], cond, g)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    model.eval()
    return model, losses


@torch.no_grad()
def draw_candidates(kind: str, k: int, residual_mode: str, n_draw: int, real_fit: torch.Tensor,
                    sub: dict | None, full_mean: torch.Tensor, full_factor: torch.Tensor,
                    model: Denoiser | None, g: torch.Generator, chunk: int = 1024) -> torch.Tensor:
    device = real_fit.device
    dim = real_fit.shape[1]
    out = []
    remaining = n_draw
    while remaining > 0:
        b = min(chunk, remaining)
        if kind == "gaussian":
            if k < dim:
                z_k = torch.randn((b, k), device=device, generator=g)
                cand = subspace_decode(z_k, sub, g, residual_mode=residual_mode)
            else:
                noise = torch.randn((b, dim), device=device, generator=g)
                cand = F.normalize(full_mean + noise @ full_factor.t(), dim=1)
        elif kind == "diffusion":
            if k < dim:
                z_k = model.sample(torch.zeros((b, 0), device=device), g)
                cand = subspace_decode(z_k, sub, g, residual_mode=residual_mode)
            else:
                cand = model.sample(torch.zeros((b, 0), device=device), g)
        else:
            raise ValueError(kind)
        out.append(cand)
        remaining -= b
    return torch.cat(out, dim=0)


@torch.no_grad()
def filter_goldilocks(candidates: torch.Tensor, real_fit: torch.Tensor, low: float, high: float,
                      max_keep: int, apply_crowding: bool = True) -> Tuple[torch.Tensor, Dict[str, float]]:
    near = chunked_max_cos(candidates, real_fit)
    n_total = len(candidates)
    n_copies = int((near > high).sum().item())
    n_outliers = int((near < low).sum().item())
    in_band = candidates[(near >= low) & (near <= high)]
    n_in_band = len(in_band)
    if not apply_crowding or n_in_band == 0:
        kept = in_band[:max_keep]
        return kept, {
            "drawn": n_total,
            "in_band_rate": n_in_band / max(1, n_total),
            "copy_rate": n_copies / max(1, n_total),
            "outlier_rate": n_outliers / max(1, n_total),
            "accepted": len(kept),
            "crowded": 0,
        }
    kept = candidates.new_zeros((0, candidates.shape[1]))
    crowded = 0
    block = 256
    for start in range(0, n_in_band, block):
        if len(kept) >= max_keep:
            break
        batch = in_band[start : start + block]
        if len(kept):
            free = chunked_max_cos(batch, kept) <= high
            crowded += int((~free).sum().item())
            batch = batch[free]
        clash = (batch @ batch.t() > high).cpu()
        chosen = []
        for i in range(len(batch)):
            if any(bool(clash[i, j]) for j in chosen):
                crowded += 1
            else:
                chosen.append(i)
        if chosen:
            kept = torch.cat([kept, batch[chosen]], dim=0)[:max_keep]
    return kept, {
        "drawn": n_total,
        "in_band_rate": n_in_band / max(1, n_total),
        "copy_rate": n_copies / max(1, n_total),
        "outlier_rate": n_outliers / max(1, n_total),
        "accepted": len(kept),
        "crowded": crowded,
    }


@torch.no_grad()
def law1_sample_intrusion(units: torch.Tensor, labels: torch.Tensor, U: torch.Tensor,
                          virtual_sets: Dict[str, torch.Tensor], margin: float = 0.2,
                          scale: float = 30.0, max_samples: int = 8192) -> Dict[str, dict]:
    """Measure exact sample-to-prototype cosine <x_i, w_syn> vs positive margin boundary <x_i, w_yi> - m."""
    x = units[:max_samples]
    y = labels[:max_samples]
    pos_cos = (x * U[y]).sum(dim=1)
    boundary = pos_cos - margin
    pos_mass = torch.exp(scale * boundary)
    out = {
        "real_pos_cos": quantiles(pos_cos),
        "real_boundary_cos_minus_m": quantiles(boundary),
    }
    for name, W_v in virtual_sets.items():
        max_neg = chunked_max_cos(x, W_v)
        intrusion = (max_neg > boundary).float().mean().item()
        # Exact ratio of max single virtual negative weight to positive margin weight: exp(s * (max_neg - boundary))
        max_ratio = torch.exp((scale * (max_neg - boundary)).clamp(min=-40.0, max=40.0))
        # Total virtual negative mass relative to positive margin weight (computed in chunks over W_v)
        neg_mass = torch.zeros_like(pos_mass)
        for start in range(0, len(W_v), 2048):
            logits = scale * (x @ W_v[start : start + 2048].t())
            neg_mass += torch.exp((logits - scale * boundary[:, None]).clamp(min=-40.0, max=40.0)).sum(dim=1)
        out[name] = {
            "num_virtual": int(len(W_v)),
            "max_sample_cos": quantiles(max_neg),
            "intrusion_rate_over_pos_minus_m": float(intrusion),
            "max_neg_over_pos_weight_median": float(max_ratio.median().item()),
            "sum_neg_over_pos_weight_median": float(neg_mass.median().item()),
        }
    return out


@torch.no_grad()
def packing_capacity_check(scales: List[int], kind: str, k: int, residual_mode: str,
                           real_fit: torch.Tensor, sub: dict | None, full_mean: torch.Tensor,
                           full_factor: torch.Tensor, model: Denoiser | None,
                           low: float, high: float, seed: int, probe_size: int = 4096) -> Dict[str, dict]:
    """Measure Goldilocks acceptance, throughput, and pairwise crowding from 1k up to 1M identities."""
    device = real_fit.device
    results = {}
    for target in scales:
        g = torch.Generator(device=device).manual_seed(seed + target)
        t0 = time.time()
        # Draw in chunks until we accumulate `target` annulus-accepted identities (capped at 10x draws).
        accepted = []
        total_drawn = 0
        max_draws = max(target * 10, 10000)
        chunk = 8192 if kind == "gaussian" else 2048
        while sum(len(a) for a in accepted) < target and total_drawn < max_draws:
            need = target - sum(len(a) for a in accepted)
            b = min(chunk, max(2048, need * 2))
            cand = draw_candidates(kind, k, residual_mode, b, real_fit, sub, full_mean, full_factor, model, g, chunk=b)
            total_drawn += b
            near = chunked_max_cos(cand, real_fit)
            keep = cand[(near >= low) & (near <= high)]
            if len(keep):
                # Store fp16 on CPU when target >= 200k so a single 16GB T4 never OOMs.
                accepted.append(keep.half().cpu() if target >= 200_000 else keep)
        elapsed = time.time() - t0
        if not accepted:
            results[str(target)] = {"target": target, "accepted": 0, "drawn": total_drawn, "seconds": round(elapsed, 2)}
            continue
        bank = torch.cat(accepted, dim=0)[:target]
        n_acc = len(bank)
        # Measure pairwise crowding: exact on GPU if <= 10k, stratified exact probe of 4096 vs full bank otherwise.
        probe_idx = torch.arange(n_acc) if n_acc <= probe_size else torch.randperm(n_acc)[:probe_size]
        probes = bank[probe_idx].to(device, dtype=torch.float32)
        best = torch.full((len(probes),), -2.0, device=device)
        block = 16384
        for start in range(0, n_acc, block):
            sl = bank[start : start + block].to(device, dtype=torch.float32)
            sims = probes @ sl.t()
            # Mask exact self matches
            end = start + len(sl)
            in_block = (probe_idx >= start) & (probe_idx < end)
            if in_block.any():
                rows = torch.nonzero(in_block, as_tuple=False).squeeze(1).to(device)
                cols = (probe_idx[in_block] - start).to(device)
                sims[rows, cols] = -2.0
            best = torch.maximum(best, sims.max(dim=1).values)
        results[str(target)] = {
            "target": target,
            "accepted_in_annulus": int(n_acc),
            "drawn": int(total_drawn),
            "annulus_accept_rate": float(n_acc / max(1, total_drawn)),
            "seconds": round(elapsed, 2),
            "ids_per_sec": round(n_acc / max(1e-6, elapsed), 1),
            "nearest_other_virtual": quantiles(best),
            "crowded_over_tau_high_rate": float((best > high).float().mean().item()),
            "near_duplicate_over_0p9_rate": float((best > 0.90).float().mean().item()),
        }
    return results


@torch.no_grad()
def module_b_utterance_check(units: torch.Tensor, labels: torch.Tensor, U: torch.Tensor,
                             fit_mask: torch.Tensor, held_speakers: torch.Tensor, seed: int) -> Dict[str, float]:
    """Compare utterance-level MMD^2 against held-out real recordings across transport schemes."""
    device = units.device
    g = torch.Generator(device=device).manual_seed(seed)
    fit_units, fit_labels = units[fit_mask], labels[fit_mask]
    state, fit_rec = fit_speaker_distribution(fit_units, fit_labels, U, seed=seed)

    # Compute empirical unit means mu_y for all speakers
    num_spk, dim = U.shape
    means = U.clone()
    uniq, inv = labels.unique(return_inverse=True)
    sums = torch.zeros(len(uniq), dim, device=device)
    sums.index_add_(0, inv, units)
    means[uniq] = F.normalize(sums, dim=1)

    # Measure prototype-to-mean offset energy share directly on held-out speakers
    held_mask = torch.isin(labels, held_speakers)
    held_units, held_labels = units[held_mask], labels[held_mask]
    total_tangent = log_map(U[held_labels], held_units)
    mean_offset = log_map(U[held_labels], means[held_labels])
    offset_share_direct = float(mean_offset.pow(2).sum() / total_tangent.pow(2).sum().clamp(min=1e-12))

    # Split held-out utterances into two halves (real floor) and evaluate centered utterance distributions around W_k
    # Compare tangent vectors centered at empirical speaker mean mu_k (pure within-speaker session variation)
    perm = torch.randperm(len(held_units), device=device, generator=g)
    half = min(2048, len(held_units) // 2)
    ref_a = held_units[perm[:half]]
    ref_b = held_units[perm[half : 2 * half]]
    lbl_b = held_labels[perm[half : 2 * half]]

    # Transport source utterances from fit speakers onto held-out speaker empirical means
    src_idx = torch.randint(0, len(fit_units), (half,), device=device, generator=g)
    src_x, src_y = fit_units[src_idx], fit_labels[src_idx]
    src_mu = means[src_y]
    dst_mu = means[lbl_b]
    dst_w = U[lbl_b]

    # 1. GeoVirt Module B: Riemannian Parallel Transport from empirical mean mu_y -> dst_mu
    v_ema = log_map(src_mu, src_x)
    geo_ema = exp_map(dst_mu, transport(v_ema, src_mu, dst_mu))

    # 2. Classifier-weight transport (subtracting fitted offset)
    v_w = log_map(U[src_y], src_x) - project(U[src_y], state["offsets"][src_y])
    geo_w = exp_map(dst_mu, transport(v_w, U[src_y], dst_mu))

    # 3. Euclidean residual shift (Feature Transfer style)
    euc = F.normalize(dst_mu + (src_x - src_mu), dim=1)

    # 4. Fitted Gaussian tangent spread
    eps = torch.randn((half, dim), device=device, generator=g)
    gauss = exp_map(dst_mu, project(dst_mu, state["gain"] * (eps @ state["B"].t())))

    # 5. Midpoint baseline (average of src_x and another random fit utterance)
    src_idx2 = torch.randint(0, len(fit_units), (half,), device=device, generator=g)
    mid = F.normalize(0.5 * (src_x + fit_units[src_idx2]), dim=1)

    return {
        "fit_offset_energy_share": float(fit_rec["offset_energy_share"]),
        "held_prototype_to_mean_energy_share": offset_share_direct,
        "mmd2_real_split_floor": rbf_mmd2(ref_a, ref_b),
        "mmd2_geovirt_riemannian_ema_mean": rbf_mmd2(ref_a, geo_ema),
        "mmd2_riemannian_classifier_minus_offset": rbf_mmd2(ref_a, geo_w),
        "mmd2_euclidean_feature_transfer": rbf_mmd2(ref_a, euc),
        "mmd2_fitted_tangent_gaussian": rbf_mmd2(ref_a, gauss),
        "mmd2_midpoint_control": rbf_mmd2(ref_a, mid),
        "intra_cos_real_median": float((ref_b * dst_mu).sum(1).median().item()),
        "intra_cos_geovirt_ema_median": float((geo_ema * dst_mu).sum(1).median().item()),
        "intra_cos_euclidean_median": float((euc * dst_mu).sum(1).median().item()),
        "intra_cos_dst_w_real_median": float((ref_b * dst_w).sum(1).median().item()),
    }


def main():
    parser = argparse.ArgumentParser(description="GeoVirt Stage 1 offline verification on frozen 3.11 embeddings.")
    parser.add_argument("--data", type=Path, required=True, help="Directory with embeddings.npy, prototypes.npy, meta.csv")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for JSON report")
    parser.add_argument("--dims", type=str, default="16,32,64,192", help="Comma-separated subspace dimensions k")
    parser.add_argument("--scales", type=str, default="1000,10000,100000,1000000", help="Comma-separated packing scales M")
    parser.add_argument("--held-speakers", type=int, default=120, help="Number of held-out unseen real speakers")
    parser.add_argument("--iters", type=int, default=1500, help="Denoiser training iterations per subspace k")
    parser.add_argument("--steps", type=int, default=100, help="DDPM diffusion steps")
    parser.add_argument("--hidden", type=int, default=512, help="Denoiser MLP hidden width")
    parser.add_argument("--eval-draws", type=int, default=4096, help="Raw candidates per (method, k) for placement eval")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-cpu", action="store_true", help="Explicitly allow CPU (e.g. Kaggle CPU fallback)")
    args = parser.parse_args()

    if not torch.cuda.is_available() and not args.allow_cpu:
        raise SystemExit("GPU required (Kaggle or cluster compute node); pass --allow-cpu only on Kaggle CPU fallback")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)

    emb_path, proto_path, meta_path = args.data / "embeddings.npy", args.data / "prototypes.npy", args.data / "meta.csv"
    emb = torch.tensor(np.load(emb_path), dtype=torch.float32, device=device)
    W = torch.tensor(np.load(proto_path), dtype=torch.float32, device=device)  # (192, 1211)
    labels = torch.tensor(np.loadtxt(meta_path, delimiter=",", skiprows=1, usecols=2, dtype=np.int64), device=device)
    units = F.normalize(emb, dim=1)
    U = F.normalize(W.t(), dim=1)  # (1211, 192)
    num_speakers, dim = U.shape
    dims = [int(s) for s in args.dims.split(",") if s.strip()]
    scales = [int(s) for s in args.scales.split(",") if s.strip()]

    rng = np.random.default_rng(args.seed)
    held_idx = np.sort(rng.choice(num_speakers, size=args.held_speakers, replace=False))
    held = torch.tensor(held_idx, device=device, dtype=torch.long)
    fit_spk_mask = ~torch.isin(torch.arange(num_speakers, device=device), held)
    U_fit = U[fit_spk_mask]
    U_held = U[held]
    fit_utt_mask = ~torch.isin(labels, held)

    report = {
        "device": str(device),
        "seed": args.seed,
        "inputs": {
            "utterances": int(len(units)),
            "speakers_total": int(num_speakers),
            "speakers_fit": int(len(U_fit)),
            "speakers_held": int(len(U_held)),
            "dim": int(dim),
            "embeddings_sha256": sha256_file(emb_path),
            "prototypes_sha256": sha256_file(proto_path),
        },
    }

    # ------------------------------------------------------------------ 1. PCA spectrum & Goldilocks calibration
    centered = U_fit - U_fit.mean(0, keepdim=True)
    cov = centered.t() @ centered / max(1, len(U_fit) - 1)
    eigvals = torch.linalg.eigvalsh(0.5 * (cov + cov.t())).flip(0).clamp(min=0.0)
    cumvar = torch.cumsum(eigvals, dim=0) / eigvals.sum().clamp(min=1e-12)
    report["pca_explained_variance"] = {
        str(k): float(cumvar[min(k, dim) - 1].item()) for k in sorted(set(dims + [16, 32, 64, 96, 128, dim]))
    }

    loo_sim = U_fit @ U_fit.t()
    loo_sim.fill_diagonal_(-2.0)
    loo_near = loo_sim.max(1).values
    q05, q95 = torch.quantile(loo_near, torch.tensor([0.05, 0.95], device=device)).tolist()
    q10, q90 = torch.quantile(loo_near, torch.tensor([0.10, 0.90], device=device)).tolist()
    held_profile = rank_profile(U_held, U_fit, exclude_self=False)
    loo_profile = rank_profile(U_fit, U_fit, exclude_self=True)
    held_near = (U_held @ U_fit.t()).max(1).values
    # Also compute empirical utterance unit means mu_k for held-out vs fit speakers (reflects test-time embedding space)
    emp_means = U.clone()
    u_spk, u_inv = labels.unique(return_inverse=True)
    u_sums = torch.zeros(len(u_spk), dim, device=device)
    u_sums.index_add_(0, u_inv, units)
    emp_means[u_spk] = F.normalize(u_sums, dim=1)
    mu_fit = emp_means[fit_spk_mask]
    mu_held = emp_means[held]
    mu_held_vs_u_fit_profile = rank_profile(mu_held, U_fit, exclude_self=False)
    mu_held_vs_mu_fit_profile = rank_profile(mu_held, mu_fit, exclude_self=False)
    report["goldilocks_calibration"] = {
        "loo_band_q05_q95": [q05, q95],
        "loo_band_q10_q90": [q10, q90],
        "held_share_inside_loo_q05_q95": float(((held_near >= q05) & (held_near <= q95)).float().mean().item()),
        "loo_rank_profile": loo_profile,
        "held_unseen_rank_profile": held_profile,
        "held_empirical_mean_vs_U_fit_profile": mu_held_vs_u_fit_profile,
        "held_empirical_mean_vs_mu_fit_profile": mu_held_vs_mu_fit_profile,
    }

    # ------------------------------------------------------------------ 2. Subspace-Diffusion vs Subspace-Gaussian
    full_mean = U_fit.mean(0, keepdim=True)
    full_factor, _ = psd_factor(cov)
    placement_results = {}
    trained_models = {}
    subspaces = {}

    for k in dims:
        sub = fit_subspace(U_fit, k) if k < dim else None
        subspaces[k] = sub
        diff_data = subspace_encode(U_fit, sub) if k < dim else U_fit
        model, loss_curve = train_denoiser(
            diff_data, dim=k, unit=(k == dim), hidden=args.hidden, steps=args.steps,
            iterations=args.iters, batch_size=min(256, len(U_fit)), lr=1e-3, seed=args.seed + k,
        )
        trained_models[k] = model
        modes = ["isotropic", "anisotropic"] if k < dim else ["full"]
        for kind in ("gaussian", "diffusion"):
            for rmode in modes:
                key = f"{kind}_k{k}_{rmode}"
                g = torch.Generator(device=device).manual_seed(args.seed * 100 + k)
                raw = draw_candidates(kind, k, rmode if k < dim else "isotropic", args.eval_draws, U_fit,
                                      sub, full_mean, full_factor, model if kind == "diffusion" else None, g)
                kept, stats = filter_goldilocks(raw, U_fit, q05, q95, max_keep=1000, apply_crowding=True)
                raw_prof = rank_profile(raw[:1000], U_fit)
                kept_prof = rank_profile(kept, U_fit) if len(kept) >= 32 else None
                mmd_raw = rbf_mmd2(U_held, raw[:1000])
                mmd_kept = rbf_mmd2(U_held, kept) if len(kept) >= 32 else float("nan")
                held_cov = float((U_held @ kept.t()).max(1).values.median().item()) if len(kept) else float("nan")
                entry = {
                    "kind": kind,
                    "subspace_dim": k,
                    "residual_mode": rmode,
                    "filter_stats": stats,
                    "mmd2_raw_vs_held": mmd_raw,
                    "mmd2_gated_vs_held": mmd_kept,
                    "held_coverage_median_cos": held_cov,
                    "raw_rank1_median": raw_prof["1"]["median"],
                    "gated_rank_profile": kept_prof,
                    "gated_rank1_abs_err": abs(kept_prof["1"]["median"] - held_profile["1"]["median"])
                    if kept_prof else float("nan"),
                }
                if kind == "diffusion":
                    entry["denoiser_loss_start"] = float(np.mean(loss_curve[:50]))
                    entry["denoiser_loss_end"] = float(np.mean(loss_curve[-50:]))
                placement_results[key] = entry
                print(
                    f"[Placement] {key:28s} | in_band={stats['in_band_rate']:.3f} "
                    f"mmd_raw={mmd_raw:.5f} mmd_gated={mmd_kept:.5f} "
                    f"r1={kept_prof['1']['median'] if kept_prof else float('nan'):.3f} "
                    f"(held={held_profile['1']['median']:.3f})",
                    flush=True,
                )

    report["placement_comparison"] = placement_results

    # Pick best Gaussian & best Diffusion by gated MMD^2 (requiring at least 500 accepted identities)
    def pick_best(kind: str) -> str:
        cands = [
            (v["mmd2_gated_vs_held"], name)
            for name, v in placement_results.items()
            if v["kind"] == kind and v["filter_stats"]["accepted"] >= 500 and math.isfinite(v["mmd2_gated_vs_held"])
        ]
        if not cands:
            cands = [(v["mmd2_raw_vs_held"], name) for name, v in placement_results.items() if v["kind"] == kind]
        return sorted(cands)[0][1]

    best_gauss_name = pick_best("gaussian")
    best_diff_name = pick_best("diffusion")
    bg, bd = placement_results[best_gauss_name], placement_results[best_diff_name]
    report["pre_registered_verdict"] = {
        "best_gaussian": best_gauss_name,
        "best_diffusion": best_diff_name,
        "gaussian_mmd2": bg["mmd2_gated_vs_held"],
        "diffusion_mmd2": bd["mmd2_gated_vs_held"],
        "diffusion_beats_gaussian_by_5pct": bool(bd["mmd2_gated_vs_held"] < 0.95 * bg["mmd2_gated_vs_held"]),
    }

    # ------------------------------------------------------------------ 3. Law 1 sample-to-prototype intrusion check
    # Construct midpoint prototypes (nearest real neighbor pairs), isotropic random prototypes, and best subspace bank
    pair_nn = loo_sim.argmax(dim=1)
    midpoints = F.normalize(0.5 * (U_fit + U_fit[pair_nn]), dim=1)
    g_iso = torch.Generator(device=device).manual_seed(args.seed + 777)
    iso_1k = F.normalize(torch.randn((1000, dim), device=device, generator=g_iso), dim=1)
    iso_100k = F.normalize(torch.randn((100000, dim), device=device, generator=g_iso), dim=1)
    best_k = bg["subspace_dim"]
    best_rmode = bg["residual_mode"] if best_k < dim else "isotropic"
    sub_bank_raw = draw_candidates("gaussian", best_k, best_rmode, 4096, U_fit, subspaces[best_k],
                                   full_mean, full_factor, None, g_iso)
    sub_bank_1k, _ = filter_goldilocks(sub_bank_raw, U_fit, q05, q95, max_keep=1000, apply_crowding=True)
    report["law1_sample_intrusion"] = law1_sample_intrusion(
        units[fit_utt_mask], labels[fit_utt_mask], U,
        {
            "midpoints_1k": midpoints[:1000],
            "held_unseen_real": U_held,
            f"goldilocks_{best_gauss_name}_1k": sub_bank_1k,
            "isotropic_1k": iso_1k,
            "isotropic_100k": iso_100k,
        },
    )

    # ------------------------------------------------------------------ 4. Packing capacity 1k -> 1M
    report["packing_capacity"] = {
        best_gauss_name: packing_capacity_check(
            scales, "gaussian", best_k, best_rmode, U_fit, subspaces[best_k],
            full_mean, full_factor, None, q05, q95, args.seed + 900,
        ),
        best_diff_name: packing_capacity_check(
            [s for s in scales if s <= 100_000], "diffusion", bd["subspace_dim"],
            bd["residual_mode"] if bd["subspace_dim"] < dim else "isotropic",
            U_fit, subspaces[bd["subspace_dim"]], full_mean, full_factor,
            trained_models[bd["subspace_dim"]], q05, q95, args.seed + 950,
        ),
    }

    # ------------------------------------------------------------------ 5. Module B utterance check
    report["module_b_utterance_check"] = module_b_utterance_check(units, labels, U, fit_utt_mask, held, args.seed)

    out_path = args.out / "geovirt_stage1_report.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved Stage 1 report to {out_path}", flush=True)
    print("Verdict:", json.dumps(report["pre_registered_verdict"], indent=2), flush=True)


if __name__ == "__main__":
    main()
