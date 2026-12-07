"""Track B (0 Delta SU, Colab CPU/GPU): Breakthrough Mechanisms 1 & 2 vs CenterLoss Pareto Frontier.

Tests two mathematically non-CenterLoss mechanisms on zero-leakage Vox1-O (40 spk) + Blind Vox2-92 (92 spk):
  1. Anisotropic Cross-Session Transport:
     - aniso_sess_dir      : project tangent residual log_{mu_y}(z_i) onto per-session drift unit dir
                             u_sess = unit(log_{mu_y}(mu_{y,s})) before Riemannian PT to virtuals.
     - aniso_sess_subspace : fit global rank-r shared cross-session nuisance subspace P_sess from
                             {PT_{mu_y -> mu_bar}(log_{mu_y}(mu_{y,s}))}; project log_{mu_y}(z_i)
                             onto P_sess before PT to virtuals (zero session IDs needed at batch time).
     - center_sess_dir     : AC-level ablation applying direct radial contraction ONLY along u_sess
                             (isolates session projection vs GeoVirt virtual collision gating).
  2. Directional Hard-Boundary Virtuals (breaks random-virtual isotropic averaging E[1 - p_c~] = f(||v||)):
     - hard_boundary       : place virtual prototype w_c~ = unit(0.5 w_y + 0.5 w_{y'}) toward a top-k
                             confusing real neighbor y' != y, masking own class w_y from synthetic
                             negatives so collision pressure is strictly directional toward hard neighbors.
  3. Combo (aniso_sess_dir + hard_boundary).

Evaluates BOTH:
  - Suite 1: Strict apples-to-apples Linear Adapter z = normalize(A x) on exact 3.11 features.
  - Suite 2: 2-layer Residual Nonlinear MLP z = normalize(x + MLP(x)) on under-converged noisy features
             (x_noisy = normalize(x + noise_std * eps)) so W and nonlinear boundaries co-evolve.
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
def sample_active_tempered_bank(
    W_real: torch.Tensor, bank_size: int, cutoff: float = 0.99, alpha: float = 0.7, seed: int = 42
) -> torch.Tensor:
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


@torch.no_grad()
def fit_session_subspace(
    mu_spk: torch.Tensor,
    mu_sess: torch.Tensor,
    sess_to_spk: torch.Tensor,
    rank: int = 48,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit global cross-session nuisance subspace U_sess in T_{mu_bar} S^{d-1}."""
    mu_bar = F.normalize(mu_spk.mean(dim=0, keepdim=True), dim=1)  # (1, D)
    src = mu_spk[sess_to_spk]  # (N_sess, D)
    v_sess = log_map(src, mu_sess)  # (N_sess, D)
    norms = v_sess.norm(dim=1)
    keep = norms > 1e-4
    v_bar = transport(v_sess[keep], src[keep], mu_bar.expand_as(src[keep]))
    cov = (v_bar.t() @ v_bar) / max(len(v_bar) - 1, 1)
    cov = 0.5 * (cov + cov.t())
    eigvals, eigvecs = torch.linalg.eigh(cov)
    eigvecs = eigvecs.flip(1)
    U_sess = eigvecs[:, :rank].contiguous()
    return mu_bar.squeeze(0), U_sess


def am_loss(z: torch.Tensor, y: torch.Tensor, W: torch.Tensor, s: float = 30.0, m: float = 0.2) -> torch.Tensor:
    logits = s * (z @ F.normalize(W, dim=1).t())
    logits = logits.clone()
    logits[torch.arange(len(z), device=z.device), y] -= s * m
    return F.cross_entropy(logits, y)


def boundary_am_loss(
    syn_z: torch.Tensor,
    wt: torch.Tensor,
    W_real_n: torch.Tensor,
    yb: torch.Tensor,
    s: float = 30.0,
    m: float = 0.2,
) -> torch.Tensor:
    """AM-Softmax for per-sample boundary virtual w_tilde_i against real speakers (excluding own y_i)."""
    pos = s * ((syn_z * wt).sum(dim=1, keepdim=True) - m)  # (B, 1)
    neg_real = s * (syn_z @ W_real_n.t())  # (B, N_spk)
    neg_real = neg_real.clone()
    neg_real[torch.arange(len(syn_z), device=syn_z.device), yb] = -1e4
    logits = torch.cat([pos, neg_real], dim=1)
    targets = torch.zeros(len(syn_z), dtype=torch.long, device=syn_z.device)
    return F.cross_entropy(logits, targets)


class LinearAdapter(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.A = nn.Parameter(torch.eye(dim, dtype=torch.float32))
        self.register_buffer("eye", torch.eye(dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x @ self.A.t(), dim=1)

    def anchor_loss(self) -> torch.Tensor:
        return 0.5 * (self.A - self.eye).pow(2).sum()


class ResidualMLPAdapter(nn.Module):
    def __init__(self, dim: int, hidden: int = 384) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.ln = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, dim)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.ln(self.fc1(x)))
        return F.normalize(x + self.fc2(h), dim=1)

    def anchor_loss(self) -> torch.Tensor:
        return 0.5 * (self.fc2.weight.pow(2).sum() + self.fc1.weight.pow(2).mean())


def run_arm(
    suite: str,
    name: str,
    mode: str,
    w_syn: float,
    X_tr: torch.Tensor,
    Y_tr: torch.Tensor,
    S_tr: torch.Tensor,
    sess_to_spk: torch.Tensor,
    W_init: torch.Tensor,
    mu_init: torch.Tensor,
    sess_init: torch.Tensor,
    W_virt_pool: torch.Tensor,
    mu_bar: torch.Tensor,
    U_sess: torch.Tensor,
    v1_pack: tuple,
    v2_pack: tuple,
    *,
    arch: str = "linear",
    epochs: int = 8,
    batch_size: int = 512,
    lr: float = 5e-4,
    lambda_anchor: float = 1e-2,
    k_active: int = 1000,
    top_k_hard: int = 8,
    seed: int = 42,
) -> dict:
    device = X_tr.device
    N_utt, D = X_tr.shape
    N_spk = len(W_init)
    g = torch.Generator(device=device).manual_seed(seed)
    torch.manual_seed(seed)

    adapter: nn.Module = LinearAdapter(D).to(device) if arch == "linear" else ResidualMLPAdapter(D, 384).to(device)
    W_real = nn.Parameter(W_init.clone())
    mu_ema = mu_init.clone()
    sess_ema = sess_init.clone()
    W_v = W_virt_pool[:k_active]

    opt = torch.optim.Adam(list(adapter.parameters()) + [W_real], lr=lr)
    total_steps = epochs * (N_utt // batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(total_steps, 1), eta_min=0.0)

    for _ep in range(epochs):
        # Refresh top-k confusing real neighbors once per epoch (fast, O(N_spk^2))
        with torch.no_grad():
            Wn_ep = F.normalize(W_real, dim=1)
            sim_mat = Wn_ep @ Wn_ep.t()
            sim_mat.fill_diagonal_(-2.0)
            topk_nbrs = torch.topk(sim_mat, k=top_k_hard, dim=1).indices  # (N_spk, K)

        perm = torch.randperm(N_utt, device=device, generator=g)
        for start in range(0, N_utt - batch_size + 1, batch_size):
            sl = perm[start : start + batch_size]
            xb, yb, sb = X_tr[sl], Y_tr[sl], S_tr[sl]
            zb = adapter(xb)
            mub = mu_ema[yb].detach()
            mus = sess_ema[sb].detach()
            W_n = F.normalize(W_real, dim=1)
            W_sh = torch.cat([W_n, W_v], dim=0)

            if mode == "coupled_full":
                loss = am_loss(zb, yb, W_sh)
            else:
                loss = am_loss(zb, yb, W_n)

            if mode == "center":
                loss = loss + w_syn * (1.0 - (zb * mub).sum(dim=1)).mean()

            elif mode == "center_sess_dir":
                v_full = log_map(mub, zb)
                d_sess = log_map(mub, mus).detach()
                dn = d_sess.norm(dim=1, keepdim=True)
                u_sess = d_sess / dn.clamp(min=1e-4)
                mask = (dn > 1e-4).float()
                proj = (v_full * u_sess).sum(dim=1, keepdim=True) * mask
                # Match 1 - cos(theta) ~ 0.5 * theta^2 scale
                loss = loss + w_syn * (0.5 * proj.pow(2)).mean()

            elif mode in ("coupled_full", "decoupled_full"):
                v_idx = torch.randint(0, k_active, (batch_size,), device=device, generator=g)
                wt = W_v[v_idx]
                yv = N_spk + v_idx
                syn_z = exp_map(wt, transport(log_map(mub, zb), mub, wt))
                loss = loss + w_syn * am_loss(syn_z, yv, W_sh)

            elif mode == "aniso_sess_dir":
                v_full = log_map(mub, zb)
                d_sess = log_map(mub, mus).detach()
                dn = d_sess.norm(dim=1, keepdim=True)
                u_sess = d_sess / dn.clamp(min=1e-4)
                mask = (dn > 1e-4).float()
                v_sess = ((v_full * u_sess).sum(dim=1, keepdim=True) * mask) * u_sess
                v_idx = torch.randint(0, k_active, (batch_size,), device=device, generator=g)
                wt = W_v[v_idx]
                yv = N_spk + v_idx
                syn_z = exp_map(wt, transport(v_sess, mub, wt))
                loss = loss + w_syn * am_loss(syn_z, yv, W_sh)

            elif mode == "aniso_sess_subspace":
                v_full = log_map(mub, zb)
                mb = mu_bar.unsqueeze(0).expand_as(mub)
                v_at_bar = transport(v_full, mub, mb)
                v_nuis_bar = (v_at_bar @ U_sess) @ U_sess.t()
                v_idx = torch.randint(0, k_active, (batch_size,), device=device, generator=g)
                wt = W_v[v_idx]
                yv = N_spk + v_idx
                syn_z = exp_map(wt, transport(v_nuis_bar, mb, wt))
                loss = loss + w_syn * am_loss(syn_z, yv, W_sh)

            elif mode == "hard_boundary":
                pick_k = torch.randint(0, top_k_hard, (batch_size,), device=device, generator=g)
                nbr_y = topk_nbrs[yb, pick_k]
                wt = F.normalize(0.5 * W_n[yb].detach() + 0.5 * W_n[nbr_y].detach(), dim=1)
                syn_z = exp_map(wt, transport(log_map(mub, zb), mub, wt))
                loss = loss + w_syn * boundary_am_loss(syn_z, wt, W_n.detach(), yb)

            elif mode == "combo_aniso_hard":
                v_full = log_map(mub, zb)
                d_sess = log_map(mub, mus).detach()
                dn = d_sess.norm(dim=1, keepdim=True)
                u_sess = d_sess / dn.clamp(min=1e-4)
                mask = (dn > 1e-4).float()
                v_sess = ((v_full * u_sess).sum(dim=1, keepdim=True) * mask) * u_sess
                pick_k = torch.randint(0, top_k_hard, (batch_size,), device=device, generator=g)
                nbr_y = topk_nbrs[yb, pick_k]
                wt = F.normalize(0.5 * W_n[yb].detach() + 0.5 * W_n[nbr_y].detach(), dim=1)
                syn_z = exp_map(wt, transport(v_sess, mub, wt))
                loss = loss + w_syn * boundary_am_loss(syn_z, wt, W_n.detach(), yb)

            loss = loss + lambda_anchor * adapter.anchor_loss()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()

            with torch.no_grad():
                W_real.copy_(F.normalize(W_real, dim=1))
                zd = zb.detach()
                # Speaker EMA
                uniq, inv = yb.unique(return_inverse=True)
                sums = torch.zeros(len(uniq), D, device=device)
                sums.index_add_(0, inv, zd)
                mu_ema[uniq] = F.normalize(0.9 * mu_ema[uniq] + 0.1 * F.normalize(sums, dim=1), dim=1)
                # Session EMA
                s_uniq, s_inv = sb.unique(return_inverse=True)
                s_sums = torch.zeros(len(s_uniq), D, device=device)
                s_sums.index_add_(0, s_inv, zd)
                sess_ema[s_uniq] = F.normalize(0.9 * sess_ema[s_uniq] + 0.1 * F.normalize(s_sums, dim=1), dim=1)

    with torch.no_grad():
        v1_emb, v1_y, v1_a, v1_b, v1_cv = v1_pack
        v2_emb, v2_y, v2_a, v2_b, v2_cv = v2_pack
        z1 = adapter(v1_emb)
        z2 = adapter(v2_emb)
        e1, cv1 = eer_and_cv_frr(z1, v1_y, v1_a, v1_b, v1_cv)
        e2, cv2 = eer_and_cv_frr(z2, v2_y, v2_a, v2_b, v2_cv)
        z_tr_sub = adapter(X_tr[:4096])
        ic = float((z_tr_sub * mu_ema[Y_tr[:4096]]).sum(dim=1).median().item())
        return {
            "suite": suite,
            "arm": name,
            "mode": mode,
            "w_syn": w_syn,
            "vox1o_eer": round(e1, 3),
            "vox1o_cv_frr": round(cv1, 3),
            "vox2_eer": round(e2, 3),
            "vox2_cv_frr": round(cv2, 3),
            "vox1o_erank": round(erank_torch(z1), 2),
            "intra_cos": round(ic, 4),
        }


def _save(out_path: Path | None, payload: dict) -> None:
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--mlp-noise", type=float, default=0.35)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Track B Breakthrough Pareto on device={device}", flush=True)
    t0 = time.time()
    d = np.load(args.bundle)

    X_tr = F.normalize(torch.from_numpy(d["train_emb"].astype(np.float32)).to(device), dim=1)
    Y_tr = torch.from_numpy(d["train_labels"].astype(np.int64)).to(device)
    S_tr = torch.from_numpy(d["train_sess"].astype(np.int64)).to(device)
    W_init = F.normalize(torch.from_numpy(d["W_init"].astype(np.float32)).to(device), dim=1)
    N_spk, D = W_init.shape
    N_sess = int(S_tr.max().item()) + 1

    # Speaker & session initial unit means
    sums = torch.zeros(N_spk, D, device=device)
    sums.index_add_(0, Y_tr, X_tr)
    mu_init = F.normalize(sums, dim=1)

    s_sums = torch.zeros(N_sess, D, device=device)
    s_sums.index_add_(0, S_tr, X_tr)
    sess_init = F.normalize(s_sums, dim=1)
    sess_to_spk = torch.zeros(N_sess, dtype=torch.long, device=device)
    sess_to_spk[S_tr] = Y_tr

    mu_bar, U_sess = fit_session_subspace(mu_init, sess_init, sess_to_spk, rank=48)
    W_virt_pool = sample_active_tempered_bank(W_init, 2000, cutoff=0.99, alpha=0.7, seed=42)

    v1_pack = (
        F.normalize(torch.from_numpy(d["vox1o_emb"].astype(np.float32)).to(device), dim=1),
        d["vox1o_y"],
        torch.from_numpy(d["vox1o_a"].astype(np.int64)).to(device),
        torch.from_numpy(d["vox1o_b"].astype(np.int64)).to(device),
        d["vox1o_cv"],
    )
    v2_pack = (
        F.normalize(torch.from_numpy(d["vox2_emb"].astype(np.float32)).to(device), dim=1),
        d["vox2_y"],
        torch.from_numpy(d["vox2_a"].astype(np.int64)).to(device),
        torch.from_numpy(d["vox2_b"].astype(np.int64)).to(device),
        d["vox2_cv"],
    )

    e1_0, cv1_0 = eer_and_cv_frr(*v1_pack)
    e2_0, cv2_0 = eer_and_cv_frr(*v2_pack)
    print(f"Suite 1 (Linear) Step-0: Vox1-O={e1_0:.3f}% | Blind Vox2-92={e2_0:.3f}%", flush=True)

    suite1_arms = [
        ("Base", "base", 0.0),
        ("CenterLoss (w=0.80)", "center", 0.80),
        ("CenterLoss (w=1.80)", "center", 1.80),
        ("CenterLoss-SessDir (w=0.80)", "center_sess_dir", 0.80),
        ("CenterLoss-SessDir (w=1.80)", "center_sess_dir", 1.80),
        ("Aniso-SessDir GeoVirt (w=0.58)", "aniso_sess_dir", 0.58),
        ("Aniso-SessDir GeoVirt (w=1.80)", "aniso_sess_dir", 1.80),
        ("Aniso-SessSubspace (r=48,w=0.58)", "aniso_sess_subspace", 0.58),
        ("Aniso-SessSubspace (r=48,w=1.80)", "aniso_sess_subspace", 1.80),
        ("Hard-Boundary GeoVirt (w=0.30)", "hard_boundary", 0.30),
        ("Hard-Boundary GeoVirt (w=0.58)", "hard_boundary", 0.58),
        ("Hard-Boundary GeoVirt (w=1.20)", "hard_boundary", 1.20),
        ("Combo Aniso+Hard (w=0.58)", "combo_aniso_hard", 0.58),
        ("Combo Aniso+Hard (w=1.80)", "combo_aniso_hard", 1.80),
    ]

    payload: dict = {"suite1_step0": {"vox1o_eer": round(e1_0, 3), "vox2_eer": round(e2_0, 3)}, "suite1": [], "suite2": []}
    print(f"\n=== SUITE 1: Linear Adapter (exact 3.11) ===")
    print(f"{'Arm':<34} | {'V1O EER':<8} | {'V1O CV':<7} | {'V2-92 EER':<9} | {'V2 CV':<7} | {'erank':<6} | {'intra_cos'}")
    for name, mode, ws in suite1_arms:
        r = run_arm(
            "linear", name, mode, ws, X_tr, Y_tr, S_tr, sess_to_spk,
            W_init, mu_init, sess_init, W_virt_pool, mu_bar, U_sess, v1_pack, v2_pack,
            arch="linear", epochs=args.epochs, lr=5e-4, lambda_anchor=1e-2,
        )
        payload["suite1"].append(r)
        print(
            f"{r['arm']:<34} | {r['vox1o_eer']:7.3f}% | {r['vox1o_cv_frr']:6.3f}% | "
            f"{r['vox2_eer']:8.3f}% | {r['vox2_cv_frr']:6.3f}% | {r['vox1o_erank']:6.2f} | {r['intra_cos']:.4f}",
            flush=True,
        )
        _save(args.out, payload)

    # Suite 2: Under-converged nonlinearly warped base + 2-layer Residual MLP
    # Applies a fixed smooth nonlinear warp (invertible by MLP, not by linear LDA) + small noise
    g_n = torch.Generator(device=device).manual_seed(1234)
    Q_warp, _ = torch.linalg.qr(torch.randn((D, D), device=device, generator=g_n))

    def corrupt(x: torch.Tensor) -> torch.Tensor:
        nl = 0.45 * torch.tanh(2.5 * (x @ Q_warp))
        noise = 0.12 * torch.randn(x.shape, device=device, generator=g_n)
        return F.normalize(x + nl + noise, dim=1)

    X_tr_n = corrupt(X_tr)
    v1_pack_n = (corrupt(v1_pack[0]), *v1_pack[1:])
    v2_pack_n = (corrupt(v2_pack[0]), *v2_pack[1:])
    sums_n = torch.zeros(N_spk, D, device=device)
    sums_n.index_add_(0, Y_tr, X_tr_n)
    mu_init_n = F.normalize(sums_n, dim=1)
    s_sums_n = torch.zeros(N_sess, D, device=device)
    s_sums_n.index_add_(0, S_tr, X_tr_n)
    sess_init_n = F.normalize(s_sums_n, dim=1)
    mu_bar_n, U_sess_n = fit_session_subspace(mu_init_n, sess_init_n, sess_to_spk, rank=48)

    e1_n0, _ = eer_and_cv_frr(*v1_pack_n)
    e2_n0, _ = eer_and_cv_frr(*v2_pack_n)
    payload["suite2_step0"] = {"vox1o_eer": round(e1_n0, 3), "vox2_eer": round(e2_n0, 3), "noise": args.mlp_noise}
    print(f"\n=== SUITE 2: 2-Layer Residual MLP on Under-Converged Base (Step-0 V1O={e1_n0:.3f}%, V2={e2_n0:.3f}%) ===", flush=True)
    print(f"{'Arm':<34} | {'V1O EER':<8} | {'V1O CV':<7} | {'V2-92 EER':<9} | {'V2 CV':<7} | {'erank':<6} | {'intra_cos'}")
    suite2_arms = [
        ("MLP Base", "base", 0.0),
        ("MLP CenterLoss (w=0.40)", "center", 0.40),
        ("MLP CenterLoss (w=1.20)", "center", 1.20),
        ("MLP CenterLoss (w=2.40)", "center", 2.40),
        ("MLP Coupled GeoVirt (w=0.58)", "coupled_full", 0.58),
        ("MLP Decoupled GeoVirt (w=0.58)", "decoupled_full", 0.58),
        ("MLP Aniso-SessDir (w=1.20)", "aniso_sess_dir", 1.20),
        ("MLP Aniso-SessSubspace (w=1.20)", "aniso_sess_subspace", 1.20),
        ("MLP Hard-Boundary (w=0.58)", "hard_boundary", 0.58),
        ("MLP Combo Aniso+Hard (w=1.20)", "combo_aniso_hard", 1.20),
    ]
    for name, mode, ws in suite2_arms:
        r = run_arm(
            "mlp_underconv", name, mode, ws, X_tr_n, Y_tr, S_tr, sess_to_spk,
            mu_init_n.clone(), mu_init_n, sess_init_n, W_virt_pool, mu_bar_n, U_sess_n, v1_pack_n, v2_pack_n,
            arch="mlp", epochs=args.epochs, lr=1e-3, lambda_anchor=1e-3,
        )
        payload["suite2"].append(r)
        print(
            f"{r['arm']:<34} | {r['vox1o_eer']:7.3f}% | {r['vox1o_cv_frr']:6.3f}% | "
            f"{r['vox2_eer']:8.3f}% | {r['vox2_cv_frr']:6.3f}% | {r['vox1o_erank']:6.2f} | {r['intra_cos']:.4f}",
            flush=True,
        )
        _save(args.out, payload)

    payload["elapsed_s"] = round(time.time() - t0, 1)
    _save(args.out, payload)
    print(f"\nDONE Elapsed: {payload['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
