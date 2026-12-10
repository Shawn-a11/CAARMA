"""Layer-2 Synthetic Speaker Multi-Session Cluster Flow (Riemannian Tangent Flow Matching).

Upgrades static single-point virtual speakers (B3_decoupled) into realistic *multi-video*
synthetic speaker clusters that match real speakers on two axes simultaneously:

1. Layer 1 (Identity Manifold Fidelity): Sample novel virtual speaker identities ``w_c`` in
   ``S^{D-1}`` via Active-Spectrum Tempered Subspace-32 placement (zero copying, zero null-space
   leakage, Goldilocks LOO annulus + mutual crowding guard).
2. Layer 2 (Multi-Video Cross-Session Cluster Realism): On real training utterances with exact
   ``(speaker_id, video_id)`` labels, compute per-video unit centroids ``u_{y,v}`` and per-speaker
   centroids ``u_y``, extract exact Riemannian cross-video session tangents
   ``tau_sess = log_{u_y}(u_{y,v}) in T_{u_y} S^{D-1}``, and fit a lightweight Conditional
   OT-Flow Matching (Rectified Flow) MLP ``v_phi(z_t, t, u_y)`` with exact tangent projection.

During training, each virtual speaker ``w_c`` spawns ``sessions_per_class`` distinct synthetic
videos ``w_{c,m} = exp_{w_c}(alpha_sess * tau_tilde_{c,m})`` via fast K=8 Heun ODE integration,
then receives live gradient-carrying intra-speaker utterance variation via exact Riemannian
parallel transport ``PT_{w_{y_i} -> w_{c,m}}(beta_utt * log_{w_{y_i}}(x_i))``.

All generative state lives outside ``opt_main`` and is broadcast identically across DDP ranks
via ``state_tensors()``, preserving 100% of B0's AdamW state on ``before_ep16.ckpt`` branch resume.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F

from caarma.components.base import SyntheticBatch, SyntheticGenerator
from caarma.components.identity_diffusion import chunked_max_cos, fit_subspace, subspace_decode
from caarma.components.session_shift_diffusion import _CondFlowMLP, _rbf_mmd2
from caarma.registry import ConfigError, register


def sphere_log_map(base: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Exact Riemannian logarithmic map log_base(target) on S^{D-1}."""
    base_u = F.normalize(base, dim=-1)
    target_u = F.normalize(target, dim=-1)
    cos = (base_u * target_u).sum(dim=-1, keepdim=True).clamp(-1.0 + eps, 1.0 - eps)
    theta = torch.acos(cos)
    proj = target_u - cos * base_u
    proj_norm = proj.norm(dim=-1, keepdim=True).clamp(min=eps)
    return (theta / proj_norm) * proj


def sphere_exp_map(base: torch.Tensor, tangent: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Exact Riemannian exponential map exp_base(tangent) on S^{D-1}."""
    base_u = F.normalize(base, dim=-1)
    # Enforce exact tangency
    v = tangent - (tangent * base_u).sum(dim=-1, keepdim=True) * base_u
    norm = v.norm(dim=-1, keepdim=True)
    safe_norm = norm.clamp(min=eps)
    moved = torch.cos(norm) * base_u + torch.sin(norm) * (v / safe_norm)
    return F.normalize(torch.where(norm > eps, moved, base_u), dim=-1)


def sphere_parallel_transport(src: torch.Tensor, dst: torch.Tensor, vec: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Exact isometric Riemannian parallel transport PT_{src -> dst}(vec) along the geodesic on S^{D-1}."""
    a = F.normalize(src, dim=-1)
    b = F.normalize(dst, dim=-1)
    # Project vec into T_a S^{D-1}
    v = vec - (vec * a).sum(dim=-1, keepdim=True) * a
    ab = (a * b).sum(dim=-1, keepdim=True)
    denom = (1.0 + ab).clamp(min=eps)
    vb = (v * b).sum(dim=-1, keepdim=True)
    transported = v - (vb / denom) * (a + b)
    # Antipodal fallback: negate if a ~ -b
    return torch.where(ab > -1.0 + 1e-4, transported, -v)


@dataclass(frozen=True)
class SyntheticClusterFlowParams:
    fit_epoch: int = 16
    refit_every_epochs: int = 5
    bank_size: int = 2000
    max_draws: int = 25
    classes_per_batch: int = 25
    neg_classes_per_batch: int = 0
    sessions_per_class: int = 2
    subspace_dim: int = 32
    subspace_residual: Literal["isotropic", "anisotropic"] = "anisotropic"
    active_var_cutoff: float = 0.99
    spectrum_alpha: float = 0.7
    nearest_band: tuple[float, float] = (0.05, 0.95)
    mutual_crowding: Literal["real_high", "none"] = "real_high"
    session_mode: Literal["cfm", "gaussian", "real_bank"] = "cfm"
    hidden: int = 384
    cfm_steps: int = 1200
    cfm_batch: int = 1024
    cfm_lr: float = 1.0e-3
    sample_steps: int = 8
    session_scale: float = 1.0
    within_scale: float = 0.7
    max_angle_rad: float = 1.25
    borrow_gradient: bool = True
    min_videos_per_speaker: int = 2
    real_bank_size: int = 4096
    seed: int = 42

    def check(self) -> None:
        where = "generator/synthetic_cluster_flow: "
        if self.fit_epoch < 0 or self.refit_every_epochs < 0:
            raise ConfigError(where + "fit_epoch and refit_every_epochs must be >= 0")
        if self.bank_size < 4 or self.max_draws < 1 or self.classes_per_batch < 2 or self.sessions_per_class < 1:
            raise ConfigError(where + "invalid bank/batch/session sizes")
        if self.neg_classes_per_batch < 0 or self.subspace_dim < 1:
            raise ConfigError(where + "neg_classes_per_batch >= 0 and subspace_dim >= 1")
        if not 0.0 < self.active_var_cutoff <= 1.0 or not 0.0 < self.spectrum_alpha <= 2.0:
            raise ConfigError(where + "invalid active_var_cutoff or spectrum_alpha")
        if not 0.0 <= self.nearest_band[0] < self.nearest_band[1] <= 1.0:
            raise ConfigError(where + "nearest_band must satisfy 0 <= low < high <= 1")
        if self.session_mode not in ("cfm", "gaussian", "real_bank"):
            raise ConfigError(where + "session_mode must be cfm, gaussian, or real_bank")
        if self.hidden < 16 or self.cfm_steps < 1 or self.cfm_batch < 4 or self.cfm_lr <= 0:
            raise ConfigError(where + "invalid CFM hyperparameters")
        if self.sample_steps < 1 or self.session_scale < 0 or self.within_scale < 0 or self.max_angle_rad <= 0:
            raise ConfigError(where + "invalid sampling scales")
        if self.min_videos_per_speaker < 2 or self.real_bank_size < 16:
            raise ConfigError(where + "min_videos_per_speaker >= 2 and real_bank_size >= 16")


@register("generator", "synthetic_cluster_flow")
class SyntheticClusterFlow(SyntheticGenerator):
    """Layer-2 multi-session synthetic speaker generator on S^{D-1} via Conditional Tangent Flow Matching."""

    Params = SyntheticClusterFlowParams
    needs_shared_softmax = True
    needs_video_ids = True
    pre_pooling = False

    def __init__(self, params: SyntheticClusterFlowParams, embedding_dim: int = 192, num_speakers: int = 0, **_):
        super().__init__()
        self.p = params
        self.dim = int(embedding_dim)
        self.num_speakers = int(num_speakers)
        self.fit_epoch = int(params.fit_epoch)
        self._effective_subspace_dim = min(params.subspace_dim, max(1, self.dim - 1))
        if num_speakers >= 8:
            self._effective_subspace_dim = min(self._effective_subspace_dim, max(1, int(num_speakers) // 4))
        self._current_epoch = 0
        self._cached: SyntheticBatch | None = None
        self._batch_seed = int(params.seed)
        self._runtime: dict[str, object] = {
            "fitted": False,
            "state": None,
            "cfm": None,
            "device": None,
        }
        self._last_metrics: dict[str, float] = {}
        self._epoch_metrics_sum: dict[str, float] = {}
        self._epoch_metrics_count = 0

    def should_fit_at_epoch(self, epoch: int) -> bool:
        if epoch < self.fit_epoch:
            return False
        if epoch == self.fit_epoch:
            return True
        if self.p.refit_every_epochs > 0 and (epoch - self.fit_epoch) % self.p.refit_every_epochs == 0:
            return True
        return False

    def on_epoch_start(self, epoch: int, classifier_weights: torch.Tensor) -> None:
        self._current_epoch = int(epoch)
        self._epoch_metrics_sum = {}
        self._epoch_metrics_count = 0

    def begin_batch(self, epoch: int, batch_idx: int, rank: int, batch=None) -> None:
        self._current_epoch = int(epoch)
        self._cached = None
        self._batch_seed = int(self.p.seed + epoch * 100_003 + batch_idx * 997 + rank * 7919)

    def _sample_identity_bank(self, real_dirs: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, dict]:
        """Layer 1: Active-Spectrum Tempered Subspace-k virtual speaker placement with Goldilocks annulus."""
        real_u = F.normalize(real_dirs.detach().float().to(device), dim=1)
        n_real, dim = real_u.shape
        k = min(self._effective_subspace_dim, max(1, min(dim - 1, n_real - 1)))
        sub = fit_subspace(
            real_u,
            subspace_dim=k,
            active_var_cutoff=self.p.active_var_cutoff,
            spectrum_alpha=self.p.spectrum_alpha,
        )

        # LOO Goldilocks annulus on real training speakers
        sim_rr = real_u @ real_u.t()
        sim_rr.fill_diagonal_(-2.0)
        real_nn = sim_rr.max(dim=1).values
        q_low = float(torch.quantile(real_nn, self.p.nearest_band[0]).item())
        q_high = float(torch.quantile(real_nn, self.p.nearest_band[1]).item())

        g = torch.Generator(device=device).manual_seed(self.p.seed + 503 + self._current_epoch * 17)
        target = int(self.p.bank_size)
        kept: list[torch.Tensor] = []
        total_drawn = 0
        total_in_band = 0
        kept_cat: torch.Tensor | None = None

        for _ in range(int(self.p.max_draws)):
            need = target - sum(len(x) for x in kept)
            if need <= 0:
                break
            draw_n = max(need * 2, min(target, 2048))
            z_k = torch.randn((draw_n, k), device=device, generator=g)
            cand = subspace_decode(z_k, sub, g, residual_mode=self.p.subspace_residual)
            total_drawn += draw_n
            nn_real = chunked_max_cos(cand, real_u)
            in_band = (nn_real >= q_low) & (nn_real <= q_high)
            cand = cand[in_band]
            total_in_band += len(cand)
            if len(cand) == 0:
                continue
            if self.p.mutual_crowding == "real_high":
                if kept_cat is not None and len(kept_cat) > 0:
                    cand = cand[chunked_max_cos(cand, kept_cat) <= q_high]
                # Greedy mutual de-crowding within new batch
                if len(cand) > 0:
                    accepted_local = []
                    for row in cand:
                        if not accepted_local:
                            accepted_local.append(row)
                        else:
                            prev = torch.stack(accepted_local, dim=0)
                            if float((prev @ row).max().item()) <= q_high:
                                accepted_local.append(row)
                        if sum(len(x) for x in kept) + len(accepted_local) >= target:
                            break
                    if accepted_local:
                        block = torch.stack(accepted_local, dim=0)
                        kept.append(block)
                        kept_cat = block if kept_cat is None else torch.cat([kept_cat, block], dim=0)
            else:
                take = cand[:need]
                kept.append(take)
                kept_cat = take if kept_cat is None else torch.cat([kept_cat, take], dim=0)

        if kept_cat is None or len(kept_cat) == 0:
            # Fallback if tiny synthetic test set has degenerate LOO quantiles
            z_k = torch.randn((target, k), device=device, generator=g)
            bank = subspace_decode(z_k, sub, g, residual_mode=self.p.subspace_residual)
        elif len(kept_cat) < target:
            pad_idx = torch.randint(0, len(kept_cat), (target - len(kept_cat),), device=device, generator=g)
            bank = torch.cat([kept_cat, kept_cat[pad_idx]], dim=0)
        else:
            bank = kept_cat[:target]

        bank_nn = chunked_max_cos(bank, real_u)
        info = {
            "identity_bank_size": int(len(bank)),
            "identity_bank_unique": int(0 if kept_cat is None else min(len(kept_cat), target)),
            "identity_accept_rate": round(total_in_band / max(total_drawn, 1), 4),
            "identity_1nn_med": round(float(bank_nn.median().item()), 4),
            "real_1nn_q05": round(q_low, 4),
            "real_1nn_q95": round(q_high, 4),
            "subspace_active_rank": int(sub["active_rank"].item()),
        }
        return bank.detach(), info

    def _extract_session_tangents(
        self, units: torch.Tensor, labels: torch.Tensor, video_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, dict]:
        """Extract exact per-video cross-session tangent vectors tau_sess = log_{u_y}(u_{y,v})."""
        u_cpu = F.normalize(units.detach().float().cpu(), dim=1)
        y_cpu = labels.detach().long().cpu()
        v_cpu = video_ids.detach().long().cpu()

        by_spk_vid: dict[tuple[int, int], list[int]] = {}
        for idx in range(len(y_cpu)):
            by_spk_vid.setdefault((int(y_cpu[idx].item()), int(v_cpu[idx].item())), []).append(idx)

        spk_to_vid_means: dict[int, list[torch.Tensor]] = {}
        within_cos_sum = 0.0
        within_count = 0
        for (spk, _vid), indices in by_spk_vid.items():
            utts = u_cpu[indices]
            v_mean = F.normalize(utts.mean(dim=0, keepdim=True), dim=1).squeeze(0)
            spk_to_vid_means.setdefault(spk, []).append(v_mean)
            if len(indices) > 1:
                within_cos_sum += float((utts @ v_mean).sum().item())
                within_count += len(indices)

        bases: list[torch.Tensor] = []
        tangents: list[torch.Tensor] = []
        xvid_cos_vals: list[float] = []
        multi_vid_spk = 0
        total_vids = 0

        for _spk, vid_list in sorted(spk_to_vid_means.items()):
            k = len(vid_list)
            total_vids += k
            if k < self.p.min_videos_per_speaker:
                continue
            multi_vid_spk += 1
            v_stack = torch.stack(vid_list, dim=0)  # (K, D)
            spk_center = F.normalize(v_stack.mean(dim=0, keepdim=True), dim=1)  # (1, D)
            spk_rep = spk_center.expand(k, -1)
            tau = sphere_log_map(spk_rep, v_stack)
            bases.append(spk_rep)
            tangents.append(tau)
            # Pairwise cross-video cosines within speaker
            pw = v_stack @ v_stack.t()
            tri = pw[torch.triu(torch.ones(k, k, dtype=torch.bool), diagonal=1)]
            if len(tri) > 0:
                xvid_cos_vals.append(float(tri.mean().item()))

        if not tangents:
            raise RuntimeError("synthetic_cluster_flow: no speakers with >= 2 distinct videos found")

        base_t = torch.cat(bases, dim=0)
        tau_t = torch.cat(tangents, dim=0)
        angles_deg = tau_t.norm(dim=1) * (180.0 / math.pi)
        stats = {
            "num_videos": int(total_vids),
            "multi_video_speakers": int(multi_vid_spk),
            "num_session_tangents": int(len(tau_t)),
            "real_within_vid_cos_mean": round(within_cos_sum / max(within_count, 1), 4),
            "real_xvid_pairwise_cos_mean": round(sum(xvid_cos_vals) / max(len(xvid_cos_vals), 1), 4),
            "real_session_angle_deg_mean": round(float(angles_deg.mean().item()), 2),
            "real_session_angle_deg_std": round(float(angles_deg.std().item()), 2),
        }
        return base_t, tau_t, stats

    def _integrate_tangent_cfm(
        self, mlp: _CondFlowMLP, base_u: torch.Tensor, tau_std: torch.Tensor, device: torch.device
    ) -> torch.Tensor:
        """2nd-order Heun ODE sampler with exact tangent-space projection Pi_{T_base}(z)."""
        bsz, dim = base_u.shape
        cond = base_u * math.sqrt(float(dim))
        # Initialize noise directly in T_{base} S^{D-1}
        z = torch.randn((bsz, dim), device=device, dtype=torch.float32)
        z = z - (z * base_u).sum(dim=-1, keepdim=True) * base_u
        steps = int(self.p.sample_steps)
        dt = 1.0 / float(steps)
        for step in range(steps):
            t0 = torch.full((bsz,), step * dt, device=device, dtype=torch.float32)
            v0 = mlp(z, t0, cond)
            v0 = v0 - (v0 * base_u).sum(dim=-1, keepdim=True) * base_u
            z_e = z + dt * v0
            if step + 1 < steps:
                t1 = torch.full((bsz,), (step + 1) * dt, device=device, dtype=torch.float32)
                v1 = mlp(z_e, t1, cond)
                v1 = v1 - (v1 * base_u).sum(dim=-1, keepdim=True) * base_u
                z = z + 0.5 * dt * (v0 + v1)
            else:
                z = z_e
        tau = z * tau_std.unsqueeze(0)
        # Re-enforce exact tangency + safe geodesic radius cap
        tau = tau - (tau * base_u).sum(dim=-1, keepdim=True) * base_u
        rad = tau.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        tau = tau * torch.clamp(float(self.p.max_angle_rad) / rad, max=1.0)
        return tau

    def fit_clusters(
        self,
        units: torch.Tensor,
        labels: torch.Tensor,
        video_ids: torch.Tensor,
        directions: torch.Tensor,
    ) -> tuple[dict[str, torch.Tensor], dict]:
        """Fit Layer-1 virtual speaker identity bank + Layer-2 cross-video tangent flow on rank 0."""
        device = units.device
        self.dim = int(units.shape[1])

        bank, id_record = self._sample_identity_bank(directions, device)
        base_all, tau_all, sess_record = self._extract_session_tangents(units, labels, video_ids)

        gen = torch.Generator().manual_seed(self.p.seed + 29 + self._current_epoch * 41)
        n_total = len(tau_all)
        perm = torch.randperm(n_total, generator=gen)
        n_val = max(min(1024, n_total // 10), 1)
        val_idx, tr_idx = perm[:n_val], perm[n_val:]
        if len(tr_idx) < 4:
            tr_idx = perm

        base_tr = base_all[tr_idx].to(device)
        tau_tr = tau_all[tr_idx].to(device)
        base_val = base_all[val_idx].to(device)
        tau_val = tau_all[val_idx].to(device)

        tau_std = tau_tr.std(dim=0).clamp(min=1e-4)
        state: dict[str, torch.Tensor] = {
            "bank": bank.detach().cpu(),
            "tau_std": tau_std.detach().cpu(),
        }
        record = {**id_record, **sess_record, "session_mode": self.p.session_mode}

        if self.p.session_mode == "cfm":
            with torch.random.fork_rng(devices=[device.index] if device.type == "cuda" else []):
                torch.manual_seed(self.p.seed + 307 + self._current_epoch)
                mlp = _CondFlowMLP(dim=self.dim, hidden=self.p.hidden).to(device)
                opt = torch.optim.AdamW(mlp.parameters(), lr=self.p.cfm_lr, weight_decay=1e-4)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(self.p.cfm_steps, 1))
                cond_tr = base_tr * math.sqrt(float(self.dim))
                tau_tr_norm = tau_tr / tau_std.unsqueeze(0)
                n_tr = len(tau_tr_norm)
                bsz = min(self.p.cfm_batch, n_tr)
                loss_start = None
                loss_end = 0.0
                for step in range(self.p.cfm_steps):
                    idx = torch.randint(0, n_tr, (bsz,), device=device)
                    b_u = base_tr[idx]
                    c_b = cond_tr[idx]
                    d_b = tau_tr_norm[idx]
                    eps = torch.randn_like(d_b)
                    eps = eps - (eps * b_u).sum(dim=-1, keepdim=True) * b_u
                    t = torch.rand(bsz, device=device)
                    z_t = (1.0 - t.unsqueeze(-1)) * eps + t.unsqueeze(-1) * d_b
                    target_v = d_b - eps
                    pred_v = mlp(z_t, t, c_b)
                    pred_v = pred_v - (pred_v * b_u).sum(dim=-1, keepdim=True) * b_u
                    loss = F.mse_loss(pred_v, target_v)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(mlp.parameters(), 2.0)
                    opt.step()
                    sched.step()
                    if step == 0:
                        loss_start = float(loss.item())
                    if step >= self.p.cfm_steps - 20:
                        loss_end += float(loss.item()) / min(20, self.p.cfm_steps)
                mlp.eval()
                for k, v in mlp.state_dict().items():
                    state[f"cfm.{k}"] = v.detach().cpu()

                with torch.no_grad():
                    gen_tau_val = self._integrate_tangent_cfm(mlp, base_val, tau_std, device)
                record["cfm_loss_start"] = round(float(loss_start or 0.0), 5)
                record["cfm_loss_end"] = round(float(loss_end), 5)
                record["syn_session_angle_deg_mean"] = round(
                    float((gen_tau_val.norm(dim=1) * (180.0 / math.pi)).mean().item()), 2
                )
                record["val_session_mmd2"] = round(_rbf_mmd2(gen_tau_val, tau_val), 6)

        elif self.p.session_mode == "gaussian":
            cov = (tau_tr.t() @ tau_tr) / max(len(tau_tr) - 1, 1)
            chol = torch.linalg.cholesky(cov + 1e-4 * torch.eye(self.dim, device=device, dtype=cov.dtype))
            state["cov_chol"] = chol.detach().cpu()
            with torch.no_grad():
                raw = torch.randn((len(tau_val), self.dim), device=device) @ chol.t()
                gen_tau_val = raw - (raw * base_val).sum(dim=-1, keepdim=True) * base_val
            record["syn_session_angle_deg_mean"] = round(
                float((gen_tau_val.norm(dim=1) * (180.0 / math.pi)).mean().item()), 2
            )
            record["val_session_mmd2"] = round(_rbf_mmd2(gen_tau_val, tau_val), 6)

        else:  # real_bank
            bank_n = min(self.p.real_bank_size, len(tau_tr))
            b_idx = torch.randperm(len(tau_tr), device=device)[:bank_n]
            t_bank = tau_tr[b_idx]
            if bank_n < self.p.real_bank_size:
                pad = torch.randint(0, bank_n, (self.p.real_bank_size - bank_n,), device=device)
                t_bank = torch.cat([t_bank, t_bank[pad]], dim=0)
            state["real_tau_bank"] = t_bank.detach().cpu()
            record["syn_session_angle_deg_mean"] = round(
                float((t_bank.norm(dim=1) * (180.0 / math.pi)).mean().item()), 2
            )
            record["val_session_mmd2"] = round(_rbf_mmd2(t_bank[: len(tau_val)], tau_val), 6)

        return state, record

    def empty_state(self, dim: int, num_speakers: int, device: torch.device) -> dict[str, torch.Tensor]:
        d = int(dim)
        state: dict[str, torch.Tensor] = {
            "bank": torch.empty((self.p.bank_size, d), device=device, dtype=torch.float32),
            "tau_std": torch.empty(d, device=device, dtype=torch.float32),
        }
        if self.p.session_mode == "cfm":
            mlp = _CondFlowMLP(dim=d, hidden=self.p.hidden).to(device)
            for k, v in mlp.state_dict().items():
                state[f"cfm.{k}"] = torch.empty_like(v, device=device)
        elif self.p.session_mode == "gaussian":
            state["cov_chol"] = torch.empty((d, d), device=device, dtype=torch.float32)
        else:
            state["real_tau_bank"] = torch.empty((self.p.real_bank_size, d), device=device, dtype=torch.float32)
        return state

    def load_state(self, state: dict[str, torch.Tensor]) -> None:
        cloned = {k: v.detach().clone().float() for k, v in state.items()}
        self.dim = int(cloned["tau_std"].shape[0])
        self._runtime["state"] = cloned
        self._runtime["device"] = cloned["tau_std"].device
        if self.p.session_mode == "cfm":
            mlp = _CondFlowMLP(dim=self.dim, hidden=self.p.hidden).to(cloned["tau_std"].device)
            sd = {k[len("cfm."):]: v for k, v in cloned.items() if k.startswith("cfm.")}
            mlp.load_state_dict(sd, strict=True)
            mlp.eval()
            for p in mlp.parameters():
                p.requires_grad_(False)
            self._runtime["cfm"] = mlp
        else:
            self._runtime["cfm"] = None
        self._runtime["fitted"] = True

    def state_tensors(self) -> dict[str, torch.Tensor] | None:
        return self._runtime["state"] if self._runtime["fitted"] else None  # type: ignore[return-value]

    def checkpoint_state(self) -> dict | None:
        st = self.state_tensors()
        if st is None:
            return None
        return {"dim": self.dim, "tensors": {k: v.detach().cpu() for k, v in st.items()}}

    def restore_checkpoint_state(self, state: dict | None, device: torch.device) -> None:
        if state is None:
            return
        self.dim = int(state.get("dim", self.dim))
        self.load_state({k: v.to(device) for k, v in state["tensors"].items()})

    def _ensure_device(self, device: torch.device) -> dict[str, torch.Tensor]:
        st: dict[str, torch.Tensor] = self._runtime["state"]  # type: ignore[assignment]
        if self._runtime["device"] != device:
            st = {k: v.to(device) for k, v in st.items()}
            self._runtime["state"] = st
            self._runtime["device"] = device
            if self._runtime["cfm"] is not None:
                self._runtime["cfm"].to(device)  # type: ignore[union-attr]
        return st

    def _sample_session_tangents(self, virtual_centers: torch.Tensor, device: torch.device) -> torch.Tensor:
        """Sample tangent cross-video shifts tau_sess in T_{w_c} S^{D-1} for each virtual center."""
        st = self._ensure_device(device)
        n = len(virtual_centers)
        if self.p.session_scale <= 0.0:
            return torch.zeros_like(virtual_centers)
        with torch.no_grad():
            if self.p.session_mode == "cfm":
                mlp: _CondFlowMLP = self._runtime["cfm"]  # type: ignore[assignment]
                tau = self._integrate_tangent_cfm(mlp, virtual_centers, st["tau_std"], device)
            elif self.p.session_mode == "gaussian":
                raw = torch.randn((n, self.dim), device=device, dtype=torch.float32) @ st["cov_chol"].t()
                tau = raw - (raw * virtual_centers).sum(dim=-1, keepdim=True) * virtual_centers
            else:
                bank = st["real_tau_bank"]
                idx = torch.randint(0, len(bank), (n,), device=device)
                raw = bank[idx]
                tau = raw - (raw * virtual_centers).sum(dim=-1, keepdim=True) * virtual_centers
            return tau * float(self.p.session_scale)

    def generate(
        self, embeddings: torch.Tensor, labels: torch.Tensor, classifier_weights: torch.Tensor
    ) -> SyntheticBatch | None:
        if self._current_epoch < self.fit_epoch or not self._runtime["fitted"]:
            return None
        if self._cached is not None:
            return self._cached

        device = embeddings.device
        st = self._ensure_device(device)
        bank = st["bank"]  # (K, D) unit virtual speaker centers
        k_bank = len(bank)
        n_pos = min(int(self.p.classes_per_batch), k_bank)
        n_neg = min(int(self.p.neg_classes_per_batch), max(0, k_bank - n_pos))
        m_sess = int(self.p.sessions_per_class)
        total_syn = n_pos * m_sess

        g = torch.Generator(device=device).manual_seed(self._batch_seed)
        chosen = torch.randperm(k_bank, device=device, generator=g)[: n_pos + n_neg]
        active_w = bank[chosen]  # (n_pos + n_neg, D)
        pos_w = active_w[:n_pos]  # (n_pos, D)

        # Step 1: Sample M distinct synthetic cross-video centers per virtual speaker via Tangent Flow
        w_rep = pos_w.repeat_interleave(m_sess, dim=0)  # (total_syn, D)
        syn_labels = torch.arange(n_pos, device=device, dtype=torch.long).repeat_interleave(m_sess)
        tau_sess = self._sample_session_tangents(w_rep, device)
        session_centers = sphere_exp_map(w_rep, tau_sess)  # (total_syn, D)

        # Step 2: Borrow real utterance intra-speaker tangent variation & parallel-transport onto session_centers
        real_x = embeddings.float() if self.p.borrow_gradient else embeddings.detach().float()
        real_w_all = F.normalize(classifier_weights.detach().float().t(), dim=1)  # (N_spk, D)
        src_idx = torch.randint(0, len(real_x), (total_syn,), device=device, generator=g)
        src_x = F.normalize(real_x[src_idx], dim=1)
        src_w = real_w_all[labels[src_idx]]
        tau_utt = sphere_log_map(src_w, src_x) * float(self.p.within_scale)
        tau_utt_t = sphere_parallel_transport(src_w, session_centers, tau_utt)

        syn_unit = sphere_exp_map(session_centers, tau_utt_t)
        # Preserve typical embedding norm for AM-Softmax compatibility
        mean_norm = embeddings.detach().float().norm(dim=1).mean().clamp(min=1e-4)
        syn_emb = (syn_unit * mean_norm).to(dtype=embeddings.dtype)

        with torch.no_grad():
            syn_center_cos = float((syn_unit * w_rep).sum(dim=1).mean().item())
            sess_angle_deg = float((tau_sess.norm(dim=1) * (180.0 / math.pi)).mean().item())
            self._last_metrics = {
                "syn_center_cos": syn_center_cos,
                "syn_sess_angle_deg": sess_angle_deg,
            }
            for k, v in self._last_metrics.items():
                self._epoch_metrics_sum[k] = self._epoch_metrics_sum.get(k, 0.0) + v
            self._epoch_metrics_count += 1

        # class_weights shape expected by AMSoftmax.shared: (D, K_active)
        batch = SyntheticBatch(
            embeddings=syn_emb,
            labels=syn_labels,
            class_weights=active_w.t().to(dtype=classifier_weights.dtype),
        )
        self._cached = batch
        return batch

    def batch_metrics(self) -> dict[str, float] | None:
        return dict(self._last_metrics) if self._last_metrics else None

    def epoch_summary(self) -> dict | None:
        if self._epoch_metrics_count == 0:
            return None
        return {k: round(v / self._epoch_metrics_count, 5) for k, v in self._epoch_metrics_sum.items()}
