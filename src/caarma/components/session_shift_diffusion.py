"""Pre-pooling frame-level cross-video session-shift diffusion for MFA-Conformer.

Instead of synthesizing virtual speaker identities in the post-pooling 192-D embedding space
(where channel noise and speaker identity are already irreversibly entangled by Attentive
Statistics Pooling), this generator intervenes at an intermediate Conformer block ``l``
(default block index 2 of 6, D=256) *before* higher self-attention blocks and ASP pooling:

1. At ``fit_epoch`` (and optionally every ``refit_every_epochs`` epochs), extract per-utterance
   temporal means ``s(H^(l)) = mean_t H_t^(l)`` over the training set, aggregate per
   ``(speaker_id, video_id)`` session means ``s_{y,v}`` (cancelling phonetic content), and form
   real same-speaker cross-video channel shifts ``delta = s_{y,v2} - s_{y,v1}`` (``v1 != v2``).
2. Fit a lightweight Conditional Optimal-Transport Flow Matching (Rectified Flow) MLP
   ``v_phi(z_t, t, s)`` (or ablated Gaussian / empirical bank control) to model
   ``p_phi(delta_sess | s(H^(l)))`` on rank 0, and broadcast weights to all DDP ranks.
3. During each training step, sample a novel cross-video channel shift ``delta_tilde ~ p_phi(. | s)``
   via fast Heun ODE integration (K=8 steps, <0.5 ms/batch), broadcast-add it to frame features
   ``H_tilde^(l) = H^(l) + alpha * delta_tilde``, and run a batched ``[clean; shifted]`` forward
   through upper Conformer blocks ``l+1..L-1`` + ASP + BN + FC.
4. Supervise ``x_tilde`` with the *true* speaker label ``y`` (AM-Softmax) plus optional stop-grad
   cross-session cosine invariance ``1 - cos(sg(x_clean), x_tilde)``, forcing upper self-attention
   and ASP weights to suppress real cross-video channel shifts.

All generative model parameters live outside ``opt_main`` (fitted on rank 0 and broadcast via
``state_tensors``), so branching from B0 ``before_ep16.ckpt`` preserves 100% of AdamW momentum
and variance without DDP unused-parameter issues and adds zero inference-time overhead.
"""

from __future__ import annotations

import hashlib
import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from tools.fresh_crp_state import PersistentSynthState

from caarma.components.base import SyntheticGenerator
from caarma.registry import ConfigError, register


def extract_video_hash(path: str) -> int:
    """Deterministic signed 64-bit hash of the recording session/video directory from an audio path."""
    p = Path(path)
    video_key = p.parent.name if p.parent.name else p.stem
    digest = hashlib.blake2b(video_key.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little", signed=True)


class _TimeEmbed(nn.Module):
    """Sinusoidal time embedding for continuous flow time t in [0, 1]."""

    def __init__(self, dim: int = 64):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=t.dtype) / max(half - 1, 1)
        )
        args = t.unsqueeze(-1) * freqs.unsqueeze(0) * (2.0 * math.pi)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class _CondFlowMLP(nn.Module):
    """Lightweight 3-layer residual Conditional Flow Matching MLP v_phi(z_t, t, s_norm)."""

    def __init__(self, dim: int, hidden: int = 512, time_dim: int = 64):
        super().__init__()
        self.dim = dim
        self.hidden = hidden
        self.time_embed = _TimeEmbed(time_dim)
        self.in_proj = nn.Linear(dim * 2 + time_dim, hidden)
        self.norm1 = nn.LayerNorm(hidden)
        self.fc1 = nn.Linear(hidden, hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.norm3 = nn.LayerNorm(hidden)
        self.out_proj = nn.Linear(hidden, dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, z_t: torch.Tensor, t: torch.Tensor, s_norm: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_embed(t)
        h = F.silu(self.in_proj(torch.cat([z_t, s_norm, t_emb], dim=-1)))
        h = h + F.silu(self.fc1(self.norm1(h)))
        h = h + F.silu(self.fc2(self.norm2(h)))
        return self.out_proj(self.norm3(h))


def _rbf_mmd2(x: torch.Tensor, y: torch.Tensor, max_n: int = 1024) -> float:
    """Unbiased-style multi-scale RBF MMD^2 between two batches of vectors in float32."""
    x = x[:max_n].float()
    y = y[:max_n].float()
    d_xx = torch.cdist(x, x).pow(2)
    d_yy = torch.cdist(y, y).pow(2)
    d_xy = torch.cdist(x, y).pow(2)
    med = torch.median(d_xy).clamp(min=1e-4)
    total = 0.0
    for mult in (0.5, 1.0, 2.0):
        gamma = 1.0 / (2.0 * med * mult)
        k_xx = torch.exp(-gamma * d_xx).mean()
        k_yy = torch.exp(-gamma * d_yy).mean()
        k_xy = torch.exp(-gamma * d_xy).mean()
        total += float((k_xx + k_yy - 2.0 * k_xy).item())
    return total / 3.0


@dataclass(frozen=True)
class SessionShiftDiffusionParams:
    layer_idx: int = 2
    mode: Literal["cfm", "gaussian", "real_bank"] = "cfm"
    fit_epoch: int = 16
    refit_every_epochs: int = 4
    hidden: int = 512
    cfm_steps: int = 1500
    cfm_batch: int = 1024
    cfm_lr: float = 1.0e-3
    sample_steps: int = 8
    shift_scale: float = 1.0
    ramp_epochs: int = 2
    ramp_start_scale: float = 0.2
    apply_prob: float = 1.0
    max_norm_std: float = 3.0
    invariance_weight: float = 0.1
    min_videos_per_speaker: int = 2
    max_pairs_per_speaker: int = 64
    real_bank_size: int = 4096
    virtual_speakers: bool = False
    sessions_per_virtual: int = 2
    slerp_range: tuple[float, float] = (0.3, 0.7)
    cross_session_proto: bool = False
    disjoint_halves: bool = False
    channel_mask_ratio: float = 0.0
    time_mask_ratio: float = 0.0
    asymmetric_crop: bool = False
    short_crop_range: tuple[float, float] = (0.35, 0.50)
    hard_pair_topk: int = 0
    affine_film: bool = False
    log_std_clamp: float = 0.7
    crp_mode: Literal["batch", "persistent_uniform", "persistent_crp", "persistent_powered_crp"] = "batch"
    crp_alpha: float = 1.0
    crp_beta: float = 1.0
    crp_topk: int = 4
    crp_max_factor: int = 4
    crp_max_identities: int | None = None
    crp_creation_mass_policy: Literal["popularity", "count"] = "popularity"
    crp_fixed_bank: bool = False
    crp_bank_size: int = 4
    persistent_proto_mode: Literal["none", "ema_proto"] = "none"
    persistent_proto_alpha: float = 0.5
    persistent_proto_ema: float = 0.9
    persistent_negatives: bool = True
    fresh_parent_paths: bool = False
    fresh_history_size: int = 4
    seed: int = 42

    def check(self) -> None:
        if self.layer_idx < 0:
            raise ConfigError("generator/session_shift_diffusion: layer_idx must be >= 0")
        if self.mode not in ("cfm", "gaussian", "real_bank"):
            raise ConfigError("generator/session_shift_diffusion: mode must be cfm, gaussian, or real_bank")
        if self.fit_epoch < 0 or self.refit_every_epochs < 0:
            raise ConfigError("generator/session_shift_diffusion: fit_epoch and refit_every_epochs must be >= 0")
        if self.hidden < 16 or self.cfm_steps < 1 or self.cfm_batch < 4 or self.cfm_lr <= 0:
            raise ConfigError("generator/session_shift_diffusion: invalid CFM training hyperparameters")
        if self.sample_steps < 1 or self.shift_scale < 0 or self.ramp_epochs < 0:
            raise ConfigError("generator/session_shift_diffusion: invalid sampling hyperparameters")
        if not 0.0 <= self.ramp_start_scale <= 1.0:
            raise ConfigError("generator/session_shift_diffusion: ramp_start_scale must lie in [0, 1]")
        if not 0.0 < self.apply_prob <= 1.0:
            raise ConfigError("generator/session_shift_diffusion: apply_prob must lie in (0, 1]")
        if self.max_norm_std <= 0 or self.invariance_weight < 0:
            raise ConfigError("generator/session_shift_diffusion: max_norm_std > 0 and invariance_weight >= 0")
        if self.min_videos_per_speaker < 2 or self.max_pairs_per_speaker < 1 or self.real_bank_size < 16:
            raise ConfigError("generator/session_shift_diffusion: invalid pair/bank parameters")
        if self.sessions_per_virtual < 2:
            raise ConfigError("generator/session_shift_diffusion: sessions_per_virtual must be >= 2")
        if not 0.0 < self.slerp_range[0] <= self.slerp_range[1] < 1.0:
            raise ConfigError("generator/session_shift_diffusion: slerp_range must satisfy 0 < low <= high < 1")
        if not 0.0 <= self.channel_mask_ratio < 0.8 or not 0.0 <= self.time_mask_ratio < 0.8:
            raise ConfigError("generator/session_shift_diffusion: channel_mask_ratio and time_mask_ratio must lie in [0, 0.8)")
        if not 0.0 < self.short_crop_range[0] <= self.short_crop_range[1] <= 1.0:
            raise ConfigError("generator/session_shift_diffusion: short_crop_range must satisfy 0 < low <= high <= 1")
        if self.hard_pair_topk < 0:
            raise ConfigError("generator/session_shift_diffusion: hard_pair_topk must be >= 0")
        if not 0.0 < self.log_std_clamp <= 2.0:
            raise ConfigError("generator/session_shift_diffusion: log_std_clamp must lie in (0, 2.0]")
        if self.crp_alpha <= 0 or not 0.0 <= self.crp_beta <= 1.0:
            raise ConfigError("generator/session_shift_diffusion: crp_alpha > 0 and crp_beta in [0, 1]")
        if self.crp_topk < 1 or self.crp_max_factor < 1 or self.crp_bank_size < 1:
            raise ConfigError("generator/session_shift_diffusion: crp_topk, crp_max_factor, crp_bank_size >= 1")
        if self.crp_max_identities is not None and self.crp_max_identities < 1:
            raise ConfigError("generator/session_shift_diffusion: crp_max_identities must be >= 1")
        if not 0.0 <= self.persistent_proto_alpha <= 1.0:
            raise ConfigError("generator/session_shift_diffusion: persistent_proto_alpha must lie in [0, 1]")
        if not 0.0 <= self.persistent_proto_ema < 1.0:
            raise ConfigError("generator/session_shift_diffusion: persistent_proto_ema must lie in [0, 1)")
        if self.fresh_history_size < 1:
            raise ConfigError("generator/session_shift_diffusion: fresh_history_size must be >= 1")


@register("generator", "session_shift_diffusion")
class SessionShiftDiffusion(SyntheticGenerator):
    """Pre-pooling Conformer mid-layer cross-video session-shift conditional flow matching."""

    Params = SessionShiftDiffusionParams
    pre_pooling = True
    needs_shared_softmax = False

    def __init__(self, params: SessionShiftDiffusionParams, mid_dim: int = 256, **_):
        super().__init__()
        self.p = params
        self.mid_dim = int(mid_dim)
        self.affine_film = bool(params.affine_film)
        self.stat_dim = self.mid_dim * 2 if self.affine_film else self.mid_dim
        self.layer_idx = int(params.layer_idx)
        self.fit_epoch = int(params.fit_epoch)
        self.virtual_speakers = bool(params.virtual_speakers)
        self._current_epoch = 0
        self._last_virt_meta: dict[str, torch.Tensor] | None = None
        self._batch_labels: torch.Tensor | None = None
        self._real_w_norm: torch.Tensor | None = None
        # Keep CFM module + fitted buffers outside nn.Module parameters so opt_main stays identical
        # to B0 (preserving 100% of AdamW momentum on branch resume) and DDP has zero unused params.
        self._runtime: dict[str, object] = {
            "fitted": False,
            "state": None,
            "cfm": None,
            "device": None,
        }
        self._last_metrics: dict[str, float] = {}
        self._epoch_metrics_sum: dict[str, float] = {}
        self._epoch_metrics_count = 0
        self._epoch_audit_latest: dict[str, float] = {}
        self._crp_state: PersistentSynthState | None = None
        self._prefix_bank: dict[int, deque[tuple[str, tuple[torch.Tensor, ...]]]] = {}
        self._crp_pending_dev: torch.device | None = None
        self._batch_paths: list[str] | None = None
        self._proto_bank: torch.Tensor | None = None
        self._proto_init: torch.Tensor | None = None
        self._pending_proto_updates: list[tuple[torch.Tensor, torch.Tensor]] = []
        self._pending_fresh_sources: list[tuple[frozenset[int], int, str, int, str]] = []

    def should_fit_at_epoch(self, epoch: int) -> bool:
        if epoch < self.fit_epoch:
            return False
        if epoch == self.fit_epoch:
            return True
        if self.p.refit_every_epochs > 0 and (epoch - self.fit_epoch) % self.p.refit_every_epochs == 0:
            return True
        return False

    def is_active_at_epoch(self, epoch: int) -> bool:
        return epoch >= self.fit_epoch and bool(self._runtime["fitted"])

    def _is_persistent_crp(self) -> bool:
        return bool(self.p.virtual_speakers and self.p.crp_mode != "batch")

    def _resolved_crp_policy(self) -> tuple[str, float]:
        if self.p.crp_mode == "persistent_uniform":
            return "uniform", 0.0
        if self.p.crp_mode == "persistent_crp":
            return "powered", 1.0
        return "powered", float(self.p.crp_beta)

    def _init_or_sync_crp(self, classifier_weights: torch.Tensor) -> None:
        if not self._is_persistent_crp():
            return
        if not (torch.is_tensor(classifier_weights) and classifier_weights.ndim == 2 and classifier_weights.shape[1] >= 2):
            return
        num_real = int(classifier_weights.shape[1])
        max_cols = (
            int(self.p.crp_max_identities)
            if self.p.crp_max_identities is not None
            else int(num_real * self.p.crp_max_factor)
        )
        reuse_policy, reuse_power = self._resolved_crp_policy()
        if self._crp_state is None:
            source_policy = "fresh_both" if self.p.fresh_parent_paths else "legacy"
            self._crp_state = PersistentSynthState(
                num_real=num_real,
                max_cols=max_cols,
                bank_size=int(self.p.crp_bank_size),
                pair_strategy="crp",
                crp_alpha=float(self.p.crp_alpha),
                crp_topk=int(self.p.crp_topk),
                reuse_policy=reuse_policy,
                reuse_power=reuse_power,
                creation_mass_policy=str(self.p.crp_creation_mass_policy),
                source_policy=source_policy,
                source_history_size=int(self.p.fresh_history_size),
            )
        if self.p.persistent_proto_mode != "none" and self._proto_bank is None:
            emb_dim = int(classifier_weights.shape[0])
            self._proto_bank = torch.zeros(emb_dim, max_cols, dtype=torch.float32)
            self._proto_init = torch.zeros(max_cols, dtype=torch.bool)
        self._crp_state.lifecycle_epoch = int(self._current_epoch)
        self._crp_state.rebuild_pairing(classifier_weights)
        if self.p.crp_fixed_bank:
            t_low, t_high = self.p.slerp_range
            self._crp_state.seed_fixed_bank(
                max_cols, slerp_low=float(t_low), slerp_high=float(t_high), seed=int(self.p.seed)
            )
        self._epoch_audit_latest = self._crp_state.occupancy_audit()

    def on_epoch_start(self, epoch: int, classifier_weights: torch.Tensor) -> None:
        self._current_epoch = int(epoch)
        self._epoch_metrics_sum = {}
        self._epoch_metrics_count = 0
        self._epoch_audit_latest = {}
        self._crp_pending_dev = None
        if torch.is_tensor(classifier_weights) and classifier_weights.ndim == 2 and classifier_weights.shape[1] >= 2:
            self._real_w_norm = F.normalize(classifier_weights.detach().float().t(), dim=1).cpu()
        else:
            self._real_w_norm = None
        self._init_or_sync_crp(classifier_weights)

    def begin_batch(self, epoch: int, batch_idx: int, rank: int, batch: dict | None = None) -> None:
        self._batch_labels = None
        self._batch_paths = None
        self._pending_proto_updates = []
        self._pending_fresh_sources = []
        if isinstance(batch, dict):
            if "mapped_id" in batch and torch.is_tensor(batch["mapped_id"]):
                self._batch_labels = batch["mapped_id"].detach()
            if "path" in batch and batch["path"] is not None:
                self._batch_paths = [str(p) for p in batch["path"]]

    def _effective_scale(self) -> float:
        if self.p.ramp_epochs <= 0:
            return float(self.p.shift_scale)
        progress = max(0, self._current_epoch - self.fit_epoch)
        start = float(self.p.ramp_start_scale)
        frac = min(1.0, start + (1.0 - start) * (float(progress) / float(self.p.ramp_epochs)))
        return float(self.p.shift_scale) * frac

    def _build_session_pairs(
        self, summaries: torch.Tensor, labels: torch.Tensor, video_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
        """Aggregate exact per-(speaker, video) means and construct cross-video shift pairs."""
        s_cpu = summaries.detach().float().cpu()
        y_cpu = labels.detach().long().cpu()
        v_cpu = video_ids.detach().long().cpu()

        # Group utterances by (speaker, video)
        by_spk_vid: dict[tuple[int, int], list[int]] = {}
        for idx in range(len(y_cpu)):
            key = (int(y_cpu[idx].item()), int(v_cpu[idx].item()))
            by_spk_vid.setdefault(key, []).append(idx)

        spk_to_videos: dict[int, list[torch.Tensor]] = {}
        within_sq_sum = 0.0
        within_count = 0
        for (spk, _vid), indices in by_spk_vid.items():
            utts = s_cpu[indices]
            vid_mean = utts.mean(dim=0)
            spk_to_videos.setdefault(spk, []).append(vid_mean)
            if len(indices) > 1:
                within_sq_sum += float((utts - vid_mean.unsqueeze(0)).pow(2).sum().item())
                within_count += len(indices) - 1

        # Exact 3-way variance decomposition at Conformer layer l
        var_within_vid = within_sq_sum / max(within_count, 1)
        spk_means = []
        between_vid_sq_sum = 0.0
        between_vid_count = 0

        gen = torch.Generator().manual_seed(self.p.seed + self._current_epoch * 997)
        src_list: list[torch.Tensor] = []
        delta_list: list[torch.Tensor] = []
        multi_vid_speakers = 0
        total_videos = 0

        for _spk, vid_list in sorted(spk_to_videos.items()):
            k = len(vid_list)
            total_videos += k
            v_stack = torch.stack(vid_list, dim=0)  # (K, D)
            spk_mean = v_stack.mean(dim=0)
            spk_means.append(spk_mean)
            if k < self.p.min_videos_per_speaker:
                continue
            multi_vid_speakers += 1
            between_vid_sq_sum += float((v_stack - spk_mean.unsqueeze(0)).pow(2).sum().item())
            between_vid_count += k - 1

            # Enumerate ordered distinct-video pairs (v_i -> v_j, i != j)
            pairs = [(i, j) for i in range(k) for j in range(k) if i != j]
            if len(pairs) > self.p.max_pairs_per_speaker:
                perm = torch.randperm(len(pairs), generator=gen)[: self.p.max_pairs_per_speaker].tolist()
                pairs = [pairs[idx] for idx in perm]
            i_idx = torch.tensor([p[0] for p in pairs], dtype=torch.long)
            j_idx = torch.tensor([p[1] for p in pairs], dtype=torch.long)
            src_list.append(v_stack[i_idx])
            delta_list.append(v_stack[j_idx] - v_stack[i_idx])

        if not src_list:
            raise RuntimeError("session_shift_diffusion: no speakers with >= 2 distinct videos found")

        spk_means_t = torch.stack(spk_means, dim=0)
        grand_mean = spk_means_t.mean(dim=0, keepdim=True)
        var_between_spk = float((spk_means_t - grand_mean).pow(2).sum().item()) / max(len(spk_means) - 1, 1)
        var_between_vid = between_vid_sq_sum / max(between_vid_count, 1)

        src = torch.cat(src_list, dim=0)
        deltas = torch.cat(delta_list, dim=0)
        feat_norm_mean = float(src.norm(dim=1).mean().item())
        real_shift_norm_mean = float(deltas.norm(dim=1).mean().item())
        stats = {
            "layer_idx": self.layer_idx,
            "mid_dim": int(s_cpu.shape[1]),
            "num_videos": int(total_videos),
            "multi_video_speakers": int(multi_vid_speakers),
            "num_cross_video_pairs": int(len(deltas)),
            "var_within_video": round(var_within_vid, 6),
            "var_between_video_within_spk": round(var_between_vid, 6),
            "var_between_speaker": round(var_between_spk, 6),
            "session_to_within_ratio": round(var_between_vid / max(var_within_vid, 1e-8), 4),
            "session_to_speaker_ratio": round(var_between_vid / max(var_between_spk, 1e-8), 4),
            "feat_norm_mean": round(feat_norm_mean, 4),
            "real_shift_norm_mean": round(real_shift_norm_mean, 4),
            "real_shift_norm_std": round(float(deltas.norm(dim=1).std().item()), 4),
            "real_shift_to_feat_norm_ratio": round(real_shift_norm_mean / max(feat_norm_mean, 1e-8), 4),
        }
        if self.affine_film:
            d_half = int(s_cpu.shape[1]) // 2
            stats["real_dmu_norm_mean"] = round(float(deltas[:, :d_half].norm(dim=1).mean().item()), 4)
            stats["real_dlogstd_norm_mean"] = round(float(deltas[:, d_half:].norm(dim=1).mean().item()), 4)
        return src, deltas, spk_means_t, stats

    def fit_sessions(
        self, summaries: torch.Tensor, labels: torch.Tensor, video_ids: torch.Tensor
    ) -> tuple[dict[str, torch.Tensor], dict]:
        """Fit conditional flow matching (or Gaussian / real bank) on rank 0."""
        device = summaries.device
        src_all, delta_all, spk_means_t, record = self._build_session_pairs(summaries, labels, video_ids)
        dim = int(src_all.shape[1])
        self.stat_dim = dim
        self.mid_dim = dim // 2 if self.affine_film else dim

        # Hold out 5% pairs for honest generative fidelity audit (MMD^2 & norm match)
        gen = torch.Generator().manual_seed(self.p.seed + 17 + self._current_epoch * 31)
        n_total = len(delta_all)
        perm = torch.randperm(n_total, generator=gen)
        n_val = max(min(1024, n_total // 10), 1)
        val_idx, tr_idx = perm[:n_val], perm[n_val:]
        if len(tr_idx) < 4:
            tr_idx = perm

        src_tr = src_all[tr_idx].to(device)
        delta_tr = delta_all[tr_idx].to(device)
        src_val = src_all[val_idx].to(device)
        delta_val = delta_all[val_idx].to(device)

        s_mean = src_tr.mean(dim=0)
        s_std = src_tr.std(dim=0).clamp(min=1e-4)
        d_std = delta_tr.std(dim=0).clamp(min=1e-4)

        state: dict[str, torch.Tensor] = {
            "s_mean": s_mean.detach().cpu(),
            "s_std": s_std.detach().cpu(),
            "d_std": d_std.detach().cpu(),
        }
        if self.p.virtual_speakers:
            state["spk_means"] = spk_means_t.detach().cpu()

        if self.p.mode == "cfm":
            with torch.random.fork_rng(devices=[device.index] if device.type == "cuda" else []):
                torch.manual_seed(self.p.seed + 101 + self._current_epoch)
                mlp = _CondFlowMLP(dim=dim, hidden=self.p.hidden).to(device)
                opt = torch.optim.AdamW(mlp.parameters(), lr=self.p.cfm_lr, weight_decay=1e-4)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(self.p.cfm_steps, 1))
                s_tr_norm = (src_tr - s_mean) / s_std
                d_tr_norm = delta_tr / d_std
                n_tr = len(d_tr_norm)
                bsz = min(self.p.cfm_batch, n_tr)
                loss_start = None
                loss_end = 0.0
                for step in range(self.p.cfm_steps):
                    idx = torch.randint(0, n_tr, (bsz,), device=device)
                    s_b = s_tr_norm[idx]
                    d_b = d_tr_norm[idx]
                    eps = torch.randn_like(d_b)
                    t = torch.rand(bsz, device=device)
                    z_t = (1.0 - t.unsqueeze(-1)) * eps + t.unsqueeze(-1) * d_b
                    target_v = d_b - eps
                    pred_v = mlp(z_t, t, s_b)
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

                # Held-out fidelity check
                with torch.no_grad():
                    s_val_norm = (src_val - s_mean) / s_std
                    gen_delta_val = self._integrate_cfm(mlp, s_val_norm, d_std, device)
                record["cfm_loss_start"] = round(float(loss_start or 0.0), 5)
                record["cfm_loss_end"] = round(float(loss_end), 5)
                record["gen_shift_norm_mean"] = round(float(gen_delta_val.norm(dim=1).mean().item()), 4)
                record["val_shift_mmd2"] = round(_rbf_mmd2(gen_delta_val, delta_val), 6)

        elif self.p.mode == "gaussian":
            centered = delta_tr - delta_tr.mean(dim=0, keepdim=True)
            cov = (centered.t() @ centered) / max(len(centered) - 1, 1)
            jitter = 1e-4 * torch.eye(dim, device=device, dtype=cov.dtype)
            chol = torch.linalg.cholesky(cov + jitter)
            state["cov_chol"] = chol.detach().cpu()
            with torch.no_grad():
                gen_delta_val = torch.randn(len(delta_val), dim, device=device) @ chol.t()
            record["gen_shift_norm_mean"] = round(float(gen_delta_val.norm(dim=1).mean().item()), 4)
            record["val_shift_mmd2"] = round(_rbf_mmd2(gen_delta_val, delta_val), 6)

        else:  # real_bank
            bank_n = min(self.p.real_bank_size, len(delta_tr))
            b_idx = torch.randperm(len(delta_tr), device=device)[:bank_n]
            bank = delta_tr[b_idx]
            if bank_n < self.p.real_bank_size:
                pad_idx = torch.randint(0, bank_n, (self.p.real_bank_size - bank_n,), device=device)
                bank = torch.cat([bank, bank[pad_idx]], dim=0)
            state["real_bank"] = bank.detach().cpu()
            record["gen_shift_norm_mean"] = round(float(bank.norm(dim=1).mean().item()), 4)
            record["val_shift_mmd2"] = round(_rbf_mmd2(bank[: len(delta_val)], delta_val), 6)

        record["mode"] = self.p.mode
        return state, record

    def empty_state(self, dim: int, num_speakers: int, device: torch.device) -> dict[str, torch.Tensor]:
        d = int(self.stat_dim)
        state: dict[str, torch.Tensor] = {
            "s_mean": torch.empty(d, device=device, dtype=torch.float32),
            "s_std": torch.empty(d, device=device, dtype=torch.float32),
            "d_std": torch.empty(d, device=device, dtype=torch.float32),
        }
        if self.p.virtual_speakers:
            state["spk_means"] = torch.empty((int(num_speakers), d), device=device, dtype=torch.float32)
        if self.p.mode == "cfm":
            mlp = _CondFlowMLP(dim=d, hidden=self.p.hidden).to(device)
            for k, v in mlp.state_dict().items():
                state[f"cfm.{k}"] = torch.empty_like(v, device=device)
        elif self.p.mode == "gaussian":
            state["cov_chol"] = torch.empty((d, d), device=device, dtype=torch.float32)
        else:
            state["real_bank"] = torch.empty((self.p.real_bank_size, d), device=device, dtype=torch.float32)
        return state

    def load_state(self, state: dict[str, torch.Tensor]) -> None:
        cloned = {k: v.detach().clone().float() for k, v in state.items()}
        self.stat_dim = int(cloned["s_mean"].shape[0])
        self.mid_dim = self.stat_dim // 2 if self.affine_film else self.stat_dim
        self._runtime["state"] = cloned
        self._runtime["device"] = cloned["s_mean"].device
        if self.p.mode == "cfm":
            mlp = _CondFlowMLP(dim=self.stat_dim, hidden=self.p.hidden).to(cloned["s_mean"].device)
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
        if st is None and self._crp_state is None:
            return None
        payload: dict[str, object] = {}
        if st is not None:
            payload["mid_dim"] = self.mid_dim
            payload["stat_dim"] = self.stat_dim
            payload["tensors"] = {k: v.detach().cpu() for k, v in st.items()}
        if self._crp_state is not None:
            payload["crp_state"] = self._crp_state.state_dict()
        if self._proto_bank is not None and self._proto_init is not None:
            payload["proto_bank"] = self._proto_bank.detach().cpu()
            payload["proto_init"] = self._proto_init.detach().cpu()
        return payload

    def restore_checkpoint_state(self, state: dict | None, device: torch.device) -> None:
        if state is None:
            return
        if "tensors" in state:
            self.mid_dim = int(state.get("mid_dim", self.mid_dim))
            self.stat_dim = int(state.get("stat_dim", self.mid_dim * 2 if self.affine_film else self.mid_dim))
            tensors = {k: v.to(device) for k, v in state["tensors"].items()}
            self.load_state(tensors)
        crp_sd = state.get("crp_state")
        if isinstance(crp_sd, dict):
            reuse_policy, reuse_power = self._resolved_crp_policy()
            self._crp_state = PersistentSynthState(
                num_real=int(crp_sd["num_real"]),
                max_cols=int(crp_sd["max_cols"]),
                bank_size=int(crp_sd.get("bank_size", self.p.crp_bank_size)),
                pair_strategy=str(crp_sd.get("pair_strategy", "crp")),
                crp_alpha=float(crp_sd.get("crp_alpha", self.p.crp_alpha)),
                crp_topk=int(crp_sd.get("crp_topk", self.p.crp_topk)),
                reuse_policy=str(crp_sd.get("reuse_policy", reuse_policy)),
                reuse_power=float(crp_sd.get("reuse_power", reuse_power)),
                creation_mass_policy=str(crp_sd.get("creation_mass_policy", self.p.crp_creation_mass_policy)),
                source_policy=str(crp_sd.get("source_policy", "fresh_both" if self.p.fresh_parent_paths else "legacy")),
                source_history_size=int(crp_sd.get("source_history_size", self.p.fresh_history_size)),
            )
            self._crp_state.load_state_dict(crp_sd)
            self._epoch_audit_latest = self._crp_state.occupancy_audit()
        if "proto_bank" in state and "proto_init" in state:
            self._proto_bank = state["proto_bank"].detach().to(device=device, dtype=torch.float32)
            self._proto_init = state["proto_init"].detach().to(device=device, dtype=torch.bool)

    def _ensure_device(self, device: torch.device) -> dict[str, torch.Tensor]:
        st: dict[str, torch.Tensor] = self._runtime["state"]  # type: ignore[assignment]
        if self._runtime["device"] != device:
            st = {k: v.to(device) for k, v in st.items()}
            self._runtime["state"] = st
            self._runtime["device"] = device
            if self._runtime["cfm"] is not None:
                self._runtime["cfm"].to(device)  # type: ignore[union-attr]
        return st

    def _integrate_cfm(
        self, mlp: _CondFlowMLP, s_norm: torch.Tensor, d_std: torch.Tensor, device: torch.device
    ) -> torch.Tensor:
        """2nd-order Heun ODE sampler for Rectified Flow z(0)~N(0,I) -> z(1)~p(delta_norm|s)."""
        bsz, dim = s_norm.shape
        z = torch.randn(bsz, dim, device=device, dtype=torch.float32)
        steps = int(self.p.sample_steps)
        dt = 1.0 / float(steps)
        for step in range(steps):
            t0 = torch.full((bsz,), step * dt, device=device, dtype=torch.float32)
            v0 = mlp(z, t0, s_norm)
            z_euler = z + dt * v0
            if step + 1 < steps:
                t1 = torch.full((bsz,), (step + 1) * dt, device=device, dtype=torch.float32)
                v1 = mlp(z_euler, t1, s_norm)
                z = z + 0.5 * dt * (v0 + v1)
            else:
                z = z_euler
        # Soft clamp outliers in standardized coordinates so upper Conformer layers never spike
        max_rad = float(self.p.max_norm_std) * math.sqrt(float(dim))
        z_norm = z.norm(dim=1, keepdim=True).clamp(min=1e-6)
        clamp_scale = torch.clamp(max_rad / z_norm, max=1.0)
        z = z * clamp_scale
        return z * d_std.unsqueeze(0)

    def _select_partner_indices(
        self,
        mid_frames: torch.Tensor,
        labels: torch.Tensor | None,
        a_idx: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        """Select partner indices b_idx (random distinct-speaker or CRP Top-k hard-negative cosine)."""
        bsz = mid_frames.shape[0]
        k_virt = a_idx.shape[0]
        lbl = labels.to(device) if (labels is not None and len(labels) == bsz) else None
        if self.p.hard_pair_topk > 0 and bsz > 1:
            if (
                self._real_w_norm is not None
                and lbl is not None
                and int(lbl.max().item()) < self._real_w_norm.shape[0]
            ):
                proto_b = self._real_w_norm.to(device)[lbl]
            else:
                proto_b = F.normalize(mid_frames.detach().float().mean(dim=1), dim=1)
            sim = proto_b[a_idx] @ proto_b.t()
            invalid = (
                (lbl[a_idx].unsqueeze(1) == lbl.unsqueeze(0))
                if lbl is not None
                else (a_idx.unsqueeze(1) == torch.arange(bsz, device=device).unsqueeze(0))
            )
            sim = sim.masked_fill(invalid, -1e4)
            k_top = min(int(self.p.hard_pair_topk), bsz - 1)
            top_vals, top_idx = torch.topk(sim, k=k_top, dim=1)
            valid_counts = (top_vals > -1e3).sum(dim=1)
            rand_rank = (torch.rand(k_virt, device=device) * valid_counts.clamp(min=1).float()).long()
            b_idx = top_idx.gather(1, rand_rank.unsqueeze(1)).squeeze(1)
            if (valid_counts == 0).any():
                fallback = (a_idx + 1) % bsz
                b_idx = torch.where(valid_counts > 0, b_idx, fallback)
            return b_idx

        offset = torch.randint(1, max(2, bsz), (k_virt,), device=device)
        b_idx = (a_idx + offset) % bsz
        if lbl is not None:
            same_ab = lbl[a_idx] == lbl[b_idx]
            if same_ab.any():
                b_idx = torch.where(same_ab, (b_idx + 1) % bsz, b_idx)
        return b_idx

    def make_mid_shift(
        self, mid_frames: torch.Tensor, prefix_out: list[torch.Tensor] | None = None
    ) -> torch.Tensor | dict[str, object] | None:
        """Sample a detached cross-video channel shift (or full Layer-3 acoustic virtual speaker batch)."""
        if not self.is_active_at_epoch(self._current_epoch):
            return None
        is_g_step = bool(torch.is_grad_enabled())
        device = mid_frames.device
        st = self._ensure_device(device)
        bsz = mid_frames.shape[0]
        scale = self._effective_scale()
        if scale <= 0.0:
            return None

        if self.p.virtual_speakers:
            # Layer 3: Multi-Layer-Consistent Pre-Pooling Acoustic Virtual Speakers.
            # Pair distinct batch utterances (i_k, j_k) with blend weight lam_k in slerp_range
            # identically across ALL prefix layers 0..layer_idx so all M recordings of virtual speaker c
            # share the exact same novel blended voice across the full MFA-Conformer hierarchy, while
            # differing in temporal alignment / asymmetric length AND independent cross-video channel shifts.
            m = int(self.p.sessions_per_virtual)
            k_virt = max(1, bsz // m)
            used = k_virt * m
            t_low, t_high = self.p.slerp_range
            cached_a_specs: dict[int, tuple[torch.Tensor, ...]] = {}
            cached_b_specs: dict[int, tuple[torch.Tensor, ...]] = {}
            batch_cols: list[int] | None = None

            with torch.no_grad():
                a_idx = torch.arange(k_virt, device=device) % bsz
                labels = self._batch_labels
                persistent_crp = (
                    self._is_persistent_crp()
                    and labels is not None
                    and len(labels) == bsz
                )
                if persistent_crp and self._crp_state is None and self._real_w_norm is not None:
                    self._init_or_sync_crp(self._real_w_norm.t())

                if persistent_crp and self._crp_state is not None:
                    lbl_cpu = labels.detach().cpu().tolist()
                    paths_cpu = (
                        list(self._batch_paths)
                        if (self._batch_paths is not None and len(self._batch_paths) == bsz)
                        else [f"batch:{i_u}" for i_u in range(bsz)]
                    )
                    by_spk: dict[int, list[int]] = {}
                    for i_u, s_u in enumerate(lbl_cpu):
                        by_spk.setdefault(int(s_u), []).append(i_u)

                    # Refresh rolling CPU prefix bank (store distinct-path samples per speaker up to bank_cap)
                    if is_g_step:
                        layers_ref = tuple(x.detach() for x in prefix_out) if prefix_out else (mid_frames.detach(),)
                        bank_cap = int(self.p.crp_bank_size)
                        for spk_u, idxs_u in by_spk.items():
                            q = self._prefix_bank.get(spk_u)
                            if q is None:
                                q = deque(maxlen=bank_cap)
                                self._prefix_bank[spk_u] = q
                            stored_ids = {sid for sid, _ in q}
                            for pick in idxs_u:
                                src_id = paths_cpu[pick]
                                if src_id in stored_ids:
                                    continue
                                stored_ids.add(src_id)
                                q.append((src_id, tuple(layer_t[pick].cpu() for layer_t in layers_ref)))
                                if not self.p.fresh_parent_paths:
                                    break
                        self._crp_state.begin_batch_stats(bsz)

                    a_list: list[int] = []
                    b_list: list[int] = []
                    lam_vals: list[float] = []
                    batch_cols = []
                    seen_batch_cols: set[int] = set()
                    fresh_hits = 0
                    fresh_total = 0
                    t_len = mid_frames.shape[1]

                    def _pick_parent_slots(spk_id: int, spk_pool: list[int], blocked: set[str]):
                        if not self.p.fresh_parent_paths:
                            b_items = [("batch", i_u, paths_cpu[i_u]) for i_u in spk_pool]
                            if not b_items:
                                b_items = [("bank", layers, sid) for sid, layers in self._prefix_bank.get(spk_id, ())]
                            return [("raw", b_items[r % len(b_items)]) for r in range(m)]
                        cands: list[tuple[str, object, str]] = []
                        seen_ids: set[str] = set()
                        for i_u in spk_pool:
                            sid = paths_cpu[i_u]
                            if sid not in seen_ids:
                                seen_ids.add(sid)
                                cands.append(("batch", i_u, sid))
                        for sid, layers in reversed(self._prefix_bank.get(spk_id, ())):
                            if sid not in seen_ids:
                                seen_ids.add(sid)
                                cands.append(("bank", layers, sid))
                        if not cands:
                            return []
                        fresh = [c for c in cands if c[2] not in blocked]
                        stale = [c for c in cands if c[2] in blocked]
                        ordered = fresh + stale
                        picked = [ordered[r % len(ordered)] for r in range(m)]
                        return [("fresh" if c[2] not in blocked else "stale", c) for c in picked]

                    for k_i in range(k_virt):
                        a0 = int(a_idx[k_i].item())
                        spk_a = int(lbl_cpu[a0])
                        a_pool = by_spk.get(spk_a, [a0])

                        key, col, partner_spk, event = self._crp_state.select_pair(spk_a)
                        # Avoid duplicate persistent identity in the same batch softmax when alternatives exist
                        if key is not None and int(col) in seen_batch_cols:
                            alt_keys = [
                                ck for ck in self._crp_state.candidate_pairs.get(spk_a, [])
                                if self._crp_state.pair_col.get(ck) not in seen_batch_cols
                                and (
                                    self._crp_state._other(ck, spk_a) in by_spk
                                    or self._crp_state._other(ck, spk_a) in self._prefix_bank
                                )
                            ]
                            if alt_keys:
                                key = alt_keys[0]
                                col = self._crp_state.pair_col[key]
                                partner_spk = self._crp_state._other(key, spk_a)
                                event = "reuse" if key in self._crp_state.created_pairs else "new"

                        partner_in_batch = partner_spk is not None and int(partner_spk) in by_spk
                        partner_in_bank = partner_spk is not None and int(partner_spk) in self._prefix_bank
                        if key is None or (not partner_in_batch and not partner_in_bank):
                            # Early warm-up fallback before partner appears in bank/batch
                            b0 = (a0 + 1 + k_i) % bsz
                            if lbl_cpu[b0] == spk_a:
                                b0 = (a0 + 1) % bsz
                            b_pool = by_spk.get(int(lbl_cpu[b0]), [b0])
                            lam_val = float(t_low + (t_high - t_low) * torch.rand((), device=device).item())
                            batch_cols.append(-1)
                            for r in range(m):
                                a_list.append(a_pool[r % len(a_pool)])
                                b_list.append(b_pool[r % len(b_pool)])
                        else:
                            p_spk = int(partner_spk)
                            seen_batch_cols.add(int(col))
                            batch_cols.append(int(col))
                            if key not in self._crp_state.pair_t:
                                digest = hashlib.blake2b(
                                    f"{int(self.p.seed)}:{tuple(sorted(int(v) for v in key))}".encode("utf-8"),
                                    digest_size=8,
                                ).digest()
                                u_det = float(int.from_bytes(digest, "little")) / float(1 << 64)
                                self._crp_state.pair_t[key] = float(t_low + (t_high - t_low) * u_det)
                            lam_canonical = float(self._crp_state.pair_t[key])
                            # Anchor pair_t to min(key) so {s, j} defines a single consistent voice
                            lam_val = lam_canonical if spk_a <= p_spk else (1.0 - lam_canonical)
                            b_pool = by_spk.get(p_spk, [])
                            blocked_a = set(self._crp_state._history_for(key, spk_a)) if self.p.fresh_parent_paths else set()
                            blocked_b = set(self._crp_state._history_for(key, p_spk)) if self.p.fresh_parent_paths else set()
                            a_picks = _pick_parent_slots(spk_a, a_pool, blocked_a)
                            b_picks = _pick_parent_slots(p_spk, b_pool, blocked_b)
                            if is_g_step:
                                self._crp_state.commit_visit(
                                    key,
                                    col,
                                    event,
                                    source="batch" if partner_in_batch else "bank",
                                )
                                self._crp_pending_dev = device
                            for r in range(m):
                                idx_r = k_i * m + r
                                tag_a, cand_a = a_picks[r]
                                tag_b, cand_b = b_picks[r]
                                if cand_a[0] == "batch":
                                    a_list.append(int(cand_a[1]))
                                else:
                                    a_list.append(-1)
                                    cached_a_specs[idx_r] = cand_a[1]  # type: ignore[assignment]
                                if cand_b[0] == "batch":
                                    b_list.append(int(cand_b[1]))
                                else:
                                    b_list.append(-1)
                                    cached_b_specs[idx_r] = cand_b[1]  # type: ignore[assignment]
                                if self.p.fresh_parent_paths:
                                    fresh_total += 2
                                    fresh_hits += int(tag_a == "fresh") + int(tag_b == "fresh")
                                    if is_g_step:
                                        self._pending_fresh_sources.append((key, spk_a, str(cand_a[2]), p_spk, str(cand_b[2])))

                        lam_vals.append(lam_val)

                    if self.p.fresh_parent_paths and fresh_total > 0:
                        self._last_metrics["fresh_path_hit_rate"] = float(fresh_hits) / float(fresh_total)

                    a_rep = torch.tensor(a_list, device=device, dtype=torch.long)
                    b_rep = torch.tensor(b_list, device=device, dtype=torch.long)
                    lam = torch.tensor(lam_vals, device=device, dtype=mid_frames.dtype).view(k_virt, 1, 1)
                    lam_rep = lam.repeat_interleave(m, dim=0)
                else:
                    b_idx = self._select_partner_indices(mid_frames, labels, a_idx, device)
                    lam = t_low + (t_high - t_low) * torch.rand((k_virt, 1, 1), device=device, dtype=mid_frames.dtype)
                    # Expand across M recordings per virtual speaker; prefer distinct same-speaker utterances if present
                    a_rep = a_idx.repeat_interleave(m)
                    b_rep = b_idx.repeat_interleave(m)
                    if (self.p.disjoint_halves or self.p.asymmetric_crop) and labels is not None and len(labels) == bsz and m > 1:
                        lbl_cpu = labels.cpu().tolist()
                        by_spk = {}
                        for i_u, s_u in enumerate(lbl_cpu):
                            by_spk.setdefault(int(s_u), []).append(i_u)
                        a_list = a_rep.cpu().tolist()
                        b_list = b_rep.cpu().tolist()
                        for k_i in range(k_virt):
                            a0 = a_list[k_i * m]
                            b0 = b_list[k_i * m]
                            a_pool = [i_u for i_u in by_spk.get(int(lbl_cpu[a0]), []) if i_u != a0]
                            b_pool = [i_u for i_u in by_spk.get(int(lbl_cpu[b0]), []) if i_u != b0]
                            for r in range(1, m):
                                if a_pool:
                                    a_list[k_i * m + r] = a_pool[(r - 1) % len(a_pool)]
                                if b_pool:
                                    b_list[k_i * m + r] = b_pool[(r - 1) % len(b_pool)]
                        a_rep = torch.tensor(a_list, device=device, dtype=torch.long)
                        b_rep = torch.tensor(b_list, device=device, dtype=torch.long)
                    lam_rep = lam.repeat_interleave(m, dim=0)
                t_len = mid_frames.shape[1]
                roll_step = max(1, t_len // (m + 1))

                # Pre-sample asymmetric short-query / enrollment slices (shared across prefix layers)
                crop_bounds: list[tuple[int, int]] | None = None
                valid_lens: torch.Tensor | None = None
                valid_mask: torch.Tensor | None = None
                if self.p.asymmetric_crop and m > 1 and t_len >= 4:
                    c_low, c_high = self.p.short_crop_range
                    n_short = m - 1
                    band = max(2, t_len // n_short)
                    crop_bounds = []
                    for idx_r in range(used):
                        r = idx_r % m
                        if r == 0:
                            crop_bounds.append((0, t_len))
                        else:
                            b0_t = (r - 1) * band
                            b1_t = t_len if r == m - 1 else min(t_len, r * band)
                            b_len = max(2, b1_t - b0_t)
                            ratio = float(c_low + (c_high - c_low) * torch.rand((), device=device).item())
                            win = max(2, min(b_len, int(round(t_len * ratio))))
                            max_off = max(0, b_len - win)
                            off = int(torch.randint(0, max_off + 1, (1,), device=device).item()) if max_off > 0 else 0
                            crop_bounds.append((b0_t + off, b0_t + off + win))
                    lens_list = [s1 - s0 for (s0, s1) in crop_bounds]
                    if used < bsz:
                        lens_list.extend([t_len] * (bsz - used))
                    valid_lens = torch.tensor(lens_list, device=device, dtype=torch.long)
                    valid_mask = (torch.arange(t_len, device=device).unsqueeze(0) < valid_lens.unsqueeze(1)).unsqueeze(-1)

                # Pre-sample independent SpecAugment-style channel & time masks (shared across prefix)
                ch_mask: torch.Tensor | None = None
                if self.p.channel_mask_ratio > 0.0:
                    d_ch = mid_frames.shape[2]
                    n_mask = max(1, int(round(d_ch * float(self.p.channel_mask_ratio))))
                    ch_mask = torch.ones((used, 1, d_ch), device=device, dtype=mid_frames.dtype)
                    starts = torch.randint(0, max(1, d_ch - n_mask + 1), (used,), device=device)
                    for idx_r in range(used):
                        st_c = int(starts[idx_r].item())
                        ch_mask[idx_r, :, st_c : st_c + n_mask] = 0.0

                t_mask: torch.Tensor | None = None
                if self.p.time_mask_ratio > 0.0 and t_len >= 4:
                    t_mask = torch.ones((used, t_len, 1), device=device, dtype=mid_frames.dtype)
                    if crop_bounds is not None:
                        for idx_r, (s0, s1) in enumerate(crop_bounds):
                            v_len = s1 - s0
                            if v_len < 3:
                                continue
                            n_tm = max(1, min(v_len - 1, int(round(v_len * float(self.p.time_mask_ratio)))))
                            st_t = int(torch.randint(0, max(1, v_len - n_tm + 1), (1,), device=device).item())
                            t_mask[idx_r, st_t : st_t + n_tm, :] = 0.0
                    else:
                        n_tmask = max(1, int(round(t_len * float(self.p.time_mask_ratio))))
                        t_starts = torch.randint(0, max(1, t_len - n_tmask + 1), (used,), device=device)
                        for idx_r in range(used):
                            st_t = int(t_starts[idx_r].item())
                            t_mask[idx_r, st_t : st_t + n_tmask, :] = 0.0

            def _gather_side(h: torch.Tensor, idx_rep: torch.Tensor, cached_specs: dict[int, tuple[torch.Tensor, ...]], layer_pos: int) -> torch.Tensor:
                if not cached_specs:
                    return h[idx_rep]
                out = h[idx_rep.clamp(min=0)].clone()
                for idx_r, layers_cpu in cached_specs.items():
                    lp = layer_pos if 0 <= layer_pos < len(layers_cpu) else (len(layers_cpu) - 1)
                    src_t = layers_cpu[lp].to(device=h.device, dtype=h.dtype)
                    if src_t.shape[0] > t_len:
                        src_t = src_t[:t_len]
                    elif src_t.shape[0] < t_len:
                        src_t = F.pad(src_t, (0, 0, 0, t_len - src_t.shape[0]))
                    out[idx_r] = src_t
                return out

            def _blend_layer(h: torch.Tensor, layer_pos: int = -1) -> torch.Tensor:
                ha = _gather_side(h, a_rep, cached_a_specs, layer_pos)
                hb = _gather_side(h, b_rep, cached_b_specs, layer_pos)
                if crop_bounds is not None:
                    ha_parts, hb_parts = [], []
                    for idx_r, (s0, s1) in enumerate(crop_bounds):
                        if s0 == 0 and s1 == t_len:
                            ha_parts.append(ha[idx_r])
                            hb_parts.append(hb[idx_r])
                        else:
                            pad_tail = t_len - (s1 - s0)
                            ha_parts.append(F.pad(ha[idx_r, s0:s1], (0, 0, 0, pad_tail)))
                            hb_parts.append(F.pad(hb[idx_r, s0:s1], (0, 0, 0, pad_tail)))
                    ha = torch.stack(ha_parts, dim=0)
                    hb = torch.stack(hb_parts, dim=0)
                elif self.p.disjoint_halves and m > 1 and t_len >= 4:
                    # Non-overlapping temporal slices per recording r so M recordings contain disjoint phonetic segments
                    half = t_len // m
                    ha_parts, hb_parts = [], []
                    for idx_r in range(used):
                        r = idx_r % m
                        s0 = r * half
                        s1 = t_len if r == m - 1 else (r + 1) * half
                        seg_a = ha[idx_r, s0:s1]
                        seg_b = hb[idx_r, s0:s1]
                        reps = (t_len + seg_a.shape[0] - 1) // seg_a.shape[0]
                        ha_parts.append(seg_a.repeat(reps, 1)[:t_len])
                        hb_parts.append(seg_b.repeat(reps, 1)[:t_len])
                    ha = torch.stack(ha_parts, dim=0)
                    hb = torch.stack(hb_parts, dim=0)
                elif m > 1 and t_len > 2:
                    ha_parts, hb_parts = [], []
                    for idx_r in range(used):
                        r = idx_r % m
                        if r == 0:
                            ha_parts.append(ha[idx_r])
                            hb_parts.append(hb[idx_r])
                        else:
                            shift_t = (r * roll_step) % t_len
                            ha_parts.append(torch.roll(ha[idx_r], shifts=shift_t, dims=0))
                            hb_parts.append(torch.roll(hb[idx_r], shifts=(shift_t * 2) % t_len, dims=0))
                    ha = torch.stack(ha_parts, dim=0)
                    hb = torch.stack(hb_parts, dim=0)
                blended = lam_rep * ha + (1.0 - lam_rep) * hb
                if ch_mask is not None and blended.shape[2] == ch_mask.shape[2]:
                    blended = blended * ch_mask.to(dtype=blended.dtype)
                if t_mask is not None and blended.shape[1] == t_mask.shape[1]:
                    blended = blended * t_mask.to(dtype=blended.dtype)
                if used < bsz:
                    blended = torch.cat([blended, h[used:]], dim=0)
                if valid_mask is not None and blended.shape[1] == valid_mask.shape[1]:
                    blended = blended * valid_mask.to(dtype=blended.dtype)
                return blended

            xs_blend = _blend_layer(mid_frames, -1)
            with torch.no_grad():
                f_fp32 = xs_blend.detach().float()
                if valid_mask is not None:
                    vm_f = valid_mask.to(dtype=torch.float32)
                    denom_f = vm_f.sum(dim=1).clamp(min=1.0)
                    mu_c = (f_fp32 * vm_f).sum(dim=1) / denom_f
                else:
                    mu_c = f_fp32.mean(dim=1)
                if self.affine_film:
                    if valid_mask is not None:
                        var_c = ((f_fp32 - mu_c.unsqueeze(1)).pow(2) * vm_f).sum(dim=1) / denom_f
                        log_std_c = var_c.clamp(min=1e-8).sqrt().clamp(min=1e-4).log()
                    else:
                        log_std_c = f_fp32.std(dim=1, unbiased=False).clamp(min=1e-4).log()
                    cond_s = torch.cat([mu_c, log_std_c], dim=-1)
                else:
                    cond_s = mu_c
                if self.p.mode == "cfm":
                    mlp: _CondFlowMLP = self._runtime["cfm"]  # type: ignore[assignment]
                    s_norm = (cond_s - st["s_mean"]) / st["s_std"]
                    delta_sess = self._integrate_cfm(mlp, s_norm, st["d_std"], device)
                elif self.p.mode == "gaussian":
                    z = torch.randn(bsz, self.stat_dim, device=device, dtype=torch.float32)
                    delta_sess = z @ st["cov_chol"].t()
                else:
                    bank = st["real_bank"]
                    idx = torch.randint(0, len(bank), (bsz,), device=device)
                    delta_sess = bank[idx]
                delta_sess = delta_sess * scale
                if self.p.apply_prob < 1.0:
                    mask = (torch.rand(bsz, 1, device=device) < self.p.apply_prob).float()
                    delta_sess = delta_sess * mask

                feat_norm = float(mid_frames.detach().float().norm(dim=-1).mean().item())
                if self.affine_film:
                    d_ch = mid_frames.shape[2]
                    d_mu = delta_sess[:, :d_ch]
                    clamp_lim = float(self.p.log_std_clamp)
                    d_log_std = delta_sess[:, d_ch:].clamp(-clamp_lim, clamp_lim)
                    gamma = torch.exp(d_log_std)
                    shift_norm = float(d_mu.norm(dim=1).mean().item())
                    self._last_metrics["film_gamma_mean"] = float(gamma.mean().item())
                    self._last_metrics["film_gamma_std"] = float(gamma.std().item())
                else:
                    shift_norm = float(delta_sess.norm(dim=1).mean().item())
                self._last_metrics["shift_norm"] = shift_norm
                self._last_metrics["feat_norm"] = feat_norm
                self._last_metrics["shift_to_feat_ratio"] = shift_norm / max(feat_norm, 1e-8)
                self._last_metrics["shift_scale_eff"] = float(scale)
                self._last_virt_meta = {
                    "k_virt": torch.tensor(k_virt, device=device),
                    "used": torch.tensor(used, device=device),
                    "m": torch.tensor(m, device=device),
                }
                if batch_cols is not None:
                    self._last_virt_meta["batch_cols"] = torch.tensor(batch_cols, device=device, dtype=torch.long)

            if self.affine_film:
                # Identity-preserving AdaIN / FiLM modulation along time per channel:
                #   H_tilde = exp(clamp(alpha * d_log_std, -0.7, 0.7)) * (H - mu_t) + mu_t + alpha * d_mu
                # Exact identity at alpha=0; target mean = mu_t + alpha*d_mu; target std = sigma_t * exp(d_log_std).
                # Modulates per-channel variance so upper Conformer LayerNorm cannot cancel it and directly
                # stresses both mean and std branches of Attentive Statistics Pooling (ASP).
                if valid_mask is not None:
                    vm_live = valid_mask.to(dtype=xs_blend.dtype)
                    denom_live = vm_live.sum(dim=1, keepdim=True).clamp(min=1.0)
                    mu_live = (xs_blend * vm_live).sum(dim=1, keepdim=True) / denom_live
                else:
                    mu_live = xs_blend.mean(dim=1, keepdim=True)
                xs_shifted = (
                    gamma.unsqueeze(1).to(dtype=mid_frames.dtype, device=device) * (xs_blend - mu_live)
                    + mu_live
                    + d_mu.unsqueeze(1).to(dtype=mid_frames.dtype, device=device)
                )
            else:
                xs_shifted = xs_blend + delta_sess.unsqueeze(1).to(dtype=mid_frames.dtype, device=device)
            if valid_mask is not None:
                xs_shifted = xs_shifted * valid_mask.to(dtype=xs_shifted.dtype)
            if prefix_out is not None and len(prefix_out) > 1:
                prefix_shifted = [_blend_layer(h, li) for li, h in enumerate(prefix_out[:-1])]
                out_dict: dict[str, object] = {"xs_shifted": xs_shifted, "prefix_shifted": prefix_shifted}
                if valid_lens is not None:
                    out_dict["valid_lengths"] = valid_lens
                return out_dict
            return xs_shifted - mid_frames

        with torch.no_grad():
            f_fp32 = mid_frames.detach().float()
            if self.affine_film:
                mu_c = f_fp32.mean(dim=1)
                log_std_c = f_fp32.std(dim=1, unbiased=False).clamp(min=1e-4).log()
                cond_s = torch.cat([mu_c, log_std_c], dim=-1)
            else:
                cond_s = f_fp32.mean(dim=1)  # (B, D)
            if self.p.mode == "cfm":
                mlp: _CondFlowMLP = self._runtime["cfm"]  # type: ignore[assignment]
                s_norm = (cond_s - st["s_mean"]) / st["s_std"]
                delta_sess = self._integrate_cfm(mlp, s_norm, st["d_std"], device)
            elif self.p.mode == "gaussian":
                z = torch.randn(bsz, self.stat_dim, device=device, dtype=torch.float32)
                delta_sess = z @ st["cov_chol"].t()
            else:
                bank = st["real_bank"]
                idx = torch.randint(0, len(bank), (bsz,), device=device)
                delta_sess = bank[idx]

            delta_sess = delta_sess * scale
            if self.p.apply_prob < 1.0:
                mask = (torch.rand(bsz, 1, device=device) < self.p.apply_prob).float()
                delta_sess = delta_sess * mask

            self._last_virt_meta = None
            feat_norm = float(mid_frames.detach().float().norm(dim=-1).mean().item())
            if self.affine_film:
                d_ch = mid_frames.shape[2]
                d_mu = delta_sess[:, :d_ch]
                clamp_lim = float(self.p.log_std_clamp)
                d_log_std = delta_sess[:, d_ch:].clamp(-clamp_lim, clamp_lim)
                gamma = torch.exp(d_log_std)
                shift_norm = float(d_mu.norm(dim=1).mean().item())
                self._last_metrics["film_gamma_mean"] = float(gamma.mean().item())
                self._last_metrics["film_gamma_std"] = float(gamma.std().item())
            else:
                shift_norm = float(delta_sess.norm(dim=1).mean().item())
            self._last_metrics["shift_norm"] = shift_norm
            self._last_metrics["feat_norm"] = feat_norm
            self._last_metrics["shift_to_feat_ratio"] = shift_norm / max(feat_norm, 1e-8)
            self._last_metrics["shift_scale_eff"] = float(scale)

        if self.affine_film:
            mu_live = mid_frames.mean(dim=1, keepdim=True)
            xs_shifted = (
                gamma.unsqueeze(1).to(dtype=mid_frames.dtype, device=device) * (mid_frames - mu_live)
                + mu_live
                + d_mu.unsqueeze(1).to(dtype=mid_frames.dtype, device=device)
            )
            if prefix_out is not None and len(prefix_out) > 1:
                return {"xs_shifted": xs_shifted, "prefix_shifted": list(prefix_out[:-1])}
            return xs_shifted - mid_frames
        return delta_sess.detach()

    def build_virtual_batch(
        self,
        shifted_emb: torch.Tensor,
        real_classifier_weights: torch.Tensor,
        *,
        log_metrics: bool = True,
    ) -> tuple[object, torch.Tensor]:
        """Build SyntheticBatch (for decoupled AM-Softmax) + cross-session pull loss for Layer-3 virtual speakers."""
        from caarma.components.base import SyntheticBatch

        assert self._last_virt_meta is not None
        k_virt = int(self._last_virt_meta["k_virt"].item())
        used = int(self._last_virt_meta["used"].item())
        m = int(self._last_virt_meta["m"].item())
        v_emb = shifted_emb[:used]  # (K_virt * M, D_emb)
        v_labels = torch.arange(k_virt, device=shifted_emb.device, dtype=torch.long).repeat_interleave(m)

        # Exact L2-normalized per-recording embeddings (K_virt, M, D_emb)
        v_unit = F.normalize(v_emb.float(), dim=1).view(k_virt, m, -1)
        proto = F.normalize(v_unit.detach().mean(dim=1), dim=1)  # (K_virt, D_emb)

        if log_metrics:
            # Average pairwise cross-session cosine across all distinct recordings of the same virtual speaker
            pair_vals = [
                (v_unit[:, r1] * v_unit[:, r2]).sum(dim=-1)
                for r1 in range(m)
                for r2 in range(r1 + 1, m)
            ]
            xvid_cos = torch.stack(pair_vals, dim=0).mean() if pair_vals else (v_unit[:, 0] * v_unit[:, 0]).sum(dim=-1).mean()
            with torch.no_grad():
                real_w = F.normalize(real_classifier_weights.detach().float().t(), dim=1)
                virt_to_real = float((proto @ real_w.t()).max(dim=1).values.mean().item())
                self._last_metrics["virt_xvid_cos"] = float(xvid_cos.item())
                self._last_metrics["virt_to_real_1nn"] = virt_to_real
                for k, v in self._last_metrics.items():
                    self._epoch_metrics_sum[k] = self._epoch_metrics_sum.get(k, 0.0) + v
                self._epoch_metrics_count += 1

        if self.p.cross_session_proto:
            # Leave-one-out L2-normalized cross-session prototypes (zero self-leakage):
            # When persistent_proto_mode == "ema_proto", blend/anchor each persistent virtual identity
            # against its cross-batch historical prototype _proto_bank[:, col] (updated in end_batch
            # after the optimizer step) and include other initialized virtual identities as persistent negatives.
            sum_all = v_unit.detach().sum(dim=1, keepdim=True)  # (K_virt, 1, D)
            loo_targets = F.normalize(sum_all - v_unit.detach(), dim=-1)  # (K_virt, M, D), explicit L2 norm

            cols_tensor = self._last_virt_meta.get("batch_cols")
            use_persistent_proto = (
                self.p.persistent_proto_mode == "ema_proto"
                and self._proto_bank is not None
                and self._proto_init is not None
                and cols_tensor is not None
                and len(cols_tensor) == k_virt
            )
            if use_persistent_proto:
                assert self._proto_bank is not None and self._proto_init is not None and cols_tensor is not None
                if self._proto_bank.device != shifted_emb.device:
                    self._proto_bank = self._proto_bank.to(device=shifted_emb.device)
                    self._proto_init = self._proto_init.to(device=shifted_emb.device)
                cols_list = [int(c) for c in cols_tensor.detach().cpu().tolist()]
                alpha = float(self.p.persistent_proto_alpha)
                n_max_cols = int(self._proto_bank.shape[1])

                # Map persistent IDs cleanly so duplicate batch columns never collide in softmax weights
                slot_indices: list[int] = []
                col_to_slot: dict[int, int] = {}
                slot_sources: list[list[int]] = []
                slot_cols: list[int] = []
                for k_i, col in enumerate(cols_list):
                    if 0 <= col < n_max_cols:
                        if col not in col_to_slot:
                            col_to_slot[col] = len(slot_sources)
                            slot_sources.append([])
                            slot_cols.append(col)
                        s_id = col_to_slot[col]
                        slot_sources[s_id].append(k_i)
                        slot_indices.append(s_id)
                    else:
                        s_id = len(slot_sources)
                        slot_sources.append([k_i])
                        slot_cols.append(-1)
                        slot_indices.append(s_id)

                eff_targets = loo_targets.clone()
                weight_cols_per_view: list[list[torch.Tensor]] = [[] for _ in range(m)]
                hits_proto = 0
                valid_cols_upd: list[int] = []
                valid_protos_upd: list[torch.Tensor] = []

                for s_id, col in enumerate(slot_cols):
                    rows = slot_sources[s_id]
                    is_init = col >= 0 and bool(self._proto_init[col].item())
                    if is_init:
                        hist_p = self._proto_bank[:, col].detach()  # strictly prior batches (zero self-leakage)
                        hits_proto += len(rows)
                        for k_i in rows:
                            eff_targets[k_i] = F.normalize(
                                (1.0 - alpha) * loo_targets[k_i] + alpha * hist_p.unsqueeze(0), dim=-1
                            )
                        for r in range(m):
                            if len(rows) == 1:
                                weight_cols_per_view[r].append(eff_targets[rows[0], r])
                            else:
                                weight_cols_per_view[r].append(hist_p)
                    else:
                        for r in range(m):
                            if len(rows) == 1:
                                weight_cols_per_view[r].append(loo_targets[rows[0], r])
                            else:
                                weight_cols_per_view[r].append(
                                    F.normalize(loo_targets[rows, r].mean(dim=0), dim=-1)
                                )
                    if col >= 0:
                        valid_cols_upd.append(col)
                        valid_protos_upd.append(F.normalize(proto[rows].mean(dim=0), dim=-1))

                if torch.is_grad_enabled() and log_metrics and valid_cols_upd:
                    self._pending_proto_updates.append((
                        torch.tensor(valid_cols_upd, device=shifted_emb.device, dtype=torch.long),
                        torch.stack(valid_protos_upd, dim=0).detach(),
                    ))

                if log_metrics:
                    self._last_metrics["persistent_proto_hit_frac"] = float(hits_proto) / float(max(1, k_virt))
                    self._last_metrics["persistent_proto_active_cols"] = float(self._proto_init.sum().item())

                neg_weights: torch.Tensor | None = None
                if self.p.persistent_negatives:
                    neg_mask = self._proto_init.clone()
                    for c in col_to_slot:
                        neg_mask[c] = False
                    if neg_mask.any():
                        neg_weights = self._proto_bank[:, neg_mask].detach()

                cross_cos = (v_unit * eff_targets).sum(dim=-1)
                inv_loss = (
                    float(self.p.invariance_weight) * (1.0 - cross_cos).mean()
                    if self.p.invariance_weight > 0.0
                    else shifted_emb.new_zeros(())
                )
                k_labels = torch.tensor(slot_indices, device=shifted_emb.device, dtype=torch.long)
                v_views = v_emb.view(k_virt, m, -1)
                batches = []
                for r in range(m):
                    cw_pos = torch.stack(weight_cols_per_view[r], dim=1)  # (D_emb, n_slots)
                    cw = torch.cat([cw_pos, neg_weights], dim=1) if neg_weights is not None else cw_pos
                    batches.append(
                        SyntheticBatch(
                            embeddings=v_views[:, r, :].contiguous(),
                            labels=k_labels,
                            class_weights=cw.contiguous().to(dtype=real_classifier_weights.dtype),
                        )
                    )
                return batches, inv_loss

            cross_cos = (v_unit * loo_targets).sum(dim=-1)  # (K_virt, M)
            inv_loss = (
                float(self.p.invariance_weight) * (1.0 - cross_cos).mean()
                if self.p.invariance_weight > 0.0
                else shifted_emb.new_zeros(())
            )
            k_labels = torch.arange(k_virt, device=shifted_emb.device, dtype=torch.long)
            v_views = v_emb.view(k_virt, m, -1)
            batches = [
                SyntheticBatch(
                    embeddings=v_views[:, r, :].contiguous(),
                    labels=k_labels,
                    class_weights=loo_targets[:, r, :].t().contiguous().to(dtype=real_classifier_weights.dtype),
                )
                for r in range(m)
            ]
            return batches, inv_loss

        # Legacy mean-centroid prototype path (cross_session_proto=False)
        intra_cos = (v_unit * proto.unsqueeze(1)).sum(dim=-1)  # (K_virt, M)
        inv_loss = (
            float(self.p.invariance_weight) * (1.0 - intra_cos).mean()
            if self.p.invariance_weight > 0.0
            else shifted_emb.new_zeros(())
        )
        syn_batch = SyntheticBatch(
            embeddings=v_emb,
            labels=v_labels,
            class_weights=proto.t().to(dtype=real_classifier_weights.dtype),
        )
        return syn_batch, inv_loss

    def invariance_loss(self, clean_emb: torch.Tensor, shifted_emb: torch.Tensor) -> torch.Tensor:
        """Stop-grad cross-session cosine invariance loss 1 - cos(sg(x_clean), x_shifted)."""
        cos = F.cosine_similarity(
            F.normalize(clean_emb.detach().float(), dim=1),
            F.normalize(shifted_emb.float(), dim=1),
            dim=1,
        )
        mean_cos = float(cos.detach().mean().item())
        self._last_metrics["clean_shifted_cos"] = mean_cos
        for k, v in self._last_metrics.items():
            self._epoch_metrics_sum[k] = self._epoch_metrics_sum.get(k, 0.0) + v
        self._epoch_metrics_count += 1
        if self.p.invariance_weight <= 0.0:
            return clean_emb.new_zeros(())
        return float(self.p.invariance_weight) * (1.0 - cos).mean()

    def generate(self, embeddings, labels, classifier_weights):
        return None

    def end_batch(self, main_update: bool = True) -> dict[str, float] | None:
        if not main_update:
            self._pending_proto_updates = []
            self._pending_fresh_sources = []
            return None
        if self._crp_state is not None and self._pending_fresh_sources:
            for key, spk_a, sid_a, p_spk, sid_b in self._pending_fresh_sources:
                self._crp_state._history_for(key, spk_a).append(sid_a)
                self._crp_state._history_for(key, p_spk).append(sid_b)
            self._pending_fresh_sources = []
        if self._proto_bank is not None and self._proto_init is not None and self._pending_proto_updates:
            dev = self._proto_bank.device
            d_emb, n_cols = int(self._proto_bank.shape[0]), int(self._proto_bank.shape[1])
            sum_vecs = torch.zeros(d_emb, n_cols, device=dev, dtype=torch.float32)
            counts = torch.zeros(n_cols, device=dev, dtype=torch.float32)
            for cols_t, protos_t in self._pending_proto_updates:
                c_dev = cols_t.to(device=dev)
                p_dev = protos_t.to(device=dev, dtype=torch.float32).t()
                sum_vecs.index_add_(1, c_dev, p_dev)
                counts.index_add_(0, c_dev, torch.ones(len(c_dev), device=dev, dtype=torch.float32))
            self._pending_proto_updates = []
            if dist.is_available() and dist.is_initialized():
                dist.all_reduce(sum_vecs, op=dist.ReduceOp.SUM)
                dist.all_reduce(counts, op=dist.ReduceOp.SUM)
            active = counts > 0
            if active.any():
                mean_new = F.normalize(sum_vecs[:, active] / counts[active].unsqueeze(0).clamp(min=1.0), dim=0)
                ema = float(self.p.persistent_proto_ema)
                was_init = self._proto_init[active]
                updated = torch.where(
                    was_init.unsqueeze(0),
                    F.normalize(ema * self._proto_bank[:, active] + (1.0 - ema) * mean_new, dim=0),
                    mean_new,
                )
                self._proto_bank[:, active] = updated
                self._proto_init[active] = True
        if self._crp_state is None or self._crp_pending_dev is None:
            return None
        stats = self._crp_state.synchronize_pending(self._crp_pending_dev)
        self._crp_pending_dev = None
        audit = self._crp_state.occupancy_audit()
        self._epoch_audit_latest = dict(audit)
        for k, v in audit.items():
            self._last_metrics[k] = float(v)
        return {**stats, **audit}

    def batch_metrics(self) -> dict[str, float] | None:
        return dict(self._last_metrics) if self._last_metrics else None

    def epoch_summary(self) -> dict | None:
        if self._epoch_metrics_count == 0 and not self._epoch_audit_latest:
            return None
        out = (
            {k: round(v / self._epoch_metrics_count, 5) for k, v in self._epoch_metrics_sum.items()}
            if self._epoch_metrics_count
            else {}
        )
        for k, v in self._epoch_audit_latest.items():
            out[k] = round(float(v), 5)
        return out
