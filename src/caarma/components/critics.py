"""critic slot: how realism of synthetic embeddings is enforced.

``hubert_mixup_d`` reproduces the 3.11 trainer (train_paper_aligned.py) exactly:
  * schedule "paired": every batch runs a D update then a G update ("source_state_machine" = the
    author's 5G:1D pre-training then alternating, helper/gan_controls.py);
  * D input = cat([unit(real), unit(fake)]), G input = cat([unit(fake), unit(real)]) - order kept;
  * reduction "sum" (3.11) or "mean" (the author's (a + b) / 2);
  * lambda_adv: dynamic (start 0.25, x1.1 if L_am/L_g > 1.5 capped at 0.01, x0.9 if < 0.5 floored at
    1e-4, value carried across batches under "paired"), or fixed; 5e-4 during source pre-training.

``redimnet_space`` keeps that schedule, loss and lambda_adv and replaces HuBERT: a small discriminator judges real
and synthetic embeddings after mapping both into a frozen ReDimNet2's speaker space.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Tuple

import torch
import torch.nn.functional as F

from caarma.components.base import RealismCritic
from caarma.registry import ConfigError, build, register


def _unit(x: torch.Tensor) -> torch.Tensor:
    return x / torch.norm(x, p=2, dim=1, keepdim=True).clamp(min=1e-12)


@dataclass(frozen=True)
class NoCriticParams:
    pass


@register("critic", "none")
class NoCritic(RealismCritic):
    Params = NoCriticParams
    active = False

    def __init__(self, params: NoCriticParams, **_):
        super().__init__()

    def updates(self, epoch, batch_idx):
        return ("g",)

    def adversarial_weight(self, epoch, real_loss, g_loss):
        return 0.0


@dataclass(frozen=True)
class HubertMixupParams:
    hubert_model_name: str = "facebook/hubert-large-ls960-ft"
    freeze_hubert: bool = False
    lr: float = 2e-4
    betas: Tuple[float, float] = (0.5, 0.999)
    schedule: str = "paired"                 # paired | source_state_machine
    pretrain_epochs: int = 15                # used by source_state_machine
    pretrain_g_steps: int = 5
    reduction: str = "sum"                   # sum (3.11 trainer) | mean (author's source)
    lambda_mode: str = "dynamic"             # dynamic | fixed
    lambda_init: float = 0.25
    lambda_floor: float = 1e-4
    lambda_cap: float = 0.01
    lambda_fixed: float = 0.05
    lambda_pretrain: float = 5e-4

    def check(self) -> None:
        if self.schedule not in ("paired", "source_state_machine"):
            raise ConfigError("critic/hubert_mixup_d: schedule must be paired or source_state_machine")
        if self.reduction not in ("sum", "mean") or self.lambda_mode not in ("dynamic", "fixed"):
            raise ConfigError("critic/hubert_mixup_d: reduction sum|mean, lambda_mode dynamic|fixed")
        if self.lr <= 0 or self.pretrain_g_steps < 1 or self.lambda_floor > self.lambda_cap:
            raise ConfigError("critic/hubert_mixup_d: lr > 0, pretrain_g_steps >= 1, lambda_floor <= lambda_cap")


@register("critic", "hubert_mixup_d")
class HubertMixupCritic(RealismCritic):
    """HuBERT mixup discriminator (model/discriminator_mix.py: MixupDiscriminator)."""

    Params = HubertMixupParams

    def __init__(self, params: HubertMixupParams, model_cache_dir: str = "", **_):
        super().__init__()
        from model.discriminator_mix import MixupDiscriminator
        self.p = params
        # from_pretrained returns HuBERT in eval mode; the 3.11 trainer trains the discriminator with its dropout
        # and layer-drop active (MixupDiscriminator(...).train()). Without this the D loss differs from step 0
        # (golden trace, job 24746473).
        self.net = MixupDiscriminator(hubert_model_name=params.hubert_model_name, cache_dir=model_cache_dir,
                                      freeze_hubert=params.freeze_hubert).train()
        self.lambda_adv = float(params.lambda_init)

    def updates(self, epoch, batch_idx):
        from helper.gan_controls import scheduled_updates
        return scheduled_updates(self.p.schedule, epoch, batch_idx,
                                 pretrain_epochs=self.p.pretrain_epochs, pretrain_g_steps=self.p.pretrain_g_steps)

    def _combine(self, a: torch.Tensor, b: torch.Tensor):
        n = a.size(0)
        preds = self.net(torch.cat([_unit(a), _unit(b)], dim=0))
        return preds[:n], preds[n:]

    def _reduce(self, first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
        return first + second if self.p.reduction == "sum" else (first + second) / 2

    def d_loss(self, real, fake):
        real_preds, fake_preds = self._combine(real, fake)
        return self._reduce(F.binary_cross_entropy_with_logits(real_preds, torch.ones_like(real_preds)),
                            F.binary_cross_entropy_with_logits(fake_preds, torch.zeros_like(fake_preds)))

    def g_loss(self, real, fake):
        fake_preds, real_preds = self._combine(fake, real)
        return self._reduce(F.binary_cross_entropy_with_logits(fake_preds, torch.ones_like(fake_preds)),
                            F.binary_cross_entropy_with_logits(real_preds, torch.zeros_like(real_preds)))

    def adversarial_weight(self, epoch, real_loss, g_loss):
        p = self.p
        if p.lambda_mode == "fixed":
            return p.lambda_fixed
        if p.schedule == "source_state_machine":
            if epoch <= p.pretrain_epochs:
                return p.lambda_pretrain
            self.lambda_adv = p.lambda_init      # the source resets before each dynamic G update
        ratio = float(real_loss.detach()) / (float(g_loss.detach()) + 1e-8)
        if ratio > 1.5:
            self.lambda_adv = min(self.lambda_adv * 1.1, p.lambda_cap)
        elif ratio < 0.5:
            self.lambda_adv = max(self.lambda_adv * 0.9, p.lambda_floor)
        return self.lambda_adv

    def optimizer(self, weight_decay: float) -> torch.optim.Optimizer:
        return torch.optim.AdamW(self.net.parameters(), lr=self.p.lr, weight_decay=weight_decay,
                                 betas=tuple(self.p.betas))

    def ddp_ignore(self, prefix: str) -> list:
        """Frozen HuBERT parameters and buffers that DDP must not sync."""
        if not self.p.freeze_hubert:
            return []
        hub = self.net.hubert
        return [f"{prefix}.net.hubert.{n}" for n, _ in hub.named_parameters()] + \
               [f"{prefix}.net.hubert.{n}" for n, _ in hub.named_buffers()]


@dataclass(frozen=True)
class ReDimNetSpaceParams:
    teacher: Dict[str, Any] = field(default_factory=dict)   # encoder/redimnet2 params ({} = B6 Vox2-LM); frozen
    hidden: int = 512                        # discriminator width
    bridge_weight: float = 1.0               # weight of the bridge's fit to the teacher, in the critic's update
    lr: float = 2e-4
    betas: Tuple[float, float] = (0.5, 0.999)
    schedule: str = "paired"
    pretrain_epochs: int = 15
    pretrain_g_steps: int = 5
    reduction: str = "sum"
    lambda_mode: str = "dynamic"
    lambda_init: float = 0.25
    lambda_floor: float = 1e-4
    lambda_cap: float = 0.01
    lambda_fixed: float = 0.05
    lambda_pretrain: float = 5e-4

    def check(self) -> None:
        where = "critic/redimnet_space: "
        if self.schedule not in ("paired", "source_state_machine"):
            raise ConfigError(where + "schedule must be paired or source_state_machine")
        if self.reduction not in ("sum", "mean") or self.lambda_mode not in ("dynamic", "fixed"):
            raise ConfigError(where + "reduction sum|mean, lambda_mode dynamic|fixed")
        if self.lr <= 0 or self.pretrain_g_steps < 1 or self.lambda_floor > self.lambda_cap:
            raise ConfigError(where + "lr > 0, pretrain_g_steps >= 1, lambda_floor <= lambda_cap")
        if self.hidden < 1 or self.bridge_weight <= 0:
            raise ConfigError(where + "hidden >= 1 and bridge_weight > 0")
        if {"mode", "output_head"} & set(self.teacher):
            raise ConfigError(where + "the teacher is always frozen and has no output head")


@register("critic", "redimnet_space")
class ReDimNetSpaceCritic(HubertMixupCritic):
    """Realism judged in a strong, fixed speaker space (replaces HuBERT, which only ever sees one embedding token).

        real audio -> frozen ReDimNet2 -> t            (target of the bridge)
        real embedding s, synthetic embedding -> bridge (linear) -> small discriminator -> real / fake

    Critic update: the discriminator's BCE (its gradient stops at the bridge output) + bridge_weight *
    (1 - cos(bridge(s), t)).
    The bridge learns only from real pairs, and neither loss reaches our encoder, so the encoder is not distilled.
    Real and synthetic embeddings pass through the same bridge, so its errors alone do not tell them apart.
    Main update: the 3.11 adversarial loss, through the bridge, to whichever embeddings carry a gradient.

    The generator's samples must carry a gradient (midpoint, distribution, borrowed variation). Realism alone rewards
    copying real speakers: check novelty (distance to the nearest real speaker) on every run. The teacher was trained
    on VoxCeleb2, so results are not comparable with Vox1-only runs without saying so."""

    Params = ReDimNetSpaceParams
    eval_prefixes = ("teacher.net",)

    def __init__(self, params: ReDimNetSpaceParams, embedding_dim: int = 192, model_cache_dir: str = "", **_):
        RealismCritic.__init__(self)
        self.p = params
        with torch.random.fork_rng(devices=[]):
            self.teacher = build("encoder", "redimnet2", {**params.teacher, "mode": "frozen"},
                                 model_cache_dir=model_cache_dir)
            dim = self.teacher.embedding_dim
            self.bridge = torch.nn.Linear(int(embedding_dim), dim)
            self.net = torch.nn.Sequential(torch.nn.Linear(dim, params.hidden), torch.nn.LeakyReLU(0.2),
                                           torch.nn.Linear(params.hidden, params.hidden), torch.nn.LeakyReLU(0.2),
                                           torch.nn.Linear(params.hidden, 1))
        self.lambda_adv = float(params.lambda_init)
        self._waveform = None
        self._stats = None

    def begin_batch(self, waveform):
        self._waveform = waveform

    def stats(self):
        return self._stats

    def _to_space(self, x):
        return _unit(self.bridge(_unit(x)).float())

    def _combine(self, a, b):
        n = a.size(0)
        preds = self.net(self._to_space(torch.cat([a, b], dim=0)))
        return preds[:n], preds[n:]

    def d_loss(self, real, fake):
        if self._waveform is None:
            raise RuntimeError("critic/redimnet_space: begin_batch(waveform) was not called")
        real, fake = real.detach(), fake.detach()
        with torch.no_grad(), torch.autocast(device_type=real.device.type, enabled=False):
            target = _unit(self.teacher(self._waveform.float()))
        points = self._to_space(torch.cat([real, fake], dim=0))
        cosine = (points[: len(real)] * target).sum(1).mean()
        preds = self.net(points.detach())
        real_preds, fake_preds = preds[: len(real)], preds[len(real):]
        loss = self._reduce(F.binary_cross_entropy_with_logits(real_preds, torch.ones_like(real_preds)),
                            F.binary_cross_entropy_with_logits(fake_preds, torch.zeros_like(fake_preds)))
        self._stats = {"bridge_cosine": float(cosine.detach()),
                       "real_correct": float((real_preds.detach() > 0).float().mean()),
                       "fake_correct": float((fake_preds.detach() < 0).float().mean())}
        return loss + self.p.bridge_weight * (1.0 - cosine)

    def optimizer(self, weight_decay: float) -> torch.optim.Optimizer:
        params = [*self.bridge.parameters(), *self.net.parameters()]
        return torch.optim.AdamW(params, lr=self.p.lr, weight_decay=weight_decay, betas=tuple(self.p.betas))

    def ddp_ignore(self, prefix: str) -> list:
        return [f"{prefix}.teacher.{n}" for n, _ in self.teacher.named_parameters()] + \
               [f"{prefix}.teacher.{n}" for n, _ in self.teacher.named_buffers()]


@dataclass(frozen=True)
class ProjectionMLPParams:
    hidden: int = 256
    dropout: float = 0.1
    lr: float = 2e-3                          # 10x higher than HuBERT's 2e-4 (scratch MLP, not 315M pretrained)
    betas: Tuple[float, float] = (0.5, 0.999)
    schedule: str = "paired"
    pretrain_epochs: int = 15
    pretrain_g_steps: int = 5
    reduction: str = "mean"
    g_mode: str = "fake_only"                 # fake_only (clean non-saturating GAN) | paired
    lambda_mode: str = "dynamic"
    lambda_init: float = 0.05
    lambda_floor: float = 1e-4
    lambda_cap: float = 0.05
    lambda_fixed: float = 0.02
    lambda_pretrain: float = 5e-4
    init_logit_scale: float = 4.0

    def check(self) -> None:
        if self.hidden < 16 or not 0.0 <= self.dropout < 0.9:
            raise ConfigError("critic/projection_mlp_d: hidden >= 16 and 0 <= dropout < 0.9")
        if self.schedule not in ("paired", "source_state_machine"):
            raise ConfigError("critic/projection_mlp_d: schedule must be paired or source_state_machine")
        if self.reduction not in ("sum", "mean") or self.g_mode not in ("fake_only", "paired"):
            raise ConfigError("critic/projection_mlp_d: invalid reduction or g_mode")
        if self.lambda_mode not in ("dynamic", "fixed"):
            raise ConfigError("critic/projection_mlp_d: lambda_mode must be dynamic or fixed")
        if self.lr <= 0 or self.lambda_floor > self.lambda_cap or self.init_logit_scale <= 0:
            raise ConfigError("critic/projection_mlp_d: invalid lr, lambda bounds, or init_logit_scale")


@register("critic", "projection_mlp_d")
class ProjectionMLPCritic(HubertMixupCritic):
    """Fixed conditional Projection MLP discriminator (resolves the dead 2*ln(2) Projection-D bug).

    Three root-cause fixes over the archived 3.028 ProjectionDiscriminator:
      1. Replaces the single spectral-norm linear bottleneck + 1/sqrt(128) projection squashing
         (which capped projection logits at ~0.04 on unit vectors) with a 2-layer LayerNorm residual MLP
         over explicit spherical relation features [u_x, u_q, u_x - u_q, u_x * u_q] plus a learnable-scale
         cosine projection head.
      2. Uses a proper scratch-MLP learning rate (default 2e-3 instead of HuBERT's 2e-4).
      3. Logs live real_correct / fake_correct / logit_gap diagnostics every D step so training health is visible.
    """

    Params = ProjectionMLPParams
    requires_condition = True

    def __init__(self, params: ProjectionMLPParams, embedding_dim: int = 192, **_):
        RealismCritic.__init__(self)
        self.p = params
        d = int(embedding_dim)
        h = int(params.hidden)
        with torch.random.fork_rng(devices=[]):
            self.embed_in = torch.nn.Sequential(
                torch.nn.Linear(d * 4, h),
                torch.nn.LayerNorm(h),
                torch.nn.LeakyReLU(0.2),
            )
            self.res_block = torch.nn.Sequential(
                torch.nn.Linear(h, h),
                torch.nn.LayerNorm(h),
                torch.nn.LeakyReLU(0.2),
                torch.nn.Dropout(params.dropout),
                torch.nn.Linear(h, h),
                torch.nn.LayerNorm(h),
            )
            self.head = torch.nn.Linear(h, 1)
            self.cond_proj = torch.nn.Sequential(
                torch.nn.Linear(d, h),
                torch.nn.LayerNorm(h),
                torch.nn.LeakyReLU(0.2),
                torch.nn.Linear(h, h),
            )
            self.logit_scale = torch.nn.Parameter(torch.tensor(float(params.init_logit_scale)))
        self.lambda_adv = float(params.lambda_init)
        self._conditions: tuple[torch.Tensor, torch.Tensor] | None = None
        self._stats: dict[str, float] | None = None

    def set_conditions(self, real_cond: torch.Tensor, fake_cond: torch.Tensor) -> None:
        self._conditions = (real_cond.detach(), fake_cond.detach())

    def stats(self):
        return self._stats

    def _score(self, emb: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        ux = _unit(emb.float())
        uq = _unit(cond.float())
        feats = torch.cat([ux, uq, ux - uq, ux * uq], dim=1)
        h0 = self.embed_in(feats)
        phi = F.leaky_relu(h0 + self.res_block(h0), 0.2)
        psi = self.cond_proj(uq)
        scale = self.logit_scale.float().clamp(0.5, 20.0)
        proj = scale * (_unit(phi) * _unit(psi)).sum(dim=1, keepdim=True)
        return self.head(phi) + proj

    def _get_conditions(self, real: torch.Tensor, fake: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self._conditions is None:
            return real.detach(), fake.detach()
        return self._conditions

    def d_loss(self, real: torch.Tensor, fake: torch.Tensor) -> torch.Tensor:
        real_c, fake_c = self._get_conditions(real, fake)
        with torch.autocast(device_type=real.device.type, enabled=False):
            real_preds = self._score(real.detach(), real_c)
            fake_preds = self._score(fake.detach(), fake_c)
            loss_r = F.binary_cross_entropy_with_logits(real_preds, torch.ones_like(real_preds))
            loss_f = F.binary_cross_entropy_with_logits(fake_preds, torch.zeros_like(fake_preds))
            loss = self._reduce(loss_r, loss_f)
        self._stats = {
            "real_correct": float((real_preds.detach() > 0).float().mean()),
            "fake_correct": float((fake_preds.detach() < 0).float().mean()),
            "logit_gap": float((real_preds.detach().mean() - fake_preds.detach().mean()).item()),
            "logit_scale": float(self.logit_scale.detach().clamp(0.5, 20.0).item()),
        }
        return loss

    def g_loss(self, real: torch.Tensor, fake: torch.Tensor) -> torch.Tensor:
        real_c, fake_c = self._get_conditions(real, fake)
        with torch.autocast(device_type=real.device.type, enabled=False):
            fake_preds = self._score(fake, fake_c)
            loss_f = F.binary_cross_entropy_with_logits(fake_preds, torch.ones_like(fake_preds))
            if self.p.g_mode == "fake_only":
                return loss_f
            real_preds = self._score(real, real_c)
            loss_r = F.binary_cross_entropy_with_logits(real_preds, torch.zeros_like(real_preds))
            return self._reduce(loss_f, loss_r)

    def optimizer(self, weight_decay: float) -> torch.optim.Optimizer:
        return torch.optim.AdamW(self.parameters(), lr=self.p.lr, weight_decay=weight_decay,
                                 betas=tuple(self.p.betas))

    def ddp_ignore(self, prefix: str) -> list:
        return []
