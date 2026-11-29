"""critic slot: how realism of synthetic embeddings is enforced.

``hubert_mixup_d`` reproduces the 3.11 trainer (train_paper_aligned.py) exactly:
  * schedule "paired": every batch runs a D update then a G update ("source_state_machine" = the
    author's 5G:1D pre-training then alternating, helper/gan_controls.py);
  * D input = cat([unit(real), unit(fake)]), G input = cat([unit(fake), unit(real)]) - order kept;
  * reduction "sum" (3.11) or "mean" (the author's (a + b) / 2);
  * lambda_adv: dynamic (start 0.25, x1.1 if L_am/L_g > 1.5 capped at 0.01, x0.9 if < 0.5 floored at
    1e-4, value carried across batches under "paired"), or fixed; 5e-4 during source pre-training.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn.functional as F
from torch import nn

from caarma.components.base import RealismCritic
from caarma.registry import ConfigError, register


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
