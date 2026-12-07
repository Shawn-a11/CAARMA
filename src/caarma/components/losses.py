"""loss slot.

AM-Softmax with the exact arithmetic of criterion/amsoftmax_mix_gan.py, minus the mixup it used to
run internally (that is now the generator slot). One fix: the old build_criterion passed ``m=``/``s=``
while the class read ``margin``/``scale``, so ``am_margin``/``am_scale`` in configs were silently
ignored (the defaults 0.2 / 30 were always used). Here margin and scale are real, validated params.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from caarma.components.base import SpeakerLoss, SyntheticBatch
from caarma.registry import ConfigError, register


@dataclass(frozen=True)
class AMSoftmaxParams:
    margin: float = 0.2
    scale: float = 30.0

    def check(self) -> None:
        if not 0 <= self.margin < 1 or self.scale <= 0:
            raise ConfigError("loss/am_softmax: 0 <= margin < 1 and scale > 0")


def _am_logits(x: torch.Tensor, w: torch.Tensor, labels: torch.Tensor, margin: float, scale: float):
    x_norm = x / torch.norm(x, p=2, dim=1, keepdim=True).clamp(min=1e-12)
    w_norm = w / torch.norm(w, p=2, dim=0, keepdim=True).clamp(min=1e-12)
    cos = x_norm @ w_norm
    # The margin tensor is fp32 even under fp16 autocast, as in amsoftmax_mix_gan (cos - delta then runs in fp32).
    delta = torch.zeros(cos.shape, device=cos.device, dtype=torch.float32).scatter_(1, labels.view(-1, 1), margin)
    return scale * (cos - delta)


def _top1(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    return (logits.detach().argmax(1) == labels).float().mean() * 100.0


@register("loss", "am_softmax")
class AMSoftmax(SpeakerLoss):
    Params = AMSoftmaxParams

    def __init__(self, params: AMSoftmaxParams, embedding_dim: int, num_speakers: int, **_):
        super().__init__()
        self.margin, self.scale = float(params.margin), float(params.scale)
        self.W = nn.Parameter(torch.randn(embedding_dim, num_speakers))
        nn.init.xavier_normal_(self.W, gain=1)

    def real(self, embeddings, labels):
        logits = _am_logits(embeddings, self.W, labels, self.margin, self.scale)
        return F.cross_entropy(logits, labels), _top1(logits, labels)

    def synthetic(self, batch: SyntheticBatch):
        logits = _am_logits(batch.embeddings, batch.class_weights.to(batch.embeddings.device),
                            batch.labels, self.margin, self.scale)
        return F.cross_entropy(logits, batch.labels), _top1(logits, batch.labels)

    def shared(self, embeddings, labels, batch: SyntheticBatch, *, decouple_real: bool = False):
        """One softmax over [real classes | this batch's synthetic classes] (MemVir-style virtual classes).

        When ``decouple_real=False`` (coupled), real rows also see synthetic columns as negatives.
        When ``decouple_real=True`` (decoupled), real rows use only the real-speaker denominator ``self.W``
        while synthetic rows are still classified against ``[self.W | batch.class_weights]``.
        Returns (real-row loss, synthetic-row loss, real-row top-1 accuracy).
        """
        weights = torch.cat([self.W, batch.class_weights.to(self.W.device, self.W.dtype)], dim=1)
        real_weights = self.W if decouple_real else weights
        real_logits = _am_logits(embeddings, real_weights, labels, self.margin, self.scale)
        syn_labels = batch.labels + self.W.shape[1]
        syn_logits = _am_logits(batch.embeddings, weights, syn_labels, self.margin, self.scale)
        return (F.cross_entropy(real_logits, labels), F.cross_entropy(syn_logits, syn_labels),
                _top1(real_logits, labels))
