"""Slot interfaces. The trainer talks only to these; implementations live in sibling modules.

Training step contract (one batch):
    features   : waveform (B, T)           -> features
    encoder    : features                  -> embeddings (B, D)
    loss       : embeddings, labels        -> real loss            (holds the class weights W)
    generator  : embeddings, labels, W     -> SyntheticBatch | None
    loss       : SyntheticBatch            -> synthetic loss       (weighted by synthetic.weight)
    critic     : real, synthetic           -> discriminator / adversarial losses and its own optimiser
    structure  : embeddings, labels        -> structure loss       (0 when "none")
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
from torch import nn


@dataclass
class SyntheticBatch:
    embeddings: torch.Tensor      # (N, D) synthetic samples
    labels: torch.Tensor          # (N,) index into class_weights columns
    class_weights: torch.Tensor   # (D, C) one column per synthetic class


class FeatureExtractor(nn.Module):
    def forward(self, waveform: torch.Tensor) -> torch.Tensor:  # pragma: no cover - interface
        raise NotImplementedError


class SpeakerEncoder(nn.Module):
    embedding_dim: int

    def forward(self, features: torch.Tensor) -> torch.Tensor:  # pragma: no cover - interface
        raise NotImplementedError


class SpeakerLoss(nn.Module):
    """Classification loss over speakers. ``W`` (D, num_speakers) is the real class weight matrix."""

    W: nn.Parameter

    def real(self, embeddings: torch.Tensor, labels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (loss, top-1 accuracy) on real speakers."""
        raise NotImplementedError  # pragma: no cover

    def synthetic(self, batch: SyntheticBatch) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (loss, top-1 accuracy) on a synthetic batch against its own class weights."""
        raise NotImplementedError  # pragma: no cover


class SyntheticGenerator(nn.Module):
    """Makes synthetic speakers. ``None`` means no synthetic loss this step."""

    def generate(self, embeddings: torch.Tensor, labels: torch.Tensor,
                 class_weights: torch.Tensor) -> Optional[SyntheticBatch]:
        raise NotImplementedError  # pragma: no cover


class RealismCritic(nn.Module):
    """Judges whether synthetic embeddings look real. Owns its optimiser settings and update schedule."""

    active: bool = True

    def updates(self, epoch: int, batch_idx: int) -> Tuple[str, ...]:
        """Which updates to run this batch: any of 'd' (critic) and 'g' (encoder + losses)."""
        raise NotImplementedError  # pragma: no cover

    def d_loss(self, real: torch.Tensor, fake: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError  # pragma: no cover

    def g_loss(self, real: torch.Tensor, fake: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError  # pragma: no cover

    def adversarial_weight(self, epoch: int, real_loss: torch.Tensor, g_loss: torch.Tensor) -> float:
        raise NotImplementedError  # pragma: no cover


class StructureLoss(nn.Module):
    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError  # pragma: no cover
