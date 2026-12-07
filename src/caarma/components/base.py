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

    def shared(self, embeddings: torch.Tensor, labels: torch.Tensor,
               batch: SyntheticBatch, *, decouple_real: bool = False) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Shared softmax over real + synthetic classes: (real-row loss, synthetic-row loss, real top-1 accuracy).

        When ``decouple_real=True``, real rows see ONLY real class weights in their softmax denominator while
        synthetic rows still see the full shared ``[real | virtual]`` denominator.
        """
        raise NotImplementedError  # pragma: no cover


class SyntheticGenerator(nn.Module):
    """Makes synthetic speakers. ``None`` means no synthetic loss this step.

    Optional mid-run fitting (used by generators fitted on the run's own embeddings, e.g. ``distribution``, later
    diffusion): set ``fit_epoch``; at the start of that epoch the trainer embeds every training utterance (eval mode,
    training crop), gathers them from all ranks, calls ``fit`` on rank 0, broadcasts the returned tensors (keys
    sorted; ``empty_state`` gives the shapes on the other ranks) and calls ``load_state`` everywhere. The state is
    saved in checkpoints (``state_tensors``) and restored on resume.

    Per-batch lifecycle (used by stateful generators such as ``crp``): ``on_epoch_start`` before an epoch,
    ``begin_batch`` before the batch's first update (it receives the loader batch, e.g. file paths), ``generate``
    once per update (D and G of the same batch may share one plan), ``end_batch`` after the batch with whether a
    main (G) update ran. ``checkpoint_state`` / ``restore_checkpoint_state`` carry any picklable state.
    """

    fit_epoch: Optional[int] = None
    # True when samples and class weights are detached: in a separate softmax they would train nothing, so the
    # trainer refuses to build the task without synthetic.shared_softmax.
    needs_shared_softmax: bool = False

    def connect(self, structure: "StructureLoss") -> None:
        """Called once after every component is built, for generators that use the structure loss's map. Do not
        register the structure as a submodule (keep it in a tuple): the task already owns it."""

    def auxiliary_loss(self, embeddings: torch.Tensor, labels: torch.Tensor,
                       class_weights: torch.Tensor) -> Optional[torch.Tensor]:
        """A loss trained together with the encoder (e.g. a diffusion loss), already weighted; None = nothing."""
        return None

    def generate(self, embeddings: torch.Tensor, labels: torch.Tensor,
                 class_weights: torch.Tensor) -> Optional[SyntheticBatch]:
        raise NotImplementedError  # pragma: no cover

    def on_epoch_start(self, epoch: int, class_weights: torch.Tensor) -> None:
        """Called at the start of every training epoch (after any fit)."""

    def begin_batch(self, epoch: int, batch_idx: int, rank: int, batch: Optional[dict] = None) -> None:
        """Seed per-batch randomness so every rank and every rerun draws the same samples."""

    def end_batch(self, main_update: bool) -> Optional[dict]:
        """Close the batch; return JSON-able stats to log, or None."""
        return None

    def checkpoint_state(self):
        return self.state_tensors()

    def restore_checkpoint_state(self, state, device) -> None:
        self.load_state({k: v.to(device) for k, v in state.items()})

    def fit(self, units: torch.Tensor, labels: torch.Tensor, class_directions: torch.Tensor) -> Tuple[dict, dict]:
        """Rank 0 only: return (state tensors, JSON-able record)."""
        raise NotImplementedError  # pragma: no cover

    def empty_state(self, dim: int, num_speakers: int, device) -> dict:
        raise NotImplementedError  # pragma: no cover

    def load_state(self, state: dict) -> None:
        raise NotImplementedError  # pragma: no cover

    def state_tensors(self) -> Optional[dict]:
        return None

    def epoch_summary(self) -> Optional[dict]:
        return None


class RealismCritic(nn.Module):
    """Judges whether synthetic embeddings look real. Owns its optimiser settings and update schedule."""

    active: bool = True
    # Submodules that stay in eval mode while the task trains (e.g. a frozen teacher); checked by the trainer.
    eval_prefixes: Tuple[str, ...] = ()

    def begin_batch(self, waveform: torch.Tensor) -> None:
        """Called once per training batch before any update, for critics that also need the real audio."""

    def stats(self) -> Optional[dict]:
        """Numbers about the last critic update to log; None = nothing."""
        return None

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

    def stats(self) -> Optional[dict]:
        """Numbers about the last call to log (e.g. the share of anchors that had a neighbour); None = nothing."""
        return None
