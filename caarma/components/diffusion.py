"""generator/repulsor_diffusion: ParamRepulsor placement + diffusion-generated utterances (v5 source arm, maths unchanged
in criterion/repulsor_diffusion_generator.py), through the trainer's fit-at-epoch hook.

Before fit_epoch: the midpoint. At fit_epoch: a DDPM over within-speaker residuals r = unit(x) - unit(W_k), conditioned on
unit(W_k), is fitted on the run's own training embeddings (rank 0, held-out share kept for a realism record), its
weights broadcast to every rank and frozen. Afterwards each synthetic speaker is placed by the ParamRepulsor loss from
the midpoint direction and its samples are placement + diffusion residuals. Every correction is detached: gradients
reach the encoder and W through exactly the midpoint path (see the module docstring there).

This is the identity-and-utterance generator of the 4 Nov plan. A diffusion that creates new identities in the gaps
(CRP tables) will be a separate generator once its formulation is settled.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from caarma.components.base import SyntheticBatch, SyntheticGenerator
from caarma.registry import ConfigError, register


@dataclass(frozen=True)
class RepulsorDiffusionParams:
    fit_epoch: int = 16
    placement_steps: int = 100
    placement_lr: float = 0.01
    iterations: int = 4000          # DDPM training iterations at fit_epoch
    batch: int = 2048
    lr: float = 1e-3
    hidden: int = 512
    seed: int = 42
    held_out: float = 0.02

    def check(self) -> None:
        if self.fit_epoch < 0 or self.placement_steps < 0 or self.iterations < 1 or self.batch < 2:
            raise ConfigError("generator/repulsor_diffusion: fit_epoch >= 0, placement_steps >= 0, "
                              "iterations >= 1, batch >= 2")
        if self.lr <= 0 or self.placement_lr <= 0 or not 0 <= self.held_out < 0.5:
            raise ConfigError("generator/repulsor_diffusion: positive learning rates, 0 <= held_out < 0.5")


@register("generator", "repulsor_diffusion")
class RepulsorDiffusion(SyntheticGenerator):
    Params = RepulsorDiffusionParams

    def __init__(self, params: RepulsorDiffusionParams, embedding_dim: int = 192, **_):
        super().__init__()
        from criterion.repulsor_diffusion_generator import RepulsorDiffusionGenerator
        self.p = params
        self.fit_epoch = params.fit_epoch
        self.dim = int(embedding_dim)
        self.impl = RepulsorDiffusionGenerator(steps=params.placement_steps, lr=params.placement_lr)
        self._diffusion = []        # kept out of the module tree: not a parameter of the task, not in its optimiser

    def begin_batch(self, epoch, batch_idx, rank, batch=None):
        self.impl.seed_batch(epoch, batch_idx, rank)

    def generate(self, embeddings, labels, class_weights):
        x, y, w = self.impl(embeddings, class_weights, labels)
        return SyntheticBatch(embeddings=x, labels=y, class_weights=w)

    def fit(self, units, labels, class_directions):
        from criterion.repulsor_diffusion_generator import fit_diffusion
        cond = class_directions[labels]
        residual = units - cond
        order = torch.randperm(len(units), generator=torch.Generator().manual_seed(self.p.seed)).to(units.device)
        cut = int(self.p.held_out * len(order))
        held, used = order[:cut], order[cut:]
        model, curve = fit_diffusion(residual[used], cond[used], self.p.iterations, self.p.batch, self.p.lr,
                                     self.p.seed, self.p.hidden)
        record = {"loss_curve": curve, "scale": float(model.scale), "fit_rows": int(len(used))}
        if cut:
            fake = model.sample(cond[held], torch.Generator(device=units.device).manual_seed(1))
            record["held_out"] = {"rows": int(cut),
                                  "residual_norm_real": float(residual[held].norm(dim=1).median()),
                                  "residual_norm_generated": float(fake.norm(dim=1).median())}
        return {k: v.detach() for k, v in model.state_dict().items()}, record

    def _model(self, device):
        from criterion.repulsor_diffusion_generator import ResidualDiffusion
        return ResidualDiffusion(self.dim, self.p.hidden).to(device)

    def empty_state(self, dim, num_speakers, device):
        return {k: torch.zeros_like(v) for k, v in self._model(device).state_dict().items()}

    def load_state(self, state):
        device = next(iter(state.values())).device
        model = self._model(device)
        model.load_state_dict(state)
        model.eval().requires_grad_(False)
        if not all(torch.isfinite(t).all() for t in model.state_dict().values()):
            raise RuntimeError("non-finite diffusion weights")
        self._diffusion[:] = [model]
        self.impl.activate(model)

    def state_tensors(self):
        if not self._diffusion:
            return None
        return {k: v.detach().cpu() for k, v in self._diffusion[0].state_dict().items()}

    def epoch_summary(self):
        if not self.impl.active:
            return None
        summary = self.impl.summary()
        self.impl.reset_stats()
        return summary
