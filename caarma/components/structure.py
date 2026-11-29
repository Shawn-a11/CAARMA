"""structure slot: losses on the geometry of the embedding space (PaCMAP / ParamRepulsor go here)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch

from caarma.components.base import StructureLoss
from caarma.registry import register


@dataclass(frozen=True)
class NoStructureParams:
    pass


@register("structure", "none")
class NoStructure(StructureLoss):
    Params = NoStructureParams

    def __init__(self, params: NoStructureParams, **_):
        super().__init__()

    def forward(self, embeddings, labels):
        return embeddings.new_zeros(())


@dataclass(frozen=True)
class PaCMAPParams:
    variant: str = "pacmap"        # pacmap: PaCMAP's three-phase loss | repulsor: ParamRepulsor final phase
                                   #   (mid-near pairs are hard negatives with a negative weight)
    weight: float = 1.0            # multiplier of the whole structure loss in the total loss
    scale: float = 1.0             # embeddings are unit-normalised, then scaled, before d2 = |y_i - y_j|^2 + 1
    neighbours: int = 3            # NB pairs per anchor: nearest same-speaker utterances in the batch
    mid_near: int = 2              # MN pairs per anchor (pacmap: 2nd nearest of 6 random others; repulsor: nearest
                                   #   other-speaker utterances = hard negatives)
    further: int = 6               # FP pairs per anchor: random other-speaker utterances
    phase_epochs: Tuple[int, int] = (10, 20)  # pacmap phases: [0, p1) w_MN 1000 -> 3, w_NB 2; [p1, p2) w_MN 3, w_NB 3; then 0, 1
    seed: int = 0

    def check(self) -> None:
        from caarma.registry import ConfigError
        if self.variant not in ("pacmap", "repulsor"):
            raise ConfigError("structure/pacmap: variant must be pacmap or repulsor")
        if self.weight < 0 or self.scale <= 0 or min(self.neighbours, self.mid_near, self.further) < 0:
            raise ConfigError("structure/pacmap: weight >= 0, scale > 0, pair counts >= 0")
        if len(self.phase_epochs) != 2 or not 0 <= self.phase_epochs[0] <= self.phase_epochs[1]:
            raise ConfigError("structure/pacmap: phase_epochs = [p1, p2] with 0 <= p1 <= p2")


@register("structure", "pacmap")
class PaCMAPStructure(StructureLoss):
    """PaCMAP / ParamRepulsor pair loss on the batch embeddings (terms as in criterion/repulsor_diffusion_generator.py
    repulsor_loss): w_NB * d2/(c_NB + d2) + w_FP * c_FP/(c_FP + d2) + w_MN * d2/(c_MN + d2), averaged per pair type.
    Neighbours are same-speaker utterances (the labels are known); all random draws use the component's own
    generator, so the run's other random streams are untouched."""

    Params = PaCMAPParams

    def __init__(self, params: PaCMAPParams, **_):
        super().__init__()
        self.p = params
        self.epoch = 0
        self.calls = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def weights(self):
        p = self.p
        if p.variant == "repulsor":
            return (1.0, 8.0, -12.0), (10.0, 1.0, 1.0)
        p1, p2 = p.phase_epochs
        if self.epoch < p1:
            w_mn = 1000.0 + (3.0 - 1000.0) * (self.epoch / max(1, p1))
            return (2.0, 1.0, w_mn), (10.0, 1.0, 10000.0)
        if self.epoch < p2:
            return (3.0, 1.0, 3.0), (10.0, 1.0, 10000.0)
        return (1.0, 1.0, 0.0), (10.0, 1.0, 10000.0)

    def forward(self, embeddings, labels):
        p = self.p
        if p.weight == 0:
            return embeddings.new_zeros(())
        y = p.scale * torch.nn.functional.normalize(embeddings.float(), dim=1)
        n = y.shape[0]
        d2 = torch.cdist(y, y).pow(2) + 1.0
        same = labels[:, None] == labels[None, :]
        eye = torch.eye(n, dtype=torch.bool, device=y.device)
        positive, negative = same & ~eye, ~same
        g = torch.Generator(device=y.device).manual_seed(p.seed * 1_000_003 + self.calls)
        self.calls += 1
        (w_nb, w_fp, w_mn), (c_nb, c_fp, c_mn) = self.weights()

        def pick(mask, k, order):
            """k columns per row among mask, by ascending `order` (inf outside the mask); rows with none -> empty."""
            if k == 0:
                return None
            score = torch.where(mask, order, torch.full_like(order, float("inf")))
            idx = score.argsort(dim=1)[:, :k]
            ok = torch.gather(mask, 1, idx)
            return idx, ok

        def mean_term(idx_ok, fn):
            if idx_ok is None:
                return None
            idx, ok = idx_ok
            if not ok.any():
                return None
            values = fn(torch.gather(d2, 1, idx))
            return values[ok].mean()

        rand = torch.rand(n, n, generator=g, device=y.device)
        nb = mean_term(pick(positive, p.neighbours, d2), lambda a: a / (c_nb + a))
        fp = mean_term(pick(negative, p.further, rand), lambda f: c_fp / (c_fp + f))
        if p.variant == "repulsor":
            mn_pairs = pick(negative, p.mid_near, d2)                     # hard negatives
        else:
            cand = pick(negative, 6 * p.mid_near, rand) if p.mid_near else None
            mn_pairs = None
            if cand is not None:
                idx, ok = cand
                if idx.shape[1] >= 2:
                    groups = idx.shape[1] // 6 * 6
                    idx, ok = idx[:, :groups].view(n, -1, 6), ok[:, :groups].view(n, -1, 6)
                    dist = torch.gather(d2, 1, idx.view(n, -1)).view_as(idx.float())
                    dist = torch.where(ok, dist, torch.full_like(dist, float("inf")))
                    second = dist.argsort(-1)[..., 1:2]
                    mn_pairs = (idx.gather(-1, second).squeeze(-1), ok.gather(-1, second).squeeze(-1))
        mn = mean_term(mn_pairs, lambda m: m / (c_mn + m))
        total = y.new_zeros(())
        for w, term in ((w_nb, nb), (w_fp, fp), (w_mn, mn)):
            if term is not None and w != 0:
                total = total + w * term
        return p.weight * total
