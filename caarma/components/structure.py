"""structure slot: losses on the geometry of the embedding space (PaCMAP / ParamRepulsor go here)."""

from __future__ import annotations

from dataclasses import dataclass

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
