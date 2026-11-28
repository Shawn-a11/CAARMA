"""generator slot: how synthetic speakers are made."""

from __future__ import annotations

from dataclasses import dataclass

from caarma.components.base import SyntheticBatch, SyntheticGenerator
from caarma.registry import register


@dataclass(frozen=True)
class NoParams:
    pass


@register("generator", "none")
class NoGenerator(SyntheticGenerator):
    """No synthetic speakers (plain speaker training)."""

    Params = NoParams

    def __init__(self, params: NoParams, **_):
        super().__init__()

    def generate(self, embeddings, labels, class_weights):
        return None


@register("generator", "midpoint")
class MidpointGenerator(SyntheticGenerator):
    """Original CAARMA: each in-batch speaker is mixed with its nearest in-batch speaker by W;
    sample = 0.5 (x_i + x_partner), class weight = (W_a + W_b) / 2 (helper/mixup_avg.py, unchanged)."""

    Params = NoParams

    def __init__(self, params: NoParams, **_):
        super().__init__()

    def generate(self, embeddings, labels, class_weights):
        from helper.mixup_avg import mixup_data_euc_avg
        x, y, w = mixup_data_euc_avg(embeddings, class_weights, labels)
        return SyntheticBatch(embeddings=x, labels=y, class_weights=w)
