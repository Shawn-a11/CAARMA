"""Minimal LoRA for a frozen pretrained encoder: y = base(x) + (alpha / r) * B(A(x)), A small random, B zero.

Applied to every nn.Linear and every 1x1 nn.Conv1d / nn.Conv2d in the targeted module (attention projections and
point-wise convolutions). B starts at zero, so the wrapped model is exactly the pretrained one at step 0.
"""

from __future__ import annotations

import math

import torch
from torch import nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base, self.scale = base, alpha / rank
        like = {"device": base.weight.device, "dtype": base.weight.dtype}     # adapters live next to their layer
        self.A = nn.Parameter(torch.empty(rank, base.in_features, **like))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank, **like))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + self.scale * (x @ self.A.t()) @ self.B.t()


class LoRAPointwise(nn.Module):
    """For 1x1 Conv1d / Conv2d (channels first)."""

    def __init__(self, base, rank: int, alpha: float):
        super().__init__()
        self.base, self.scale = base, alpha / rank
        conv = nn.Conv1d if isinstance(base, nn.Conv1d) else nn.Conv2d
        like = {"device": base.weight.device, "dtype": base.weight.dtype}
        self.A = conv(base.in_channels, rank, 1, bias=False, **like)
        self.B = conv(rank, base.out_channels, 1, bias=False, **like)
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.B.weight)
        self.stride = base.stride

    def forward(self, x):
        low = self.B(self.A(x))
        if any(s != 1 for s in self.stride):
            idx = [slice(None), slice(None)] + [slice(None, None, s) for s in self.stride]
            low = low[tuple(idx)]
        return self.base(x) + self.scale * low


def _pointwise(module) -> bool:
    return isinstance(module, (nn.Conv1d, nn.Conv2d)) and all(k == 1 for k in module.kernel_size) \
        and module.groups == 1 and all(p == 0 for p in module.padding)


def add_lora(model: nn.Module, rank: int, alpha: float) -> int:
    """Freeze ``model`` and wrap its Linear / point-wise conv layers with LoRA; return the number wrapped."""
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    count = 0
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, (LoRALinear, LoRAPointwise)):
                continue
            if isinstance(child, nn.Linear):
                setattr(parent, name, LoRALinear(child, rank, alpha))
                count += 1
            elif _pointwise(child):
                setattr(parent, name, LoRAPointwise(child, rank, alpha))
                count += 1
    return count
