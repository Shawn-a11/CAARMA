"""AM-Softmax over fixed synthetic identities, one per training speaker.

Identity j has speaker j as its first parent. Its centre is a fixed unit vector and offsets[j] = centre_j - c_j,
where c_j is speaker j's unit centre in the 3.11 checkpoint's raw embedding space (both from
tools/param_map_identities.py --all-speakers). A real utterance x of speaker j becomes a sample of identity j as
unit(unit(x) + offsets[j]), so the P x K batch gives every identity in it K samples and the gradient reaches the
whole embedding. The softmax runs over all identities only (synthetic-only, as in CAARMA), in float32.

The placed and midpoint arms use this same loss and differ only in the identity file.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class FixedIdentityLoss(nn.Module):
    def __init__(self, centres, offsets, margin=0.2, scale=30):
        super().__init__()
        centres = torch.as_tensor(centres, dtype=torch.float32)
        offsets = torch.as_tensor(offsets, dtype=torch.float32)
        if centres.shape != offsets.shape or centres.dim() != 2:
            raise ValueError(f"Expected matching (identities, dim) arrays, got {tuple(centres.shape)} and {tuple(offsets.shape)}")
        if not torch.allclose(centres.norm(dim=1), torch.ones(len(centres), device=centres.device), atol=1e-4):
            raise ValueError("Identity centres must be unit vectors")
        self.register_buffer("centres", centres)
        self.register_buffer("offsets", offsets)
        self.m = margin
        self.s = scale

    @classmethod
    def from_file(cls, path, margin=0.2, scale=30):
        with np.load(str(path)) as data:
            if not np.array_equal(data["parents"][:, 0], np.arange(len(data["parents"]))):
                raise ValueError("Identity j must have speaker j as its first parent")
            return cls(data["centres"], data["offsets"], margin, scale)

    def samples(self, x, label):
        return F.normalize(F.normalize(x.float(), dim=1) + self.offsets[label], dim=1)

    def forward(self, x, label):
        samples = self.samples(x, label)
        costh = samples @ self.centres.T
        logits = self.s * (costh - self.m * F.one_hot(label, len(self.centres)).float())
        return F.cross_entropy(logits, label), samples
