"""AM-Softmax over fixed synthetic identities whose samples have the shape of real unseen speakers' clusters.

Same identities, file and softmax as the placed arm's FixedIdentityLoss (identities_placed.npz: one identity per
training speaker, speaker j its first parent, synthetic-only softmax over all identities, margin 0.2, scale 30); only
the way a real utterance of speaker j becomes a sample of identity j differs. FixedIdentityLoss translates it,
unit(unit(x) + w_j - c_j), which shrinks the cluster. Here, on z = unit(x) as in the source AM-Softmax:
  1. rotate z by the rotation that takes speaker centre c_j to identity centre w_j (angles to the centre kept);
  2. spread: the angle theta between the rotated z and w_j becomes gamma * theta * exp(sigma * N(0, 1));
  3. direction: beta x a random combination of the directions from w_j towards its 10 nearest training speakers
     is added to the direction of deviation.
The loss depends on x only through unit(x), so it is scale-invariant like the source AM-Softmax: its gradient has no
component along x and cannot grow embedding norms. (Commit 5862452 used unit(x - mean) with a fixed training mean;
that is not scale-invariant, and its arm 50319952 grew norms until the source fp16 scorer overflowed.)
Every step is differentiable in x. The loss runs in float32 with autocast off (arccos near 1).
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NEIGHBOURS = 10


def rotate(z, u, w):
    """Row-wise rotation taking unit u[i] to unit w[i] in their plane, applied to z[i]."""
    a = (u * w).sum(1, keepdim=True)
    k = w - a * u
    s = k.norm(dim=1, keepdim=True)
    k = k / s
    pu, pk = (z * u).sum(1, keepdim=True), (z * k).sum(1, keepdim=True)
    return z + ((a - 1) * pu - s * pk) * u + (s * pu + (a - 1) * pk) * k


def towards_neighbours(centres, speaker_centres, k=NEIGHBOURS):
    """(identities, k, dim): directions from each identity towards its k nearest speaker centres, tangent at it."""
    near = (centres @ speaker_centres.T).topk(k, dim=1).indices
    t = speaker_centres[near] - centres[:, None]
    return t - (t * centres[:, None]).sum(-1, keepdim=True) * centres[:, None]


class ShapedIdentityLoss(nn.Module):
    def __init__(self, centres, speaker_centres, gamma, sigma, beta, margin=0.2, scale=30):
        super().__init__()
        centres = torch.as_tensor(np.asarray(centres), dtype=torch.float32)
        speaker_centres = torch.as_tensor(np.asarray(speaker_centres), dtype=torch.float32)
        if centres.shape != speaker_centres.shape or centres.dim() != 2:
            raise ValueError(f"Shapes differ: {tuple(centres.shape)}, {tuple(speaker_centres.shape)}")
        for name, value in (("identity", centres), ("speaker", speaker_centres)):
            if not torch.allclose(value.norm(dim=1), torch.ones(len(value), device=value.device), atol=1e-4):
                raise ValueError(f"{name} centres must be unit vectors")
        if float((centres * speaker_centres).sum(1).max()) > 0.99:
            raise ValueError("An identity coincides with its parent; the rotation is undefined")
        if not (gamma > 0 and sigma >= 0 and beta >= 0):
            raise ValueError("gamma > 0, sigma >= 0, beta >= 0 required")
        self.register_buffer("centres", centres)
        self.register_buffer("speaker_centres", speaker_centres)
        self.register_buffer("towards", towards_neighbours(centres, speaker_centres))
        self.gamma, self.sigma, self.beta = float(gamma), float(sigma), float(beta)
        self.m = margin
        self.s = scale

    @classmethod
    def from_file(cls, path, gamma, sigma, beta, margin=0.2, scale=30):
        """The placed arm's identity file: raw-space unit identities and raw unit speaker centres."""
        with np.load(str(path)) as data:
            if not np.array_equal(data["parents"][:, 0], np.arange(len(data["parents"]))):
                raise ValueError("Identity j must have speaker j as its first parent")
            return cls(data["centres"], data["raw_speaker_centres"], gamma, sigma, beta, margin, scale)

    def samples(self, x, label, generator=None):
        with torch.autocast(device_type=x.device.type, enabled=False):
            z = F.normalize(x.float(), dim=1)
            w = self.centres[label]
            r = rotate(z, self.speaker_centres[label], w)
            cos = (r * w).sum(1, keepdim=True)
            noise = torch.randn(len(z), 1, device=z.device, generator=generator)
            theta = torch.acos(cos.clamp(-1 + 1e-6, 1 - 1e-6)) * self.gamma * torch.exp(self.sigma * noise)
            direction = F.normalize(r - cos * w, dim=1)
            if self.beta:
                mix = torch.randn(len(z), self.towards.shape[1], device=z.device, generator=generator)
                v = F.normalize(torch.einsum("bk,bkd->bd", mix, self.towards[label]), dim=1)
                direction = F.normalize(direction + self.beta * v, dim=1)
            return torch.cos(theta) * w + torch.sin(theta) * direction

    def forward(self, x, label):
        samples = self.samples(x, label)
        with torch.autocast(device_type=x.device.type, enabled=False):
            costh = samples @ self.centres.T
            logits = self.s * (costh - self.m * F.one_hot(label, len(self.centres)).float())
            return F.cross_entropy(logits, label), samples
