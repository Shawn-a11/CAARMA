"""Synthetic identities placed against the current speaker centres during training (option A, no map).

SpeakerCentreBank accumulates each speaker's unit embeddings (detached) over an epoch; at the epoch end the sums are
all-reduced across ranks and give unit centres. place_identities puts one identity per speaker j, starting at the
midpoint of its parents (j, b_j), so that its sorted cosines to the 32 nearest centres match a target profile, its
norm outside the centres' main subspace (95% of their variance) matches a target share, and no two identities are
closer than sep_max: the 192-d terms of tools/param_map_identities.py v2 without the map term. Midpoint identities
are unit(c_j + c_b). Targets come from data/placed_identities_20261105/live_placement_targets.npz.
"""

import torch
import torch.distributed as dist
import torch.nn.functional as F

RANKS = 32
STEPS = 1500
LEARNING_RATE = 0.01


class SpeakerCentreBank:
    def __init__(self, speakers, dim, device="cpu"):
        self.sums = torch.zeros(speakers, dim, dtype=torch.float64, device=device)
        self.counts = torch.zeros(speakers, dtype=torch.float64, device=device)

    def to(self, device):
        self.sums, self.counts = self.sums.to(device), self.counts.to(device)
        return self

    @torch.no_grad()
    def add(self, embedding, label):
        self.sums.index_add_(0, label, F.normalize(embedding.detach().double(), dim=1))
        self.counts.index_add_(0, label, torch.ones_like(label, dtype=torch.float64))

    @torch.no_grad()
    def collect(self):
        """All-reduce, return (unit centres, counts) and reset."""
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(self.sums)
            dist.all_reduce(self.counts)
        if bool((self.counts == 0).any()):
            raise RuntimeError(f"{int((self.counts == 0).sum())} speakers have no embedding this epoch")
        centres = F.normalize(self.sums / self.counts[:, None], dim=1).float()
        counts = self.counts.clone()
        self.sums.zero_()
        self.counts.zero_()
        return centres, counts


def subspace_basis(centres, share):
    centred = centres - centres.mean(0)
    _, values, vectors = torch.linalg.svd(centred.double(), full_matrices=False)
    keep = int(torch.searchsorted(torch.cumsum(values ** 2, 0) / torch.sum(values ** 2),
                                  torch.tensor(share, dtype=torch.float64, device=values.device))) + 1
    return vectors[:keep].float()


def off_subspace(points, mean, basis):
    x = points - mean
    return (x - x @ basis.T @ basis).norm(dim=1) / x.norm(dim=1)


def midpoints(centres, parents):
    return F.normalize(centres[parents[:, 0]] + centres[parents[:, 1]], dim=1)


def place_identities(centres, parents, targets, off_goal, sep_max, share, steps=STEPS, seed=0):
    torch.manual_seed(seed)
    centres = centres.float()
    mean, basis = centres.mean(0), subspace_basis(centres, share)
    eye = torch.eye(len(parents), dtype=torch.bool, device=centres.device)
    z = midpoints(centres, parents).clone().requires_grad_(True)
    optimizer = torch.optim.Adam([z], lr=LEARNING_RATE)
    with torch.enable_grad():
        for _ in range(steps):
            u = F.normalize(z, dim=1)
            profile = torch.topk(u @ centres.T, RANKS, dim=1).values
            loss = ((profile - targets) ** 2).mean() + ((off_subspace(u, mean, basis) - off_goal) ** 2).mean()
            loss = loss + torch.relu((u @ u.T).masked_fill(eye, -1).max(1).values - sep_max).pow(2).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return F.normalize(z.detach(), dim=1)


def placement_record(identities, centres, parents, reference_loo):
    """Geometry of the identities against the centres, and drift of the centres against the 3.11 reference."""
    ranks = min(RANKS, len(centres) - 1)
    sims = identities @ centres.T
    profile = torch.topk(sims, ranks, dim=1).values.median(0).values
    loo = centres @ centres.T
    loo.fill_diagonal_(-1)
    loo_profile = torch.topk(loo, ranks, dim=1).values.median(0).values
    nearer = torch.maximum(sims.gather(1, parents[:, :1]), sims.gather(1, parents[:, 1:])).squeeze(1)
    syn = identities @ identities.T
    syn.fill_diagonal_(-1)
    pick = lambda values, ranks_one_based: {r: round(float(values[r - 1]), 4) for r in ranks_one_based if r <= len(values)}
    return {"identity_profile": pick(profile, (1, 2, 4, 8, 16, 32)),
            "cos_to_nearer_parent_median": round(float(nearer.median()), 4),
            "nearest_identity_cos_median": round(float(syn.max(1).values.median()), 4),
            "centre_loo_profile": pick(loo_profile, (1, 8, 32)),
            "reference_loo_profile": pick(reference_loo, (1, 8, 32))}
