"""Synthetic-speaker generator for the source CAARMA loss: ParamRepulsor placement + conditional diffusion samples.

Drop-in replacement for helper.mixup_avg.mixup_data_euc_avg, the only part of Full CAARMA that is changed. Same call
and return: (x, W, labels) -> (synthetic samples, synthetic class ids, synthetic class weights), consumed unchanged by
criterion.amsoftmax_mix_gan (L_syn at weight 1/num_spk) and the HuBERT discriminator. While inactive it returns the
source function's output itself.

When active, the source result is computed first (same pairing: each in-batch speaker a with its nearest in-batch
speaker b by W; class weight (W_a + W_b)/2; sample 0.5 (x_i + x_partner)) and then two things change:

1. Where the synthetic speaker sits (4 Nov meeting: a chosen position on the manifold; Massa's paper: Huang, Wang,
   Rudin, NeurIPS 2024, ParamRepulsor). From p0 = unit((W_a + W_b) / 2), the direction of the source class weight,
   the position p moves on the unit sphere of classifier directions U = unit(W) to minimise the ParamRepulsor loss in
   its final-phase form (parampacmap.paramrep_weight_schedule / paramrep_const_schedule, epoch >= 200; d2 = |p-q|^2+1):
       1 * sum_NN d2/(10 + d2)  +  8 * sum_FP 1/(1 + d2)  -  12 * sum_MN d2/(1 + d2)
   NN pairs: the two parents. FP pairs: 20 random other speakers (the code's FP ratio 2.0 x 10 neighbours). MN pairs,
   the paper's hard negatives with the negative weight: 5 pairs (MN ratio 0.5), each the second-nearest to p0 of 6
   random other speakers, as PaCMAP samples mid-near pairs. Adam on p, renormalised every step.
2. Its utterances (meeting: generated with diffusion): a DDPM over residuals r = unit(x) - unit(W_k) of real training
   utterances, conditioned on unit(W_k), fitted on the run's own embeddings (ResidualDiffusion, fit_diffusion);
   each synthetic sample is p + r with r drawn by DDPM ancestral sampling from the condition p.

Values and gradients: with s_i = |x_mix_i| (detached), the returned sample is
   x_mix_i + s_i * (p_c - p0_c + r_i - (unit(x_mix_i) - p0_c)),  value s_i * (p_c + r_i);
and the class weight w_mix_c + |w_mix_c| * (p_c - p0_c). Every correction is detached, so the gradient reaches x and W
through exactly the source path; only the values (where the synthetic speakers are and how their samples spread)
change. With no placement steps and no diffusion the output equals the source output.
All random draws come from a generator reseeded per batch (seed_batch), so the discriminator step and the two
generator-step calls of one batch see the same synthetic speakers, as the deterministic source does.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from helper.mixup_avg import mixup_data_euc_avg

# ParamRepulsor final phase (parampacmap.py: paramrep_weight_schedule, paramrep_const_schedule, epoch >= 200).
REPULSOR_WEIGHTS = (1.0, 8.0, -12.0)  # NN, FP, MN
REPULSOR_CONSTS = (10.0, 1.0, 1.0)
FP_PAIRS, MN_PAIRS, MN_CANDIDATES = 20, 5, 6


def repulsor_loss(p, nn_q, fp_q, mn_q, weights=REPULSOR_WEIGHTS, consts=REPULSOR_CONSTS):
    """ParamRepulsor loss per point, summed over points. p (C, D); *_q (C, k, D)."""
    def d2(q):
        return ((q - p[:, None]) ** 2).sum(-1) + 1.0
    a, f, m = d2(nn_q), d2(fp_q), d2(mn_q)
    nn_term = (a / (consts[0] + a)).sum(1)
    fp_term = (consts[1] / (consts[1] + f)).sum(1)
    mn_term = (m / (consts[2] + m)).sum(1)
    return (weights[0] * nn_term + weights[1] * fp_term + weights[2] * mn_term).sum()


def _skip_parents(r, parents):
    """Map draws r in [0, N - 2) to speaker ids that skip both parents (row-wise)."""
    lo, hi = parents.min(1, keepdim=True).values, parents.max(1, keepdim=True).values
    j = r + (r >= lo).long()
    return j + (j >= hi).long()


def place(p0, parents, U, generator, steps=100, lr=0.01):
    """ParamRepulsor placement of synthetic speakers on the unit sphere. Returns p (C, D), pairs and losses."""
    with torch.enable_grad(), torch.autocast(device_type=p0.device.type, enabled=False):
        n, c = U.shape[0], p0.shape[0]
        fp = _skip_parents(torch.randint(0, n - 2, (c, FP_PAIRS), device=U.device, generator=generator), parents)
        cand = _skip_parents(torch.randint(0, n - 2, (c, MN_PAIRS * MN_CANDIDATES), device=U.device,
                                           generator=generator), parents).view(c, MN_PAIRS, MN_CANDIDATES)
        dist = ((U[cand] - p0[:, None, None]) ** 2).sum(-1)
        second = dist.argsort(-1)[..., 1:2]
        mn = cand.gather(-1, second).squeeze(-1)
        nn_q, fp_q, mn_q = U[parents], U[fp], U[mn]
        p = p0.clone().requires_grad_(True)
        optimiser = torch.optim.Adam([p], lr=lr)
        start = float(repulsor_loss(p0, nn_q, fp_q, mn_q))
        for _ in range(steps):
            optimiser.zero_grad(set_to_none=True)
            repulsor_loss(p, nn_q, fp_q, mn_q).backward()
            optimiser.step()
            with torch.no_grad():
                p.copy_(F.normalize(p, dim=1))
        p = p.detach()
        end = float(repulsor_loss(p, nn_q, fp_q, mn_q))
    return p, {"fp": fp, "mn": mn}, (start, end)


def _timestep_embedding(t, dim=64):
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    angles = t.float()[:, None] * freqs[None]
    return torch.cat([angles.sin(), angles.cos()], dim=1)


class ResidualDiffusion(nn.Module):
    """DDPM (linear betas 1e-4..0.02, T steps) over standardised residuals, conditioned on a unit centre."""

    def __init__(self, dim=192, hidden=512, steps=100):
        super().__init__()
        betas = torch.linspace(1e-4, 0.02, steps)
        self.register_buffer("betas", betas)
        self.register_buffer("alpha_bar", torch.cumprod(1.0 - betas, 0))
        self.register_buffer("scale", torch.ones(()))  # residual std, set by fit_diffusion
        self.steps, self.dim = steps, dim
        self.net = nn.Sequential(nn.Linear(2 * dim + 64, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, dim))

    def eps(self, r_t, t, cond):
        return self.net(torch.cat([r_t, cond, _timestep_embedding(t)], dim=1))

    def loss(self, r0, cond, generator=None):
        t = torch.randint(0, self.steps, (len(r0),), device=r0.device, generator=generator)
        noise = torch.randn(r0.shape, device=r0.device, generator=generator)
        ab = self.alpha_bar[t][:, None]
        return F.mse_loss(self.eps(ab.sqrt() * r0 + (1 - ab).sqrt() * noise, t, cond), noise)

    @torch.no_grad()
    def sample(self, cond, generator=None):
        """DDPM ancestral sampling over all T steps (posterior variance), seeded; residuals in the original scale.
        (A 20-step deterministic DDIM sampler gave held-out samples tighter than real speakers: offline check, gate
        50359024.)"""
        with torch.autocast(device_type=cond.device.type, enabled=False):
            cond = cond.float()
            r = torch.randn(cond.shape[0], self.dim, device=cond.device, generator=generator)
            for t in range(self.steps - 1, -1, -1):
                beta, ab = self.betas[t], self.alpha_bar[t]
                eps = self.eps(r, torch.full((len(r),), t, device=r.device, dtype=torch.long), cond)
                r = (r - beta / (1 - ab).sqrt() * eps) / (1 - beta).sqrt()
                if t > 0:
                    var = beta * (1 - self.alpha_bar[t - 1]) / (1 - ab)
                    r = r + var.sqrt() * torch.randn(r.shape, device=r.device, generator=generator)
            return r * self.scale


def fit_diffusion(residuals, conds, iterations=4000, batch=2048, lr=1e-3, seed=42, hidden=512):
    """Fit ResidualDiffusion on (residual, condition) rows (same device). Returns the model and the loss curve."""
    generator = torch.Generator(device=residuals.device).manual_seed(seed)
    torch.manual_seed(seed)
    model = ResidualDiffusion(residuals.shape[1], hidden).to(residuals.device)
    scale = residuals.float().std()
    model.scale.fill_(float(scale))
    data, conds = residuals.float() / scale, conds.float()
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    curve = []
    with torch.enable_grad(), torch.autocast(device_type=residuals.device.type, enabled=False):
        for it in range(iterations):
            idx = torch.randint(0, len(data), (batch,), device=data.device, generator=generator)
            loss = model.loss(data[idx], conds[idx], generator)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            if it % 500 == 0 or it == iterations - 1:
                curve.append((it, float(loss)))
    model.eval().requires_grad_(False)
    return model, curve


def partners(class_w, W, first_parent, labels):
    """Each class's second parent among the batch's speakers, recovered from its weight (W_a + W_b) / 2."""
    speakers = torch.unique(labels)
    cols = W.t()[speakers].float()  # (S, D)
    target = 2 * class_w.float() - W.t()[first_parent].float()  # (C, D): W_b of each class
    d = torch.cdist(target, cols)
    best = d.argmin(1)
    gap = d.gather(1, best[:, None]).squeeze(1) / cols[best].norm(dim=1).clamp(min=1e-12)
    if float(gap.max()) > 1e-3:
        raise RuntimeError(f"Partner recovery failed (relative gap {float(gap.max()):.2e})")
    return speakers[best]


class RepulsorDiffusionGenerator:
    """Callable with the signature of mixup_data_euc_avg. Plain object (not an nn.Module): it adds no parameters."""

    def __init__(self, steps=100, lr=0.01, source=mixup_data_euc_avg):
        self.steps, self.lr, self.source = int(steps), float(lr), source
        self.active = False
        self.diffusion = None
        self.seed = 0
        self.reset_stats()

    def activate(self, diffusion=None):
        self.diffusion = diffusion
        self.active = True

    def seed_batch(self, epoch, batch_idx, rank):
        self.seed = (1_000_003 * int(epoch) + 7_919 * int(rank) + int(batch_idx)) % (2 ** 62)

    def reset_stats(self):
        self.stats = {"calls": 0, "classes": 0, "cos_p0_p": 0.0, "cos_nearer_parent": 0.0,
                      "cos_nearest_other": 0.0, "cos_nearest_other_p0": 0.0, "loss_start": 0.0, "loss_end": 0.0}

    def summary(self):
        n = max(1, self.stats["classes"])
        out = {k: v / n for k, v in self.stats.items() if k.startswith("cos")}
        calls = max(1, self.stats["calls"])
        out.update(calls=self.stats["calls"], classes_per_call=self.stats["classes"] / calls,
                   repulsor_loss_start=self.stats["loss_start"] / calls,
                   repulsor_loss_end=self.stats["loss_end"] / calls)
        return out

    def __call__(self, x, W, labels, bank=None, samples_per_class=1, anchor_policy="all"):
        x_mix, y_mix, w_mix = self.source(x, W, labels, bank=bank, samples_per_class=samples_per_class,
                                          anchor_policy=anchor_policy)
        if not self.active:
            return x_mix, y_mix, w_mix
        if samples_per_class != 1 or anchor_policy != "all" or x_mix.shape[0] != x.shape[0]:
            raise RuntimeError("The generator assumes the source defaults (one sample per anchor)")
        device = x.device
        generator = torch.Generator(device=device).manual_seed(self.seed)
        with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
            U = F.normalize(W.detach().float().t(), dim=1)  # (N, D) classifier directions
            wc = w_mix.detach().float().t()  # (C, D)
            classes = wc.shape[0]
            anchor_class = y_mix.long()
            labels = labels.to(device)
            # The source writes a class weight at every anchor of the class, so the last anchor's pair defines it
            # (two pairs can share a class id when their label strings concatenate alike; the source keeps the last).
            last = torch.full((classes,), -1, dtype=torch.long, device=device)
            last.scatter_reduce_(0, anchor_class, torch.arange(len(y_mix), device=device), reduce="amax",
                                 include_self=False)
            first_parent = labels[last]
            parents = torch.stack([first_parent, partners(wc, W.detach(), first_parent, labels)], dim=1)  # (C, 2)
            p0 = F.normalize(wc, dim=1)
        p, pairs, (start, end) = place(p0, parents, U, generator, self.steps, self.lr)
        with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
            delta = p - p0
            shift_w = (wc.norm(dim=1, keepdim=True) * delta).t().to(w_mix.dtype)
            xm = x_mix.detach().float()
            s = xm.norm(dim=1, keepdim=True)
            if self.diffusion is not None:
                r = self.diffusion.sample(p[anchor_class], generator)
                correction = s * (delta[anchor_class] + r - (F.normalize(xm, dim=1) - p0[anchor_class]))
            else:
                correction = s * delta[anchor_class]
            shift_x = correction.to(x_mix.dtype)
        # Outside no_grad (incident 2026-11-09 gate 50359024): the detached shifts are added to the source outputs so
        # L_syn and the adversarial loss still reach x and W through the source path.
        x_new = x_mix + shift_x
        w_new = w_mix + shift_w
        with torch.no_grad():
            cos_par = (p[:, None] * U[parents]).sum(-1).max(1).values
            sims = p @ U.t()
            sims.scatter_(1, parents, -2.0)
            sims0 = p0 @ U.t()
            sims0.scatter_(1, parents, -2.0)
            self.stats["calls"] += 1
            self.stats["classes"] += classes
            self.stats["cos_p0_p"] += float((p * p0).sum(1).sum())
            self.stats["cos_nearer_parent"] += float(cos_par.sum())
            self.stats["cos_nearest_other"] += float(sims.max(1).values.sum())
            self.stats["cos_nearest_other_p0"] += float(sims0.max(1).values.sum())
            self.stats["loss_start"] += start / classes
            self.stats["loss_end"] += end / classes
        return x_new, y_mix, w_new
