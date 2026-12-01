"""Synthetic speaker as a distribution, sampled with the reparameterisation trick (pipeline v6, source track).

Drop-in replacement for helper.mixup_avg.mixup_data_euc_avg, the only part of Full CAARMA that is changed. Same call
and return: (x, W, labels) -> (synthetic samples, synthetic class ids, synthetic class weights), consumed unchanged by
criterion.amsoftmax_mix_gan (L_syn at weight 1/num_spk) and the HuBERT discriminator. While inactive it returns the
source function's output itself.

Source CAARMA: a synthetic class c is an in-batch pair (a, b), b being a's nearest in-batch speaker by W; its weight
is w_c = (W_a + W_b) / 2 and each anchor utterance i of a gives ONE sample, 0.5 (x_i + x_partner). In a batch the
synthetic speaker is a single point, the midpoint of two utterances (offline: spread 0.81 of a real speaker's).

Here the class weight w_c (where the synthetic speaker sits) is the source's, unchanged. Only its samples change: a
synthetic speaker is a two-level distribution on the unit sphere around mu_c = unit(w_c), the PLDA structure of a real
speaker (identity direction + speaker-level offset + utterance-level variation), all in the tangent space at mu_c:

    v_i = P_mu( g A z_c ) + e_i,        sample_i = |x_mix_i| * exp_mu(v_i)

  z_c ~ N(0, I): the class's speaker offset. Real utterances are not centred on their classifier direction (10 Nov
        offline finding: the prototype-to-centre offset is ~25 % of the residual energy), so neither are synthetic
        ones. z_c comes from a generator seeded by the parent pair (a, b): the class keeps its offset whenever the
        pair recurs in later batches, on every rank.
  e_i : the utterance-level variation, the arm's one choice:
        "gaussian": e_i = P_mu( g B eps_i ), eps_i ~ N(0, I) drawn per batch (seed_batch);
        "residual": the anchor's own variation around its speaker, log_{U_a}(unit(x_i)) - o_a, parallel-transported
                    from U_a = unit(W_a) to mu_c. It is an encoder output, so it carries the encoder's gradient.
  A, B: factors of the speaker-offset and within-speaker covariances, o_k the per-speaker offsets, g a scalar that
        makes the median angle of Gaussian draws equal the real one. All are fitted once on the run's own training
        embeddings at start_epoch (fit_speaker_distribution) and fixed afterwards: no learnable spread, so the
        classification loss cannot shrink it to a point (the collapse a free VAE sigma would show).

Gradients (the reparameterisation): the samples depend on mu_c = unit(w_c) = unit((W_a + W_b) / 2), so L_syn and the
adversarial loss reach W_a and W_b through the sampling. "residual" also reaches the encoder through x_i (and W_a);
"gaussian" does not: its noise has no encoder path, so the encoder learns from the synthetic speakers only through
the classifier. Sample norms are the source samples' (detached); every loss sees the samples through unit(x).
"""

import hashlib

import torch
import torch.nn.functional as F

from criterion.repulsor_diffusion_generator import partners
from helper.mixup_avg import mixup_data_euc_avg

NOISES = ("gaussian", "residual")
EPS = 1e-7


def project(base, v):
    """Tangent part of v at the unit points base (rows)."""
    return v - (v * base).sum(1, keepdim=True) * base


def log_map(base, y):
    """Sphere log map at base of the unit vectors y: tangent vector of length angle(base, y).

    Uses a smooth norm sqrt(||t||^2 + eps^2) so backward stays finite even when y == base (||t|| == 0).
    """
    c = (y * base).sum(1, keepdim=True)
    t = y - c * base
    n = torch.sqrt((t * t).sum(1, keepdim=True) + EPS * EPS)
    return t * (torch.atan2(n, c) / n)


def exp_map(base, v):
    """Sphere exp map at base of the tangent vectors v (smooth norm at v == 0 for finite gradients)."""
    n = torch.sqrt((v * v).sum(1, keepdim=True) + EPS * EPS)
    return torch.cos(n) * base + torch.sin(n) * (v / n)


def transport(v, p, q):
    """Parallel transport of tangent vectors v at p to q along the great circle (norm-preserving)."""
    return v - ((v * q).sum(1, keepdim=True) / (1.0 + (p * q).sum(1, keepdim=True)).clamp(min=EPS)) * (p + q)


def psd_factor(cov):
    """F with F F^T = cov (negative eigenvalues clipped). Returns F and the eigenvalues, largest first."""
    cov = 0.5 * (cov + cov.t())
    values, vectors = torch.linalg.eigh(cov)
    values = values.clamp(min=0.0)
    return vectors * values.sqrt()[None], values.flip(0)


def pair_offsets(pairs, dim, seed):
    """One N(0, I) draw per parent pair (a, b), the same for the same pair in every batch and on every rank."""
    rows = []
    for a, b in pairs.tolist():
        key = hashlib.blake2b(f"{seed}:{a}:{b}".encode(), digest_size=8).digest()
        g = torch.Generator().manual_seed(int.from_bytes(key, "little") % (2 ** 63))
        rows.append(torch.randn(dim, generator=g))
    return torch.stack(rows)


def fit_speaker_distribution(units, labels, U, seed=42, min_utterances=2, calibration=8192):
    """PLDA-style moments of real speakers on the sphere.

    units (n, D): unit training embeddings; labels (n,); U (N, D): unit classifier directions. With L_i =
    log_{U_y}(units_i): o_k = mean of speaker k's L_i (speaker offset), within_i = L_i - o_y. Covariances are second
    moments about zero (tangent vectors); the offset covariance is corrected for the within-speaker noise in each
    o_k (minus mean(1/n_k) * S_within). g: median real angle / median angle of Gaussian draws at real directions.
    Returns (state, record); state tensors are on the inputs' device.
    """
    with torch.no_grad(), torch.autocast(device_type=units.device.type, enabled=False):
        units, U = units.float(), U.float()
        n, dim = units.shape
        L = log_map(U[labels], units)
        speakers, inverse, counts = labels.unique(return_inverse=True, return_counts=True)
        sums = torch.zeros(len(speakers), dim, device=units.device).index_add_(0, inverse, L)
        o = sums / counts[:, None].float()
        within = L - o[inverse]
        s_within = within.t() @ within / max(1, n - len(speakers))
        keep = counts >= min_utterances
        ok = o[keep]
        s_offset = ok.t() @ ok / max(1, int(keep.sum())) - (1.0 / counts[keep].float()).mean() * s_within
        A, offset_values = psd_factor(s_offset)
        B, within_values = psd_factor(s_within)
        offsets = torch.zeros(U.shape[0], dim, device=units.device)
        offsets[speakers] = o
        g = torch.Generator(device=units.device).manual_seed(seed)
        pick = labels[torch.randint(0, n, (calibration,), device=units.device, generator=g)]
        base = U[pick]
        z = torch.randn(calibration, dim, device=units.device, generator=g)
        eps = torch.randn(calibration, dim, device=units.device, generator=g)
        draw = project(base, z @ A.t() + eps @ B.t())
        real_angle = L.norm(dim=1).median()
        gain = real_angle / draw.norm(dim=1).median().clamp(min=EPS)
        energy = lambda values: float(values[:10].sum() / values.sum().clamp(min=EPS))
        record = {"rows": n, "speakers": len(speakers), "speakers_for_offsets": int(keep.sum()),
                  "gain": float(gain), "real_angle_median": float(real_angle),
                  "offset_energy_share": float(torch.trace(s_offset).clamp(min=0) /
                                               (torch.trace(s_offset).clamp(min=0) + torch.trace(s_within))),
                  "top10_energy_within": energy(within_values), "top10_energy_offset": energy(offset_values)}
        state = {"A": A.contiguous(), "B": B.contiguous(), "offsets": offsets, "gain": gain.reshape(())}
    return state, record


def sample_like_real(state, base, groups, generator, noise="gaussian"):
    """Gaussian draws (no anchors) around unit directions base (rows), one offset per group id: for fit records and
    offline checks. Returns unit samples."""
    with torch.no_grad():
        ids, inverse = groups.unique(return_inverse=True)
        z = torch.randn(len(ids), base.shape[1], device=base.device, generator=generator)[inverse]
        eps = torch.randn(base.shape, device=base.device, generator=generator)
        v = project(base, state["gain"] * (z @ state["A"].t() + eps @ state["B"].t()))
        return exp_map(base, v)


class ReparamSpeakerGenerator:
    """Callable with the signature of mixup_data_euc_avg. Plain object (not an nn.Module): it adds no parameters."""

    def __init__(self, noise="gaussian", seed=42, source=mixup_data_euc_avg):
        if noise not in NOISES:
            raise ValueError(f"Unknown noise {noise!r}")
        self.noise, self.pair_seed, self.source = noise, int(seed), source
        self.active = False
        self.state = None
        self.diffusion = None  # the entry's checkpoint hook reads it; this generator has no diffusion model
        self.seed = 0
        self.reset_stats()

    # Fitting (called by the entry on rank 0 at start_epoch; tensors then broadcast to every rank).
    def fit_state(self, units, labels, U, **params):
        return fit_speaker_distribution(units, labels, U, **params)

    @staticmethod
    def empty_state(dim, speakers, device):
        return {"A": torch.zeros(dim, dim, device=device), "B": torch.zeros(dim, dim, device=device),
                "offsets": torch.zeros(speakers, dim, device=device), "gain": torch.zeros((), device=device)}

    def activate_state(self, state):
        for key in ("A", "B", "offsets", "gain"):
            if not torch.isfinite(state[key]).all():
                raise RuntimeError(f"Non-finite generator state {key}")
        self.state = {k: v.detach().float() for k, v in state.items()}
        self.active = True

    def seed_batch(self, epoch, batch_idx, rank):
        self.seed = (1_000_003 * int(epoch) + 7_919 * int(rank) + int(batch_idx)) % (2 ** 62)

    def reset_stats(self):
        self.stats = {"calls": 0, "classes": 0, "rows": 0, "cos_sample_class": 0.0, "cos_source_class": 0.0,
                      "cos_sample_source": 0.0, "angle_offset": 0.0, "angle_within": 0.0}

    def summary(self):
        rows, classes = max(1, self.stats["rows"]), max(1, self.stats["classes"])
        calls = max(1, self.stats["calls"])
        return {"noise": self.noise, "calls": self.stats["calls"], "classes_per_call": self.stats["classes"] / calls,
                "cos_sample_class": self.stats["cos_sample_class"] / rows,
                "cos_source_class": self.stats["cos_source_class"] / rows,
                "cos_sample_source": self.stats["cos_sample_source"] / rows,
                "angle_offset": self.stats["angle_offset"] / classes,
                "angle_within": self.stats["angle_within"] / rows}

    def __call__(self, x, W, labels, bank=None, samples_per_class=1, anchor_policy="all"):
        x_mix, y_mix, w_mix = self.source(x, W, labels, bank=bank, samples_per_class=samples_per_class,
                                          anchor_policy=anchor_policy)
        if not self.active:
            return x_mix, y_mix, w_mix
        if samples_per_class != 1 or anchor_policy != "all" or x_mix.shape[0] != x.shape[0]:
            raise RuntimeError("The generator assumes the source defaults (one sample per anchor)")
        device = x.device
        state = self.state
        with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
            wc = w_mix.detach().float().t()  # (C, D)
            classes = wc.shape[0]
            anchor_class = y_mix.long().to(device)
            labels = labels.to(device)
            # As in the source (and repulsor_diffusion): the last anchor's pair defines a class's weight.
            last = torch.full((classes,), -1, dtype=torch.long, device=device)
            last.scatter_reduce_(0, anchor_class, torch.arange(len(y_mix), device=device), reduce="amax",
                                 include_self=False)
            first_parent = labels[last]
            pairs = torch.stack([first_parent, partners(wc, W.detach(), first_parent, labels)], dim=1)  # (C, 2)
            z = pair_offsets(pairs.cpu(), wc.shape[1], self.pair_seed).to(device)
            offset_ambient = state["gain"] * (z @ state["A"].t())  # (C, D), constant
            if self.noise == "gaussian":
                g = torch.Generator(device=device).manual_seed(self.seed)
                eps = torch.randn(x_mix.shape[0], wc.shape[1], device=device, generator=g)
                within_ambient = state["gain"] * (eps @ state["B"].t())  # (B, D), constant
            scale = x_mix.detach().float().norm(dim=1, keepdim=True)
        with torch.autocast(device_type=device.type, enabled=False):
            # Gradient path of the reparameterisation: mu = unit(w_c) carries W_a and W_b.
            mu = F.normalize(w_mix.float().t(), dim=1)[anchor_class]  # (B, D)
            offset = project(mu, offset_ambient[anchor_class])
            if self.noise == "gaussian":
                within = project(mu, within_ambient)
            else:
                Ua = F.normalize(W.float().t()[labels], dim=1)  # anchors' own speakers, with gradient
                xa = F.normalize(x.float(), dim=1)  # anchor utterances, with gradient
                own = log_map(Ua, xa) - project(Ua, state["offsets"][labels])
                within = transport(own, Ua, mu)
            u = exp_map(mu, offset + within)
            x_new = (scale * u).to(x_mix.dtype)
        with torch.no_grad():
            src_unit = F.normalize(x_mix.detach().float(), dim=1)
            mu_d = mu.detach()
            self.stats["calls"] += 1
            self.stats["classes"] += classes
            self.stats["rows"] += x_new.shape[0]
            self.stats["cos_sample_class"] += float((u.detach() * mu_d).sum())
            self.stats["cos_source_class"] += float((src_unit * mu_d).sum())
            self.stats["cos_sample_source"] += float((u.detach() * src_unit).sum())
            self.stats["angle_offset"] += float(project(F.normalize(wc, dim=1), offset_ambient).norm(dim=1).sum())
            self.stats["angle_within"] += float(within.detach().norm(dim=1).sum())
        return x_new, y_mix, w_mix
