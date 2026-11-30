"""generator/identity_diffusion: diffusion that creates NEW speakers, trained jointly with the encoder.

Our reading of the joint framework (18 and 24 Nov meetings): encoder -> embeddings -> diffusion -> more synthetic
speakers, all losses trained together, only the encoder kept at inference. Points the meetings leave open are
switches, each an experiment arm (docs/experiment_arms.md). The main run generates in the embedding space (192-d unit
sphere).

Two levels:
  1. identity   "diffusion": a DDPM over the speakers' class directions U_k = unit(W_k); each draw is a new speaker z.
                "gaussian" : N(mean, covariance) of the same directions, the control the diffusion has to beat.
                "coordinate": the other reading, diffusion over map coordinates. y_k = standardised map coordinates of
                             U_k (the structure loss's head); one DDPM draws a new y, a second draws a 192-d identity
                             given y (a 2-D point cannot fix a 192-d identity, so this step stays generative). Needs
                             structure/pacmap with space: map. The standardisation is part of the graph, so shrinking
                             the map cannot lower the loss.
     A draw is kept only if its cosine to the nearest real speaker lies inside the [low, high] quantiles of the real
     speakers' own nearest-neighbour cosines (above: copy; below: outlier), and no kept identity is closer to it than
     the upper bound (crowded). Nothing is hand-set, so the rule holds in any encoder's space. Real training speakers
     stand in for unseen ones here; compare with held-out speakers offline before drawing conclusions.
  2. recordings "diffusion"   : a DDPM over unit utterance embeddings conditioned on the speaker direction; several
                                draws with the same z are several recordings of one new speaker.
                "distribution": the speaker-as-distribution model (criterion/reparam_speaker_generator.py), fitted at
                                start_epoch: a fixed offset per identity plus within-speaker variation.
                "residual"    : the same fixed offset plus variation borrowed from a real recording of this batch:
                                log_{U_a}(x_i) - o_a, transported to z (as in generator/distribution, noise:
                                residual). With ``borrow_gradient`` the borrowed part carries the gradient of x_i and
                                W_a, so the synthetic-recording loss trains the encoder; without it the samples are
                                the same but detached (separates "realistic samples" from "a gradient path").

Joint training: auxiliary_loss is the denoising loss, added to the total loss from epoch 0. With ``joint`` its
gradient also reaches the encoder and W; without it they are detached (REPA-E stop-gradient) and only the denoisers
learn. Embeddings are unit vectors scaled by sqrt(D), so the encoder cannot lower the loss by shrinking them. It could
still do so by concentrating their directions: that is the collapse to watch for with ``joint``. Only the utterance
denoiser gives the encoder a diffusion gradient; when it does not make the recordings, ``denoise_recordings`` trains
it as a loss only, which keeps that gradient.

The class weights of the new speakers are always detached, and so are their recordings, except borrowed ones with
``borrow_gradient``. Otherwise the encoder only meets the new speakers as extra classes in the shared softmax, so this
generator requires synthetic.shared_softmax.

The bank of identities is drawn on rank 0, broadcast, and redrawn every ``refresh_every`` epochs (0: never) because the
space moves. Identities persist between refreshes, not across them. The crowding check is exact and quadratic in the
bank size: fine to about 10k identities; a million needs an approximate neighbour search and Partial FC.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from caarma.components.base import SyntheticBatch, SyntheticGenerator
from caarma.registry import ConfigError, register


class Denoiser(nn.Module):
    """Noise-predicting MLP with a cosine schedule.

    unit=True : data are unit vectors, scaled by sqrt(D) inside; samples are unit vectors.
    unit=False: data are already standardised (map coordinates).
    cond_dim  : None = unit-vector condition of the same size, scaled like the data (zeros = unconditional);
                a number = standardised condition of that size (0 = none)."""

    def __init__(self, dim: int, hidden: int, steps: int, cond_dim: Optional[int] = None, unit: bool = True):
        super().__init__()
        self.dim, self.steps, self.unit = dim, steps, unit
        self.scale = math.sqrt(dim) if unit else 1.0
        self.cond_scale = self.scale if cond_dim is None else 1.0
        cond_dim = dim if cond_dim is None else cond_dim
        s = torch.arange(steps + 1, dtype=torch.float64) / steps
        f = torch.cos((s + 0.008) / 1.008 * math.pi / 2) ** 2
        betas = (1 - f[1:] / f[:-1]).clamp(1e-5, 0.999)
        self.register_buffer("betas", betas.float())
        self.register_buffer("alpha_bar", torch.cumprod(1 - betas, 0).float())
        self.net = nn.Sequential(nn.Linear(dim + cond_dim + 64, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, dim))

    def _eps(self, x, t, cond):
        freq = torch.exp(-math.log(10000.0) * torch.arange(32, device=x.device) / 32)
        angle = t.float()[:, None] * freq[None]
        return self.net(torch.cat([x, self.cond_scale * cond, angle.sin(), angle.cos()], dim=1))

    def loss(self, data, cond, g):
        x0 = self.scale * data
        t = torch.randint(0, self.steps, (len(x0),), device=x0.device, generator=g)
        noise = torch.randn(x0.shape, device=x0.device, generator=g)
        ab = self.alpha_bar[t][:, None]
        return F.mse_loss(self._eps(ab.sqrt() * x0 + (1 - ab).sqrt() * noise, t, cond), noise)

    @torch.no_grad()
    def sample(self, cond, g):
        """DDPM ancestral sampling, one draw per row of cond; unit vectors when unit=True."""
        x = torch.randn((len(cond), self.dim), device=cond.device, generator=g)
        for step in range(self.steps - 1, -1, -1):
            t = torch.full((len(x),), step, device=x.device, dtype=torch.long)
            beta, ab = self.betas[step], self.alpha_bar[step]
            x = (x - beta / (1 - ab).sqrt() * self._eps(x, t, cond)) / (1 - beta).sqrt()
            if step:
                var = beta * (1 - self.alpha_bar[step - 1]) / (1 - ab)
                x = x + var.sqrt() * torch.randn(x.shape, device=x.device, generator=g)
        return F.normalize(x, dim=1) if self.unit else x


@dataclass(frozen=True)
class IdentityDiffusionParams:
    identity: str = "diffusion"                  # diffusion (192-d) | coordinate (map, then 192-d) | gaussian (control)
    recordings: str = "diffusion"                # diffusion | distribution | residual (borrowed real variation)
    borrow_gradient: bool = True                 # residual: the borrowed variation carries the encoder's gradient
    denoise_recordings: bool = False             # recordings not from diffusion: still train the utterance denoiser,
                                                 #   as a loss only (keeps the diffusion gradient to the encoder)
    joint: bool = True                           # True: the diffusion loss also trains the encoder and W
    weight: float = 1.0                          # weight of the diffusion loss in the total loss
    start_epoch: int = 16                        # new speakers are used from this epoch (the denoisers train from 0)
    refresh_every: int = 5                       # redraw the identities every n epochs; 0 = never
    bank_size: int = 1000
    max_draws: int = 20                          # at most max_draws x bank_size candidates per refresh
    classes_per_batch: int = 50
    samples_per_class: int = 2
    nearest_band: Tuple[float, float] = (0.05, 0.95)   # quantiles of the real nearest-neighbour cosines
    identity_batch: int = 512                    # class directions per identity-denoising step
    steps: int = 100
    hidden: int = 512
    seed: int = 42

    def check(self) -> None:
        where = "generator/identity_diffusion: "
        if self.identity not in ("diffusion", "coordinate", "gaussian") \
                or self.recordings not in ("diffusion", "distribution", "residual"):
            raise ConfigError(where + "identity diffusion|coordinate|gaussian, "
                                      "recordings diffusion|distribution|residual")
        if not self.borrow_gradient and self.recordings != "residual":
            raise ConfigError(where + "borrow_gradient: false only applies to recordings: residual")
        if self.denoise_recordings and self.recordings == "diffusion":
            raise ConfigError(where + "denoise_recordings is redundant with recordings: diffusion")
        if self.denoise_recordings and self.weight == 0:
            raise ConfigError(where + "denoise_recordings needs weight > 0")
        if self.weight < 0 or self.start_epoch < 0 or self.refresh_every < 0:
            raise ConfigError(where + "weight, start_epoch and refresh_every must be >= 0")
        if min(self.bank_size, self.classes_per_batch) < 2 or min(self.max_draws, self.samples_per_class,
                                                                 self.identity_batch, self.hidden) < 1:
            raise ConfigError(where + "bank_size and classes_per_batch >= 2; other sizes >= 1")
        if self.steps < 2 or not 0 <= self.nearest_band[0] < self.nearest_band[1] <= 1:
            raise ConfigError(where + "steps >= 2 and 0 <= nearest_band[0] < nearest_band[1] <= 1")


@register("generator", "identity_diffusion")
class IdentityDiffusion(SyntheticGenerator):
    Params = IdentityDiffusionParams
    needs_shared_softmax = True

    def __init__(self, params: IdentityDiffusionParams, embedding_dim: int = 192, **_):
        super().__init__()
        self.p, self.dim = params, int(embedding_dim)
        self.fit_epoch = params.start_epoch if params.recordings != "diffusion" else None
        # Extra weights must not shift the run's random streams. They are initialised on the CPU, whose stream is
        # restored here; no torch.manual_seed, which would also reseed the GPU streams.
        with torch.random.fork_rng(devices=[]):
            self.identity_net = Denoiser(self.dim, params.hidden, params.steps) \
                if params.identity == "diffusion" else None
            self.utterance_net = Denoiser(self.dim, params.hidden, params.steps) \
                if params.recordings == "diffusion" or params.denoise_recordings else None
        self.coordinate_net = None   # identity: coordinate; built in connect(), where the map size is known
        self._structure = None       # the structure component in a tuple, so it is not registered a second time
        self.spread = None       # fitted state of the distribution / residual recordings
        self.bank = None         # {"z": (K, D) unit identities, "offset": (K, D) fixed offset noise}
        self.record = None       # what the last refresh accepted and rejected
        self.batch_seed = params.seed
        self._cached = None

    def connect(self, structure):
        if self.p.identity != "coordinate":
            return
        if getattr(structure, "head", None) is None:
            raise ConfigError("generator/identity_diffusion: identity: coordinate needs structure/pacmap with "
                              "space: map (its head gives the coordinates)")
        self._structure = (structure,)
        with torch.random.fork_rng(devices=[]):
            self.coordinate_net = Denoiser(structure.p.map_dim, self.p.hidden, self.p.steps, cond_dim=0, unit=False)
            self.identity_net = Denoiser(self.dim, self.p.hidden, self.p.steps, cond_dim=structure.p.map_dim)

    def _coordinates(self, directions):
        """Map coordinates of all class directions, standardised per axis over the speakers."""
        y = self._structure[0].coordinates(directions)
        return (y - y.mean(0, keepdim=True)) / y.std(0, keepdim=True).clamp(min=1e-6)

    # ---------------------------------------------------------------- randomness (never the global streams)
    def _rng(self, device, tag: int) -> torch.Generator:
        return torch.Generator(device=device).manual_seed((self.batch_seed * 8 + tag) % (2 ** 62))

    def begin_batch(self, epoch, batch_idx, rank, batch=None):
        self.batch_seed = (1_000_003 * (int(epoch) + 1) + 7_919 * int(rank) + int(batch_idx)
                           + 104_729 * self.p.seed) % (2 ** 58)
        self._cached = None

    def end_batch(self, main_update):
        self._cached = None
        return None

    # ---------------------------------------------------------------- joint training
    def auxiliary_loss(self, embeddings, labels, class_weights):
        if self.p.weight == 0 or (self.identity_net is None and self.utterance_net is None):
            return None
        with torch.autocast(device_type=embeddings.device.type, enabled=False):
            x = F.normalize(embeddings.float(), dim=1)
            directions = F.normalize(class_weights.float().t(), dim=1)
            if not self.p.joint:
                x, directions = x.detach(), directions.detach()
            g = self._rng(x.device, 1)
            total = x.new_zeros(())
            if self.identity_net is not None:
                rows = torch.randperm(len(directions), device=x.device, generator=g)[: self.p.identity_batch]
                if self.p.identity == "coordinate":
                    y = self._coordinates(directions)
                    y = (y if self.p.joint else y.detach())[rows]       # joint: also trains the map head
                    total = total + self.coordinate_net.loss(y, y.new_zeros((len(y), 0)), g)
                    total = total + self.identity_net.loss(directions[rows], y, g)
                else:
                    total = total + self.identity_net.loss(directions[rows], torch.zeros_like(directions[rows]), g)
            if self.utterance_net is not None:
                total = total + self.utterance_net.loss(x, directions[labels].detach(), g)
        return self.p.weight * total

    # ---------------------------------------------------------------- new identities
    def on_epoch_start(self, epoch, class_weights):
        p = self.p
        if epoch < p.start_epoch:
            return
        due = p.refresh_every > 0 and (epoch - p.start_epoch) % p.refresh_every == 0
        if self.bank is not None and not due:
            return
        self._refresh(F.normalize(class_weights.detach().float().t(), dim=1), epoch)

    @torch.no_grad()
    def _refresh(self, real, epoch):
        device = real.device
        distributed = dist.is_available() and dist.is_initialized()
        z = real.new_zeros((0, self.dim))
        if not distributed or dist.get_rank() == 0:
            with torch.autocast(device_type=device.type, enabled=False):
                z = self._draw(real, epoch)
        if distributed:
            count = torch.tensor([len(z)], device=device)
            dist.broadcast(count, 0)
            if dist.get_rank() != 0:
                z = real.new_zeros((int(count), self.dim))
            z = z.contiguous()
            dist.broadcast(z, 0)
        if len(z) < 2:            # no usable identity: no synthetic speakers until the next refresh
            self.bank = None
            return
        g = torch.Generator().manual_seed(self.p.seed * 1_000_003 + epoch)
        self.bank = {"z": z, "offset": torch.randn(len(z), self.dim, generator=g).to(device)}

    def _draw(self, real, epoch):
        p, device = self.p, real.device
        cosine = real @ real.t()
        cosine.fill_diagonal_(-2.0)
        nearest_real = cosine.max(1).values
        low, high = torch.quantile(nearest_real, torch.tensor(p.nearest_band, device=device)).tolist()
        g = torch.Generator(device=device).manual_seed(p.seed * 7_919 + epoch)
        if p.identity == "gaussian":
            from criterion.reparam_speaker_generator import psd_factor
            mean = real.mean(0, keepdim=True)
            factor, _ = psd_factor((real - mean).t() @ (real - mean) / max(1, len(real) - 1))
        counts, extra = {"drawn": 0, "copies": 0, "outliers": 0, "crowded": 0}, {}
        kept = real.new_zeros((0, self.dim))
        chunk = 256
        while len(kept) < p.bank_size and counts["drawn"] < p.max_draws * p.bank_size:
            if p.identity == "gaussian":
                noise = torch.randn(chunk, self.dim, device=device, generator=g)
                candidates = F.normalize(mean + noise @ factor.t(), dim=1)
            elif p.identity == "coordinate":
                y = self.coordinate_net.sample(real.new_zeros((chunk, 0)), g)
                candidates = self.identity_net.sample(y, g)
                if not extra:
                    extra = self._coordinate_check(y, candidates, real)
            else:
                candidates = self.identity_net.sample(real.new_zeros((chunk, self.dim)), g)
            counts["drawn"] += chunk
            near = (candidates @ real.t()).max(1).values
            counts["copies"] += int((near > high).sum())
            counts["outliers"] += int((near < low).sum())
            candidates = candidates[(near >= low) & (near <= high)]
            if len(kept) and len(candidates):
                free = (candidates @ kept.t()).max(1).values <= high
                counts["crowded"] += int((~free).sum())
                candidates = candidates[free]
            clash = (candidates @ candidates.t() > high).cpu()
            chosen = []
            for i in range(len(candidates)):         # greedy inside the chunk
                if any(bool(clash[i, j]) for j in chosen):
                    counts["crowded"] += 1
                else:
                    chosen.append(i)
            kept = torch.cat([kept, candidates[chosen]])[: p.bank_size]
        self.record = {"refresh_epoch": int(epoch), "identity": p.identity, "requested": p.bank_size,
                       "accepted": int(len(kept)), "nearest_low": low, "nearest_high": high,
                       "real_nearest_median": float(nearest_real.median()), **counts, **extra}
        if len(kept):
            self.record["accepted_nearest_median"] = float((kept @ real.t()).max(1).values.median())
        return kept

    def _coordinate_check(self, y, candidates, real):
        """Does the coordinate control the identity? Distance from the requested coordinate to where the new identity
        lands on the map, against the same distance for shuffled requests. Equal = the identity ignores it."""
        mapped = self._structure[0].coordinates(real)
        landed = (self._structure[0].coordinates(candidates) - mapped.mean(0)) / mapped.std(0).clamp(min=1e-6)
        return {"coordinate_error": float((landed - y).norm(dim=1).median()),
                "coordinate_error_shuffled": float((landed - y.roll(1, 0)).norm(dim=1).median())}

    # ---------------------------------------------------------------- recordings of the new speakers
    def generate(self, embeddings, labels, class_weights):
        if self.bank is None:
            return None
        if self.p.recordings == "residual":
            # Never cached: the critic step runs under no_grad, and its samples would carry no gradient into the main
            # step. The batch seed gives every call of a batch the same classes and anchors.
            return self._borrowed(embeddings, labels, class_weights)
        if self._cached is None:             # one draw per batch, shared by every update of that batch
            self._cached = self._recordings(embeddings.device, class_weights.dtype)
        return self._cached

    def _fitted(self):
        if self.spread is None:
            raise RuntimeError("generator/identity_diffusion: the speaker distribution has not been fitted")
        return self.spread

    def _choose(self, z, g):
        """This batch's classes, and the class index of every sample."""
        chosen = torch.randperm(len(z), device=z.device, generator=g)[: self.p.classes_per_batch]
        return chosen, torch.arange(len(chosen), device=z.device).repeat_interleave(self.p.samples_per_class)

    def _borrowed(self, embeddings, labels, class_weights):
        from criterion.reparam_speaker_generator import exp_map, log_map, project, transport
        p, device, spread = self.p, embeddings.device, self._fitted()
        g = self._rng(device, 2)
        z, offset = self.bank["z"].to(device), self.bank["offset"].to(device)
        with torch.autocast(device_type=device.type, enabled=False):
            chosen, index = self._choose(z, g)
            # Anchors: every real recording is used about equally often, and the samples of one class borrow from
            # different recordings (as long as samples_per_class <= batch size).
            n = len(embeddings)
            order = torch.randperm(n, device=device, generator=g)
            sample = torch.arange(p.samples_per_class, device=device).repeat(len(chosen))
            anchor = order[(index + sample * max(1, n // p.samples_per_class)) % n]
            speaker = labels.to(device)[anchor]
            x = F.normalize(embeddings.float(), dim=1)[anchor]
            own = F.normalize(class_weights.float().t()[speaker], dim=1)
            if not p.borrow_gradient:
                x, own = x.detach(), own.detach()
            base = z[chosen][index]
            shift = project(base, spread["gain"] * (offset[chosen][index] @ spread["A"].t()))
            variation = log_map(own, x) - project(own, spread["offsets"][speaker])
            samples = exp_map(base, shift + transport(variation, own, base))
        return SyntheticBatch(embeddings=samples, labels=index, class_weights=z[chosen].t().to(class_weights.dtype))

    @torch.no_grad()
    def _recordings(self, device, dtype):
        p = self.p
        g = self._rng(device, 2)
        z, offset = self.bank["z"].to(device), self.bank["offset"].to(device)
        with torch.autocast(device_type=device.type, enabled=False):
            chosen, index = self._choose(z, g)
            base = z[chosen][index]
            if p.recordings == "diffusion":
                samples = self.utterance_net.sample(base, g)
            else:
                self._fitted()
                from criterion.reparam_speaker_generator import exp_map, project
                eps = torch.randn(base.shape, device=device, generator=g)
                tangent = offset[chosen][index] @ self.spread["A"].t() + eps @ self.spread["B"].t()
                samples = exp_map(base, project(base, self.spread["gain"] * tangent))
        return SyntheticBatch(embeddings=samples, labels=index, class_weights=z[chosen].t().to(dtype))

    # ---------------------------------------------------------------- fitted state and checkpoints
    def fit(self, units, labels, class_directions):
        from criterion.reparam_speaker_generator import fit_speaker_distribution
        return fit_speaker_distribution(units, labels, class_directions, seed=self.p.seed)

    def empty_state(self, dim, num_speakers, device):
        from criterion.reparam_speaker_generator import ReparamSpeakerGenerator
        return ReparamSpeakerGenerator.empty_state(dim, num_speakers, device)

    def load_state(self, state):
        if not all(torch.isfinite(value).all() for value in state.values()):
            raise RuntimeError("non-finite speaker distribution")
        self.spread = {key: value.detach().float() for key, value in state.items()}

    def state_tensors(self):
        return None if self.spread is None else {k: v.detach().cpu() for k, v in self.spread.items()}

    def checkpoint_state(self):
        if self.spread is None and self.bank is None:
            return None
        bank = None if self.bank is None else {k: v.detach().cpu() for k, v in self.bank.items()}
        return {"spread": self.state_tensors(), "bank": bank, "record": self.record}

    def restore_checkpoint_state(self, state, device):
        if state["spread"] is not None:
            self.load_state({k: v.to(device) for k, v in state["spread"].items()})
        self.bank = None if state["bank"] is None else {k: v.to(device) for k, v in state["bank"].items()}
        self.record = state["record"]

    def epoch_summary(self):
        return self.record
