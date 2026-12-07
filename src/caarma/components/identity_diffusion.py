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
from typing import Any, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from caarma.components.base import SyntheticBatch, SyntheticGenerator
from caarma.components.structure import _gather_rows
from caarma.registry import ConfigError, register


def chunked_max_cos(a: torch.Tensor, b: torch.Tensor, block: int = 8192) -> torch.Tensor:
    """Row-wise max cosine similarity between unit matrices a (M, D) and b (N, D) without O(M*N) peak memory."""
    if len(b) <= block:
        return (a @ b.t()).max(1).values
    best = torch.full((len(a),), -2.0, device=a.device, dtype=a.dtype)
    for start in range(0, len(b), block):
        chunk_max = (a @ b[start : start + block].t()).max(1).values
        best = torch.maximum(best, chunk_max)
    return best


@torch.no_grad()
def fit_subspace(
    real: torch.Tensor,
    subspace_dim: int,
    prev_basis: Optional[torch.Tensor] = None,
    active_var_cutoff: float = 1.0,
    spectrum_alpha: float = 1.0,
) -> dict:
    """Fit a sign-canonicalized top-k PCA subspace + active-spectrum orthogonal statistics."""
    real = real.detach().float()
    n, dim = real.shape
    k = int(subspace_dim)
    if not 0 < k < dim:
        raise ValueError(f"subspace_dim must lie in (0, {dim}), got {k}")
    mean = real.mean(0)
    centered = real - mean
    cov = centered.t() @ centered / max(1, n - 1)
    cov = 0.5 * (cov + cov.t())
    eigvals, eigvecs = torch.linalg.eigh(cov)
    eigvals = eigvals.flip(0).clamp(min=0.0)
    eigvecs = eigvecs.flip(1)
    basis = eigvecs[:, :k]
    if prev_basis is not None and prev_basis.shape == basis.shape:
        dots = (basis * prev_basis.to(basis.device, basis.dtype)).sum(0)
        signs = torch.where(dots < 0, -1.0, 1.0)
    else:
        pivot = basis.abs().argmax(dim=0)
        signs = torch.where(basis[pivot, torch.arange(k, device=basis.device)] < 0, -1.0, 1.0)
    basis = basis * signs[None, :]
    pc_std = eigvals[:k].clamp(min=1e-6).sqrt()
    resid_vals = eigvals[k:]
    resid_basis = eigvecs[:, k:]
    explained = eigvals[:k].sum() / eigvals.sum().clamp(min=1e-12)

    if float(active_var_cutoff) >= 1.0:
        r_act = dim
    else:
        total_var = eigvals.sum().clamp(min=1e-12)
        cum = torch.cumsum(eigvals, dim=0) / total_var
        cutoff_t = torch.tensor(float(active_var_cutoff), device=eigvals.device, dtype=eigvals.dtype)
        d_cut = int(torch.searchsorted(cum, cutoff_t).item()) + 1
        r_act = max(k, min(d_cut, dim, max(1, n - 1)))

    active_vals = eigvals.clone()
    if r_act < dim:
        active_vals[r_act:] = 0.0
    if float(spectrum_alpha) != 1.0:
        pos = active_vals[:r_act].clamp(min=0.0)
        raw_trace = pos.sum()
        temp = torch.where(pos > 0.0, pos.pow(float(spectrum_alpha)), torch.zeros_like(pos))
        temp = temp * (raw_trace / temp.sum().clamp(min=1e-12))
        active_vals = torch.zeros_like(eigvals)
        active_vals[:r_act] = temp

    sample_pc_std = (
        active_vals[:k].clamp(min=1e-6).sqrt()
        if (r_act < dim or float(spectrum_alpha) != 1.0)
        else pc_std.clone()
    )
    resid_std = active_vals[k:].clamp(min=0.0).sqrt()
    if r_act == dim and float(spectrum_alpha) == 1.0:
        resid_iso_std = resid_vals.mean().clamp(min=0.0).sqrt()
    elif r_act > k:
        resid_iso_std = active_vals[k:r_act].mean().clamp(min=0.0).sqrt()
    else:
        resid_iso_std = eigvals.new_zeros(())

    return {
        "mean": mean.contiguous(),
        "basis": basis.contiguous(),
        "pc_std": pc_std.contiguous(),
        "sample_pc_std": sample_pc_std.contiguous(),
        "resid_iso_std": resid_iso_std.reshape(()).contiguous(),
        "resid_basis": resid_basis.contiguous(),
        "resid_std": resid_std.contiguous(),
        "explained_ratio": explained.reshape(()).contiguous(),
        "active_rank": torch.tensor(r_act, device=eigvals.device, dtype=torch.int64),
    }


def subspace_encode(directions: torch.Tensor, sub: dict) -> torch.Tensor:
    """Project unit directions onto standardized top-k PCA coordinates (differentiable w.r.t. directions)."""
    mean = sub["mean"].to(directions.device, directions.dtype)
    basis = sub["basis"].to(directions.device, directions.dtype)
    pc_std = sub["pc_std"].to(directions.device, directions.dtype)
    return ((directions - mean) @ basis) / pc_std


@torch.no_grad()
def subspace_decode(z_k: torch.Tensor, sub: dict, g: torch.Generator, residual_mode: str = "isotropic") -> torch.Tensor:
    """Map standardized top-k coordinates + orthogonal residual noise back to the unit sphere."""
    device = z_k.device
    mean = sub["mean"].to(device)
    basis = sub["basis"].to(device)
    sample_pc_std = sub.get("sample_pc_std", sub["pc_std"]).to(device)
    principal = mean + (z_k * sample_pc_std) @ basis.t()
    active_rank = int(sub["active_rank"].item()) if "active_rank" in sub else int(mean.shape[0])
    if residual_mode == "isotropic":
        if active_rank >= mean.shape[0]:
            eps = torch.randn((len(z_k), mean.shape[0]), device=device, generator=g)
            eps_perp = eps - (eps @ basis) @ basis.t()
            resid = sub["resid_iso_std"].to(device) * eps_perp
        else:
            resid_basis = sub["resid_basis"].to(device)
            n_resid = resid_basis.shape[1]
            n_active_resid = max(0, active_rank - basis.shape[1])
            eps_perp = torch.randn((len(z_k), n_resid), device=device, generator=g)
            mask = (torch.arange(n_resid, device=device) < n_active_resid).to(eps_perp.dtype)
            resid = (eps_perp * mask * sub["resid_iso_std"].to(device)) @ resid_basis.t()
    elif residual_mode == "anisotropic":
        resid_basis = sub["resid_basis"].to(device)
        resid_std = sub["resid_std"].to(device)
        eps_perp = torch.randn((len(z_k), resid_basis.shape[1]), device=device, generator=g)
        resid = (eps_perp * resid_std) @ resid_basis.t()
    else:
        raise ValueError(f"Unknown residual_mode {residual_mode!r}")
    return F.normalize(principal + resid, dim=1)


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
    identity: str = "diffusion"                  # diffusion (192-d or subspace) | coordinate | gaussian (control)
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
    neg_classes_per_batch: int = 0               # Partial Virtual FC: extra negative virtual prototypes per batch
    mutual_crowding: str = "real_high"           # real_high: reject virtual pairs > real q95 | none: real-annulus only (for M >= 10k)
    samples_per_class: int = 2
    nearest_band: Tuple[float, float] = (0.05, 0.95)   # quantiles of the real nearest-neighbour cosines
    identity_batch: int = 512                    # class directions per identity-denoising step
    subspace_dim: int = 0                        # 0: full dim; 0 < k < dim: PCA top-k subspace placement (GeoVirt A)
    subspace_residual: str = "isotropic"         # isotropic (PPCA, safe for N < D) | anisotropic (full orth. cov.)
    active_var_cutoff: float = 1.0               # 1.0: no cutoff; (0,1): restrict sampling span to active var rank
    spectrum_alpha: float = 1.0                  # 1.0: unmodified eigvals; < 1: trace-preserving spectrum tempering
    residual_base: str = "classifier_weight"     # classifier_weight (W - frozen offset) | ema_mean (online EMA mu_y)
    ema_momentum: float = 0.9                    # EMA momentum for residual_base: ema_mean
    use_identity_offset: bool = True             # residual: add frozen per-virtual-class offset delta_c before exp_map
    transport_mode: str = "riemannian"           # riemannian (log->parallel transport->exp) | euclidean (unit(w + (x - mu)))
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
        if self.residual_base not in ("classifier_weight", "ema_mean"):
            raise ConfigError(where + "residual_base must be classifier_weight or ema_mean")
        if self.residual_base == "ema_mean" and self.recordings != "residual":
            raise ConfigError(where + "residual_base: ema_mean only applies to recordings: residual")
        if not 0.0 <= self.ema_momentum < 1.0:
            raise ConfigError(where + "ema_momentum must lie in [0, 1)")
        if not self.use_identity_offset and self.recordings != "residual":
            raise ConfigError(where + "use_identity_offset: false only applies to recordings: residual")
        if self.transport_mode not in ("riemannian", "euclidean"):
            raise ConfigError(where + "transport_mode must be riemannian or euclidean")
        if self.transport_mode == "euclidean" and self.recordings != "residual":
            raise ConfigError(where + "transport_mode: euclidean only applies to recordings: residual")
        if self.subspace_dim < 0:
            raise ConfigError(where + "subspace_dim must be >= 0")
        if self.subspace_dim > 0 and self.identity == "coordinate":
            raise ConfigError(where + "subspace_dim > 0 cannot be combined with identity: coordinate")
        if self.subspace_residual not in ("isotropic", "anisotropic"):
            raise ConfigError(where + "subspace_residual must be isotropic or anisotropic")
        if not 0.0 < self.active_var_cutoff <= 1.0:
            raise ConfigError(where + "active_var_cutoff must lie in (0, 1]")
        if not 0.0 < self.spectrum_alpha <= 2.0:
            raise ConfigError(where + "spectrum_alpha must lie in (0, 2]")
        if (self.active_var_cutoff < 1.0 or self.spectrum_alpha != 1.0) and self.subspace_dim <= 0:
            raise ConfigError(where + "active_var_cutoff < 1.0 or spectrum_alpha != 1.0 requires subspace_dim > 0")
        if self.neg_classes_per_batch < 0:
            raise ConfigError(where + "neg_classes_per_batch must be >= 0")
        if self.mutual_crowding not in ("real_high", "none"):
            raise ConfigError(where + "mutual_crowding must be real_high or none")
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

    def __init__(self, params: IdentityDiffusionParams, embedding_dim: int = 192, num_speakers: int = 0, **_):
        super().__init__()
        self.p, self.dim = params, int(embedding_dim)
        if params.subspace_dim >= self.dim:
            raise ConfigError(f"generator/identity_diffusion: subspace_dim ({params.subspace_dim}) "
                              f"must be < embedding_dim ({self.dim})")
        self._effective_subspace_dim = (
            min(params.subspace_dim, max(1, int(num_speakers) // 4))
            if params.subspace_dim > 0 and int(num_speakers) >= 8
            else params.subspace_dim
        )
        self.fit_epoch = params.start_epoch if params.recordings != "diffusion" else None
        # Extra weights must not shift the run's random streams. They are initialised on the CPU, whose stream is
        # restored here; no torch.manual_seed, which would also reseed the GPU streams.
        with torch.random.fork_rng(devices=[]):
            self.identity_net: Any
            if params.identity == "diffusion":
                if self._effective_subspace_dim > 0:
                    self.identity_net = Denoiser(self._effective_subspace_dim, params.hidden, params.steps,
                                                 cond_dim=0, unit=False)
                else:
                    self.identity_net = Denoiser(self.dim, params.hidden, params.steps)
            else:
                self.identity_net = None
            self.utterance_net: Any = Denoiser(self.dim, params.hidden, params.steps) \
                if params.recordings == "diffusion" or params.denoise_recordings else None
        self.coordinate_net: Any = None   # identity: coordinate; built in connect(), where the map size is known
        self._structure: Any = None       # the structure component in a tuple, so it is not registered a second time
        self.spread: Any = None           # fitted state of the distribution / residual recordings
        self.ema_means: Any = None        # (N, D) online EMA empirical unit speaker means (residual_base: ema_mean)
        self._ema_pending: Any = None     # detached (embeddings, labels) recorded during _g_step, applied in end_batch
        self.subspace: Any = None         # PCA subspace dict when subspace_dim > 0
        self.bank: Any = None             # {"z": (K, D) unit identities, "offset": (K, D) fixed offset noise}
        self.record: Any = None           # what the last refresh accepted and rejected
        self.batch_seed = params.seed
        self._cached: Any = None
        self._last_batch_metrics: dict[str, float] | None = None
        self._epoch_syn_cos: list[float] = []
        self._epoch_real_cos: list[float] = []
        self._epoch_neg_pos: list[float] = []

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
        self._ema_pending = None

    @torch.no_grad()
    def _apply_ema(self, embeddings: torch.Tensor, labels: torch.Tensor) -> None:
        units = F.normalize(embeddings.detach().float(), dim=1)
        labels = labels.detach().long()
        units, labels = _gather_rows(units, labels)
        device = units.device
        if self.ema_means.device != device:
            self.ema_means = self.ema_means.to(device)
        uniq, inv = labels.unique(return_inverse=True)
        sums = torch.zeros(len(uniq), units.shape[1], device=device, dtype=torch.float32)
        sums.index_add_(0, inv, units)
        batch_means = F.normalize(sums, dim=1)
        m = float(self.p.ema_momentum)
        self.ema_means[uniq] = F.normalize(m * self.ema_means[uniq] + (1.0 - m) * batch_means, dim=1)

    def end_batch(self, main_update):
        if main_update and self._ema_pending is not None and self.ema_means is not None:
            self._apply_ema(*self._ema_pending)
        self._ema_pending = None
        self._cached = None
        return None

    # ---------------------------------------------------------------- subspace basis (GeoVirt Module A)
    @torch.no_grad()
    def _update_subspace(self, real: torch.Tensor) -> None:
        device = real.device
        k = (
            min(self._effective_subspace_dim, max(1, len(real) // 4))
            if self.p.identity == "gaussian" and len(real) >= 8
            else self._effective_subspace_dim
        )
        distributed = dist.is_available() and dist.is_initialized()
        prev = None if self.subspace is None or self.subspace["basis"].shape[1] != k else self.subspace["basis"]
        if not distributed or dist.get_rank() == 0:
            sub = fit_subspace(
                real,
                k,
                prev_basis=prev,
                active_var_cutoff=self.p.active_var_cutoff,
                spectrum_alpha=self.p.spectrum_alpha,
            )
        else:
            d = self.dim
            sub = {
                "mean": torch.empty(d, device=device, dtype=torch.float32),
                "basis": torch.empty(d, k, device=device, dtype=torch.float32),
                "pc_std": torch.empty(k, device=device, dtype=torch.float32),
                "sample_pc_std": torch.empty(k, device=device, dtype=torch.float32),
                "resid_iso_std": torch.empty((), device=device, dtype=torch.float32),
                "resid_basis": torch.empty(d, d - k, device=device, dtype=torch.float32),
                "resid_std": torch.empty(d - k, device=device, dtype=torch.float32),
                "explained_ratio": torch.empty((), device=device, dtype=torch.float32),
                "active_rank": torch.empty((), device=device, dtype=torch.int64),
            }
        if distributed:
            for key in sorted(sub):
                sub[key] = sub[key].to(device).contiguous()
                dist.broadcast(sub[key], 0)
        self.subspace = sub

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
                elif self.p.subspace_dim > 0:
                    if self.subspace is None:
                        self._update_subspace(directions.detach())
                    assert self.subspace is not None
                    z_k = subspace_encode(directions[rows], self.subspace)
                    total = total + self.identity_net.loss(z_k, z_k.new_zeros((len(z_k), 0)), g)
                else:
                    total = total + self.identity_net.loss(directions[rows], torch.zeros_like(directions[rows]), g)
            if self.utterance_net is not None:
                total = total + self.utterance_net.loss(x, directions[labels].detach(), g)
        return self.p.weight * total

    # ---------------------------------------------------------------- new identities
    def on_epoch_start(self, epoch, class_weights):
        p = self.p
        self._epoch_syn_cos = []
        self._epoch_real_cos = []
        self._epoch_neg_pos = []
        real = F.normalize(class_weights.detach().float().t(), dim=1)
        due = epoch >= p.start_epoch and p.refresh_every > 0 and (epoch - p.start_epoch) % p.refresh_every == 0
        if p.subspace_dim > 0 and (self.subspace is None or epoch == 0 or due):
            self._update_subspace(real)
        if epoch < p.start_epoch:
            return
        if self.bank is not None and not due:
            return
        self._refresh(real, epoch)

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
        if p.subspace_dim > 0 and self.subspace is None:
            k_eff = (
                min(self._effective_subspace_dim, max(1, len(real) // 4))
                if p.identity == "gaussian" and len(real) >= 8
                else self._effective_subspace_dim
            )
            self.subspace = fit_subspace(
                real,
                k_eff,
                active_var_cutoff=p.active_var_cutoff,
                spectrum_alpha=p.spectrum_alpha,
            )
        mean: Any = None
        factor: Any = None
        if p.identity == "gaussian" and p.subspace_dim == 0:
            from criterion.reparam_speaker_generator import psd_factor
            mean = real.mean(0, keepdim=True)
            factor, _ = psd_factor((real - mean).t() @ (real - mean) / max(1, len(real) - 1))
        counts, extra = {"drawn": 0, "copies": 0, "outliers": 0, "crowded": 0}, {}
        if p.subspace_dim > 0:
            extra["subspace_dim"] = int(self.subspace["basis"].shape[1])
            extra["subspace_explained"] = float(self.subspace["explained_ratio"])
            if "active_rank" in self.subspace:
                extra["subspace_active_rank"] = int(self.subspace["active_rank"].item())
        kept = real.new_zeros((0, self.dim))
        chunk = 256
        while len(kept) < p.bank_size and counts["drawn"] < p.max_draws * p.bank_size:
            if p.identity == "gaussian":
                if p.subspace_dim > 0:
                    k_draw = int(self.subspace["basis"].shape[1])
                    z_k = torch.randn(chunk, k_draw, device=device, generator=g)
                    candidates = subspace_decode(z_k, self.subspace, g, residual_mode=p.subspace_residual)
                else:
                    noise = torch.randn(chunk, self.dim, device=device, generator=g)
                    candidates = F.normalize(mean + noise @ factor.t(), dim=1)
            elif p.identity == "coordinate":
                y = self.coordinate_net.sample(real.new_zeros((chunk, 0)), g)
                candidates = self.identity_net.sample(y, g)
                if not extra:
                    extra = self._coordinate_check(y, candidates, real)
            elif p.subspace_dim > 0:
                z_k = self.identity_net.sample(real.new_zeros((chunk, 0)), g)
                candidates = subspace_decode(z_k, self.subspace, g, residual_mode=p.subspace_residual)
            else:
                candidates = self.identity_net.sample(real.new_zeros((chunk, self.dim)), g)
            counts["drawn"] += chunk
            near = chunked_max_cos(candidates, real)
            counts["copies"] += int((near > high).sum())
            counts["outliers"] += int((near < low).sum())
            candidates = candidates[(near >= low) & (near <= high)]
            if p.mutual_crowding == "real_high":
                if len(kept) and len(candidates):
                    free = chunked_max_cos(candidates, kept) <= high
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
            else:
                kept = torch.cat([kept, candidates])[: p.bank_size]
        self.record = {"refresh_epoch": int(epoch), "identity": p.identity, "requested": p.bank_size,
                       "accepted": int(len(kept)), "nearest_low": low, "nearest_high": high,
                       "real_nearest_median": float(nearest_real.median()), **counts, **extra}
        if len(kept):
            self.record["accepted_nearest_median"] = float(chunked_max_cos(kept, real).median())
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
        """This batch's positive virtual classes, optional Partial-FC negative classes, and per-sample labels."""
        perm = torch.randperm(len(z), device=z.device, generator=g)
        chosen = perm[: self.p.classes_per_batch]
        neg = perm[len(chosen) : len(chosen) + self.p.neg_classes_per_batch]
        return chosen, neg, torch.arange(len(chosen), device=z.device).repeat_interleave(self.p.samples_per_class)

    def _active_weights(self, z, chosen, neg, dtype):
        weights = z[chosen] if len(neg) == 0 else torch.cat([z[chosen], z[neg]], dim=0)
        return weights.t().to(dtype)

    def _borrowed(self, embeddings, labels, class_weights):
        from criterion.reparam_speaker_generator import exp_map, log_map, project, transport
        p, device, spread = self.p, embeddings.device, self._fitted()
        g = self._rng(device, 2)
        z, offset = self.bank["z"].to(device), self.bank["offset"].to(device)
        with torch.autocast(device_type=device.type, enabled=False):
            chosen, neg, index = self._choose(z, g)
            # Anchors: every real recording is used about equally often, and the samples of one class borrow from
            # different recordings (as long as samples_per_class <= batch size).
            n = len(embeddings)
            order = torch.randperm(n, device=device, generator=g)
            sample = torch.arange(p.samples_per_class, device=device).repeat(len(chosen))
            anchor = order[(index + sample * max(1, n // p.samples_per_class)) % n]
            speaker = labels.to(device)[anchor]
            x = F.normalize(embeddings.float(), dim=1)[anchor]
            if p.residual_base == "ema_mean":
                if self.ema_means is None:
                    raise RuntimeError("generator/identity_diffusion: EMA speaker means have not been fitted")
                own = F.normalize(self.ema_means.to(device)[speaker].detach().float(), dim=1)
                if not p.borrow_gradient:
                    x = x.detach()
                if torch.is_grad_enabled():
                    self._ema_pending = (embeddings.detach().float(), labels.detach().long())
            else:
                own = F.normalize(class_weights.float().t()[speaker], dim=1)
                if not p.borrow_gradient:
                    x, own = x.detach(), own.detach()
            base = z[chosen][index]
            if p.transport_mode == "euclidean":
                # Proposition 1 ablation: exact Euclidean residual shift + unit re-normalization, keeping grad on x.
                samples = F.normalize(base + (x - own), dim=1)
            else:
                if p.residual_base == "ema_mean":
                    variation = log_map(own, x)
                else:
                    variation = log_map(own, x) - project(own, spread["offsets"][speaker])
                transported = transport(variation, own, base)
                if p.use_identity_offset:
                    shift = project(base, spread["gain"] * (offset[chosen][index] @ spread["A"].t()))
                    tangent = shift + transported
                else:
                    tangent = transported
                samples = exp_map(base, tangent)
            active_w = self._active_weights(z, chosen, neg, class_weights.dtype)
            grad_enabled = torch.is_grad_enabled()
            with torch.no_grad():
                syn_med = float((F.normalize(samples.detach().float(), dim=1) * base).sum(dim=1).median().item())
                real_med = float((x.detach().float() * own.detach().float()).sum(dim=1).median().item())
                # Online real-sample virtual negative/positive softmax weight ratio (s=30, m=0.2 diagnostic)
                x_all = F.normalize(embeddings.detach().float(), dim=1)
                w_all = F.normalize(class_weights.detach().float().t(), dim=1)
                pos_c = (x_all * w_all[labels.to(device)]).sum(dim=1)
                v_cos = x_all @ active_w.detach().float()
                neg_pos_med = float(torch.exp((30.0 * (v_cos - (pos_c - 0.2)[:, None])).clamp(-40.0, 40.0)).sum(dim=1).median().item())
                self._last_batch_metrics = {
                    "syn_intraclass_cos_med": syn_med,
                    "real_intraclass_cos_med": real_med,
                    "neg_pos_sum_med": neg_pos_med,
                    "k_active": float(active_w.shape[1]),
                }
                if grad_enabled:
                    self._epoch_syn_cos.append(syn_med)
                    self._epoch_real_cos.append(real_med)
                    self._epoch_neg_pos.append(neg_pos_med)
        return SyntheticBatch(embeddings=samples, labels=index, class_weights=active_w)

    @torch.no_grad()
    def _recordings(self, device, dtype):
        p = self.p
        g = self._rng(device, 2)
        z, offset = self.bank["z"].to(device), self.bank["offset"].to(device)
        with torch.autocast(device_type=device.type, enabled=False):
            chosen, neg, index = self._choose(z, g)
            base = z[chosen][index]
            if p.recordings == "diffusion":
                samples = self.utterance_net.sample(base, g)
            else:
                self._fitted()
                from criterion.reparam_speaker_generator import exp_map, project
                eps = torch.randn(base.shape, device=device, generator=g)
                tangent = offset[chosen][index] @ self.spread["A"].t() + eps @ self.spread["B"].t()
                samples = exp_map(base, project(base, self.spread["gain"] * tangent))
        return SyntheticBatch(embeddings=samples, labels=index,
                              class_weights=self._active_weights(z, chosen, neg, dtype))

    # ---------------------------------------------------------------- fitted state and checkpoints
    def fit(self, units, labels, class_directions):
        from criterion.reparam_speaker_generator import fit_speaker_distribution
        state, record = fit_speaker_distribution(units, labels, class_directions, seed=self.p.seed)
        if self.p.residual_base == "ema_mean":
            with torch.no_grad(), torch.autocast(device_type=units.device.type, enabled=False):
                u = F.normalize(units.float(), dim=1)
                num_spk, dim = class_directions.shape
                means = F.normalize(class_directions.detach().float(), dim=1).clone()
                uniq, inv = labels.long().unique(return_inverse=True)
                sums = torch.zeros(len(uniq), dim, device=u.device, dtype=torch.float32)
                sums.index_add_(0, inv, u)
                means[uniq] = F.normalize(sums, dim=1)
                state["means"] = means.contiguous()
        return state, record

    def empty_state(self, dim, num_speakers, device):
        from criterion.reparam_speaker_generator import ReparamSpeakerGenerator
        state = ReparamSpeakerGenerator.empty_state(dim, num_speakers, device)
        if self.p.residual_base == "ema_mean":
            state["means"] = torch.zeros(num_speakers, dim, device=device)
        return state

    def load_state(self, state):
        if not all(torch.isfinite(value).all() for value in state.values()):
            raise RuntimeError("non-finite speaker distribution")
        self.spread = {key: value.detach().float() for key, value in state.items() if key != "means"}
        if "means" in state:
            self.ema_means = F.normalize(state["means"].detach().float(), dim=1)

    def state_tensors(self):
        if self.spread is None:
            return None
        out = {k: v.detach().cpu() for k, v in self.spread.items()}
        if self.ema_means is not None:
            out["means"] = self.ema_means.detach().cpu()
        return out

    def checkpoint_state(self):
        if self.spread is None and self.bank is None and self.subspace is None:
            return None
        bank = None if self.bank is None else {k: v.detach().cpu() for k, v in self.bank.items()}
        subspace = None if self.subspace is None else {k: v.detach().cpu() for k, v in self.subspace.items()}
        return {"spread": self.state_tensors(), "bank": bank, "subspace": subspace, "record": self.record}

    def restore_checkpoint_state(self, state, device):
        if state.get("spread") is not None:
            self.load_state({k: v.to(device) for k, v in state["spread"].items()})
        self.bank = None if state.get("bank") is None else {k: v.to(device) for k, v in state["bank"].items()}
        self.subspace = None if state.get("subspace") is None else {
            k: v.to(device) for k, v in state["subspace"].items()
        }
        self.record = state.get("record")

    def batch_metrics(self) -> dict[str, float] | None:
        return self._last_batch_metrics

    def epoch_summary(self):
        if self.record is None and not self._epoch_syn_cos:
            return None
        summary = dict(self.record or {})
        if self._epoch_syn_cos:
            summary["syn_intraclass_cos_med"] = float(sum(self._epoch_syn_cos) / len(self._epoch_syn_cos))
            summary["real_intraclass_cos_med"] = float(sum(self._epoch_real_cos) / len(self._epoch_real_cos))
            summary["neg_pos_sum_med"] = float(sum(self._epoch_neg_pos) / len(self._epoch_neg_pos))
            summary["transport_mode"] = self.p.transport_mode
        return summary
