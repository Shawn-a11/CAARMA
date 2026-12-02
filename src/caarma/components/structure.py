"""structure slot: losses on the geometry of the embedding space (PaCMAP / ParamRepulsor go here)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch
import torch.distributed as dist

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


@dataclass(frozen=True)
class PaCMAPParams:
    variant: str = "pacmap"        # pacmap: PaCMAP's three-phase loss | repulsor: ParamRepulsor final phase
                                   #   (mid-near pairs are hard negatives with a negative weight)
    weight: float = 1.0            # multiplier of the whole structure loss in the total loss
    space: str = "map"             # map: pairs are chosen in the 192-d embedding space and the loss is computed on
                                   #   map coordinates from a small head (PaCMAP's own setup: high-d neighbours, low-d
                                   #   layout); the head trains with the encoder and is dropped at inference |
                                   #   embedding: the loss is computed on the scaled unit embeddings themselves
    map_dim: int = 2               # map coordinates (2: plot real and synthetic speakers directly)
    map_hidden: int = 256          # head: unit embedding -> Linear(D, h) -> ReLU -> Linear(h, h) -> ReLU -> Linear(h, map_dim)
    train_encoder: bool = True     # space map. True: the loss also trains the encoder | False: display only (the head
                                   #   trains on detached embeddings, so the map shows the space without shaping it)
    scale: float = 1.0             # space embedding: unit embeddings are scaled before d2 = |y_i - y_j|^2 + 1
    neighbour_source: str = "bank" # bank: same-speaker utterances in the batch AND in a store of recent embeddings
                                   #   per speaker | batch: the batch only (a random batch of 50 from 1,211 speakers
                                   #   holds about one same-speaker pair, so the loss then almost only repels)
    bank_per_speaker: int = 4      # recent embeddings kept per speaker (detached, unit, gathered from every rank)
    neighbours: int = 3            # NB pairs per anchor: nearest same-speaker utterances among the candidates
    mid_near: int = 2              # MN pairs per anchor (pacmap: 2nd nearest of 6 random others; repulsor: nearest
                                   #   other-speaker utterances = hard negatives)
    further: int = 6               # FP pairs per anchor: random other-speaker utterances
    phase_epochs: Tuple[int, int] = (10, 20)  # pacmap phases: [0, p1) w_MN 1000 -> 3, w_NB 2; [p1, p2) w_MN 3, w_NB 3; then 0, 1
    seed: int = 0

    def check(self) -> None:
        from caarma.registry import ConfigError
        if self.variant not in ("pacmap", "repulsor"):
            raise ConfigError("structure/pacmap: variant must be pacmap or repulsor")
        if self.space not in ("map", "embedding"):
            raise ConfigError("structure/pacmap: space must be map or embedding")
        if self.space == "map" and min(self.map_dim, self.map_hidden) < 1:
            raise ConfigError("structure/pacmap: map_dim and map_hidden >= 1")
        if not self.train_encoder and self.space != "map":
            raise ConfigError("structure/pacmap: train_encoder: false needs space: map (nothing else would train)")
        if self.neighbour_source not in ("bank", "batch"):
            raise ConfigError("structure/pacmap: neighbour_source must be bank or batch")
        if self.weight < 0 or self.scale <= 0 or min(self.neighbours, self.mid_near, self.further) < 0:
            raise ConfigError("structure/pacmap: weight >= 0, scale > 0, pair counts >= 0")
        if self.neighbour_source == "bank" and self.bank_per_speaker < 1:
            raise ConfigError("structure/pacmap: bank_per_speaker >= 1 with neighbour_source: bank")
        if len(self.phase_epochs) != 2 or not 0 <= self.phase_epochs[0] <= self.phase_epochs[1]:
            raise ConfigError("structure/pacmap: phase_epochs = [p1, p2] with 0 <= p1 <= p2")


def _gather_rows(*tensors):
    """All ranks' rows (batch sizes may differ: the last batch is not dropped), in rank order; no gradient."""
    if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() == 1:
        return tensors
    device = tensors[0].device
    size = torch.tensor([len(tensors[0])], device=device)
    sizes = [torch.zeros_like(size) for _ in range(dist.get_world_size())]
    dist.all_gather(sizes, size)
    sizes = [int(s) for s in sizes]
    out = []
    for t in tensors:
        padded = t.new_zeros((max(sizes),) + tuple(t.shape[1:]))
        padded[: len(t)] = t
        parts = [torch.empty_like(padded) for _ in sizes]
        dist.all_gather(parts, padded.contiguous())
        out.append(torch.cat([part[:n] for part, n in zip(parts, sizes, strict=False)]))
    return tuple(out)


@register("structure", "pacmap")
class PaCMAPStructure(StructureLoss):
    """PaCMAP / ParamRepulsor pair loss on the batch embeddings (terms as in criterion/repulsor_diffusion_generator.py
    repulsor_loss): w_NB * d2/(c_NB + d2) + w_FP * c_FP/(c_FP + d2) + w_MN * d2/(c_MN + d2), averaged per pair type.

    Neighbours (NB) are same-speaker utterances (the labels are known). With ``neighbour_source: bank`` the candidates
    are the other same-speaker utterances in the batch plus the speaker's ``bank_per_speaker`` most recent embeddings
    from earlier batches. Bank entries are detached (only the anchor moves, as with CRP's memory bank) and a little
    stale, since the encoder has moved since they were stored. After each training call the batch, gathered from every
    rank so all ranks hold the same bank, replaces each speaker's oldest entries. The bank is a buffer, so it is saved
    in checkpoints. Further (FP) and mid-near (MN) pairs come from the batch.

    ``space: map`` (default): every pair is chosen in the 192-d embedding space (nearest same-speaker utterances,
    PaCMAP's mid-near rule, ParamRepulsor's hard negatives), and the loss is computed on map coordinates
    head(unit(embedding)), as parametric PaCMAP does. The gradient reaches the head and the encoder; the 192-d space
    the speaker loss and the diffusion use is shaped only through that gradient. ``coordinates`` gives the map for
    plotting real and synthetic speakers. With ``train_encoder: false`` only the head trains: the map is then a
    display, not a training signal. ``space: embedding`` computes the loss on the embeddings themselves.

    All random draws use the component's own generator, and the head is initialised with the CPU stream restored
    afterwards, so the run's other random streams are untouched."""

    Params = PaCMAPParams

    def __init__(self, params: PaCMAPParams, num_speakers: int = 0, embedding_dim: int = 192, **_):
        super().__init__()
        self.p = params
        self.epoch = 0
        self.calls = 0
        self._stats = None
        self.head = None
        if params.space == "map":
            with torch.random.fork_rng(devices=[]):
                self.head = torch.nn.Sequential(
                    torch.nn.Linear(int(embedding_dim), params.map_hidden), torch.nn.ReLU(),
                    torch.nn.Linear(params.map_hidden, params.map_hidden), torch.nn.ReLU(),
                    torch.nn.Linear(params.map_hidden, params.map_dim))
        if params.neighbour_source == "bank":
            if num_speakers < 2:
                raise ValueError("structure/pacmap with a bank needs num_speakers")
            self.register_buffer("bank", torch.zeros(num_speakers, params.bank_per_speaker, int(embedding_dim)))
            self.register_buffer("filled", torch.zeros(num_speakers, dtype=torch.long))
            self.register_buffer("pointer", torch.zeros(num_speakers, dtype=torch.long))

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def coordinates(self, embeddings):
        """Map coordinates of any embeddings (real or synthetic), for plots; requires space: map."""
        if self.head is None:
            raise RuntimeError("structure/pacmap: coordinates need space: map")
        with torch.autocast(device_type=embeddings.device.type, enabled=False):
            return self.head(torch.nn.functional.normalize(embeddings.float(), dim=1))

    def stats(self):
        return self._stats

    def weights(self):
        p = self.p
        if p.variant == "repulsor":
            return (1.0, 8.0, -12.0), (10.0, 1.0, 1.0)
        p1, p2 = p.phase_epochs
        if self.epoch < p1:
            w_mn = 1000.0 + (3.0 - 1000.0) * (self.epoch / max(1, p1))
            return (2.0, 1.0, w_mn), (10.0, 1.0, 10000.0)
        if self.epoch < p2:
            return (3.0, 1.0, 3.0), (10.0, 1.0, 10000.0)
        return (1.0, 1.0, 0.0), (10.0, 1.0, 10000.0)

    @torch.no_grad()
    def _store(self, units, labels):
        """Each speaker's newest rows replace its oldest entries (ring buffer); same result on every rank."""
        units, labels = _gather_rows(units.detach(), labels.detach())
        k = self.p.bank_per_speaker
        same = labels[:, None] == labels[None, :]
        order = torch.arange(len(labels), device=labels.device)
        earlier = (same & (order[:, None] > order[None, :])).sum(1)     # occurrences of this speaker before the row
        keep = earlier >= same.sum(1) - k                                # only a speaker's last k rows of this batch
        slot = (self.pointer[labels] + earlier) % k                      # distinct slots for the kept rows
        self.bank[labels[keep], slot[keep]] = units[keep].to(self.bank.dtype)
        self.pointer.index_add_(0, labels, torch.ones_like(labels))
        self.filled.copy_(self.pointer.clamp(max=k))

    def forward(self, embeddings, labels):
        p = self.p
        if p.weight == 0:
            return embeddings.new_zeros(())
        with torch.autocast(device_type=embeddings.device.type, enabled=False):
            return self._loss(embeddings, labels)

    def _loss(self, embeddings, labels):
        p = self.p
        units = torch.nn.functional.normalize(embeddings.float(), dim=1)
        if p.space == "map":
            assert self.head is not None
            layout = self.head
        else:
            layout = lambda u: p.scale * u  # noqa: E731
        y = layout(units if p.train_encoder else units.detach())  # where the loss is computed
        n = y.shape[0]
        d2 = torch.cdist(y, y).pow(2) + 1.0                     # loss distances
        hi = torch.cdist(units, units).pow(2)                   # pair choice, always in the embedding space
        same = labels[:, None] == labels[None, :]
        eye = torch.eye(n, dtype=torch.bool, device=y.device)
        positive, negative = same & ~eye, ~same
        g = torch.Generator(device=y.device).manual_seed(p.seed * 1_000_003 + self.calls)
        self.calls += 1
        (w_nb, w_fp, w_mn), (c_nb, c_fp, c_mn) = self.weights()

        def pick(mask, k, order):
            """k columns per row among mask, by ascending `order` (inf outside the mask); rows with none -> empty."""
            if k == 0:
                return None
            score = torch.where(mask, order, torch.full_like(order, float("inf")))
            idx = score.argsort(dim=1)[:, :k]
            ok = torch.gather(mask, 1, idx)
            return idx, ok

        def mean_term(idx_ok, fn, table=d2):
            if idx_ok is None:
                return None
            idx, ok = idx_ok
            if not ok.any():
                return None
            values = fn(torch.gather(table, 1, idx))
            return values[ok].mean()

        # neighbour candidates: same-speaker utterances in the batch, then (bank) the speaker's stored embeddings
        nb_table, nb_order, nb_mask = d2, hi, positive
        if p.neighbour_source == "bank":
            stored = self.bank[labels]                                             # (n, K, D) unit, no gradient
            stored_y = layout(stored)
            bank_d2 = (y[:, None] - stored_y).pow(2).sum(-1) + 1.0
            bank_hi = (units[:, None] - stored).pow(2).sum(-1)
            valid = torch.arange(p.bank_per_speaker, device=y.device)[None] < self.filled[labels][:, None]
            nb_table, nb_order = torch.cat([d2, bank_d2], 1), torch.cat([hi, bank_hi], 1)
            nb_mask = torch.cat([positive, valid], 1)
        nb_pairs = pick(nb_mask, p.neighbours, nb_order)
        nb = mean_term(nb_pairs, lambda a: a / (c_nb + a), nb_table)
        rand = torch.rand(n, n, generator=g, device=y.device)
        fp = mean_term(pick(negative, p.further, rand), lambda f: c_fp / (c_fp + f))
        if p.variant == "repulsor":
            mn_pairs = pick(negative, p.mid_near, hi)                     # hard negatives
        else:
            cand = pick(negative, 6 * p.mid_near, rand) if p.mid_near else None
            mn_pairs = None
            if cand is not None:
                idx, ok = cand
                if idx.shape[1] >= 2:
                    groups = idx.shape[1] // 6 * 6
                    idx, ok = idx[:, :groups].view(n, -1, 6), ok[:, :groups].view(n, -1, 6)
                    dist_ = torch.gather(hi, 1, idx.view(n, -1)).view_as(idx.float())
                    dist_ = torch.where(ok, dist_, torch.full_like(dist_, float("inf")))
                    second = dist_.argsort(-1)[..., 1:2]
                    mn_pairs = (idx.gather(-1, second).squeeze(-1), ok.gather(-1, second).squeeze(-1))
        mn = mean_term(mn_pairs, lambda m: m / (c_mn + m))
        total = y.new_zeros(())
        for w, term in ((w_nb, nb), (w_fp, fp), (w_mn, mn)):
            if term is not None and w != 0:
                total = total + w * term
        with_neighbour = 0.0 if nb_pairs is None else float(nb_pairs[1].any(1).float().mean())
        self._stats = {"anchors_with_neighbour": with_neighbour}
        if p.neighbour_source == "bank" and self.training:
            self._store(units, labels)
        return p.weight * total


@dataclass(frozen=True)
class CenterLossParams:
    weight: float = 0.1            # multiplier of (1 - cos(unit(x), ema_mean[y]))
    start_epoch: int = 16          # active from this epoch (matches shared_start_epoch; EMA warms up earlier)
    ema_momentum: float = 0.9      # exponential moving average momentum for empirical unit speaker means

    def check(self) -> None:
        from caarma.registry import ConfigError
        if self.weight < 0 or self.start_epoch < 0 or not 0.0 <= self.ema_momentum < 1.0:
            raise ConfigError("structure/center_loss: weight >= 0, start_epoch >= 0, 0 <= ema_momentum < 1")


@register("structure", "center_loss")
class SphericalCenterLoss(StructureLoss):
    """Spherical intra-class contraction control (ablation baseline for GeoVirt Module B).

    Pulls each unit embedding toward its speaker's detached EMA empirical unit mean mu_y:
        L_center = weight * mean(1 - <unit(x_i), mu_{y_i}>).
    Separates pure radial contraction toward mu_y from virtual-class neighborhood competition.
    """

    Params = CenterLossParams

    def __init__(self, params: CenterLossParams, num_speakers: int = 0, embedding_dim: int = 192, **_):
        super().__init__()
        if num_speakers < 2:
            raise ValueError("structure/center_loss needs num_speakers >= 2")
        self.p = params
        self.fit_epoch: int | None = int(params.start_epoch)
        self.epoch = 0
        self._stats: dict[str, float] | None = None
        self._fitted = False
        self.register_buffer("means", torch.zeros(int(num_speakers), int(embedding_dim)))
        self.register_buffer("seen", torch.zeros(int(num_speakers), dtype=torch.bool))

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def stats(self):
        return self._stats

    # ---------------------------------------------------------------- exact ep-16 fit() parity with GeoVirt
    @torch.no_grad()
    def fit(self, units: torch.Tensor, labels: torch.Tensor, class_directions: torch.Tensor):
        with torch.autocast(device_type=units.device.type, enabled=False):
            u = torch.nn.functional.normalize(units.float(), dim=1)
            num_spk, dim = class_directions.shape
            means = torch.nn.functional.normalize(class_directions.detach().float(), dim=1).clone()
            uniq, inv = labels.long().unique(return_inverse=True)
            sums = torch.zeros(len(uniq), dim, device=u.device, dtype=torch.float32)
            sums.index_add_(0, inv, u)
            means[uniq] = torch.nn.functional.normalize(sums, dim=1)
            seen = torch.zeros(num_spk, dtype=torch.bool, device=u.device)
            seen[uniq] = True
            return {"means": means.contiguous(), "seen": seen.contiguous()}, {"fitted_speakers": int(len(uniq))}

    def empty_state(self, dim: int, num_speakers: int, device):
        return {
            "means": torch.zeros(num_speakers, dim, device=device),
            "seen": torch.zeros(num_speakers, dtype=torch.bool, device=device),
        }

    def load_state(self, state: dict) -> None:
        if not torch.isfinite(state["means"]).all():
            raise RuntimeError("structure/center_loss: non-finite speaker means")
        self.means.copy_(torch.nn.functional.normalize(state["means"].detach().float(), dim=1).to(self.means.device, self.means.dtype))
        self.seen.copy_(state["seen"].to(self.seen.device, dtype=torch.bool))
        self._fitted = True

    def state_tensors(self):
        if not self._fitted and not bool(self.seen.any()):
            return None
        return {"means": self.means.detach().cpu(), "seen": self.seen.detach().cpu()}

    def checkpoint_state(self):
        return self.state_tensors()

    def restore_checkpoint_state(self, state: dict, device) -> None:
        self.load_state({k: v.to(device) for k, v in state.items()})

    @torch.no_grad()
    def _update(self, units, labels):
        units, labels = _gather_rows(units.detach().float(), labels.detach().long())
        uniq, inv = labels.unique(return_inverse=True)
        sums = torch.zeros(len(uniq), units.shape[1], device=units.device, dtype=torch.float32)
        sums.index_add_(0, inv, units)
        batch_means = torch.nn.functional.normalize(sums, dim=1)
        m = float(self.p.ema_momentum)
        prev_seen = self.seen[uniq]
        updated = torch.where(
            prev_seen[:, None],
            torch.nn.functional.normalize(m * self.means[uniq] + (1.0 - m) * batch_means, dim=1),
            batch_means,
        )
        self.means[uniq] = updated.to(self.means.dtype)
        self.seen[uniq] = True

    def forward(self, embeddings, labels):
        p = self.p
        with torch.autocast(device_type=embeddings.device.type, enabled=False):
            units = torch.nn.functional.normalize(embeddings.float(), dim=1)
            labels = labels.long()
            valid = self.seen[labels]
            if self.epoch >= p.start_epoch and p.weight > 0 and valid.any():
                cos = (units[valid] * self.means[labels[valid]].detach().float()).sum(dim=1)
                loss = p.weight * (1.0 - cos).mean()
                self._stats = {"mean_cos": float(cos.detach().mean()), "active_share": float(valid.float().mean())}
            else:
                loss = units.new_zeros(())
                self._stats = {"mean_cos": 0.0, "active_share": 0.0}
            # Only update EMA means once active (or during unit tests when start_epoch == 0), so pre-start_epoch
            # state never drifts from B0 before the exact ep-16 fit().
            if self.training and self.epoch >= p.start_epoch:
                self._update(units, labels)
            return loss
