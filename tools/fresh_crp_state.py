"""Persistent synthetic-speaker machinery (professor's direction, 2026-06).

CAARMA generates each synthetic class `(i,j)` inside one batch and discards it
(one-shot) -> the model only ever sees a synthetic speaker as a single point and
cannot learn its distribution. This module makes synthetic classes PERSISTENT:

  * a stable global-NN pairing assigns every real speaker `s` a partner
    `j = NN(s)`, and every undirected pair `{s,j}` a STABLE column index that
    survives across batches/epochs;
  * a learnable prototype W_syn[:, col] (held by the criterion) accumulates
    training signal for that synthetic class across every visit;
  * each visit draws DIFFERENT real utterance embeddings of `s` and `j`
    (anchor from the current batch, partner from a per-speaker memory bank when
    absent) and SLERP-interpolates them -> "same synthetic class, different
    utterance samples".

The memory bank is the XBM / MoCo "slow-drift" mechanism (Wang et al. CVPR'20):
past embeddings approximate current ones, so stale partner embeddings are fine.
Persisting SYNTHETIC (interpolated) identities is the novelty vs MemVir
(2103.16940), which only persists REAL past classes.

CRP / stick-breaking create-vs-reuse control is the v2 axis: instead of always
using one fixed nearest-neighbour pair per anchor speaker, the state can choose
between reusing an already introduced synthetic pair and creating a new pair
from the anchor's top-k neighbours.
"""

from collections import defaultdict, deque
from dataclasses import dataclass
import math
import random

import torch
import torch.distributed as dist
import torch.nn.functional as F


@dataclass(frozen=True)
class SourceRef:
    """A reproducible reference to one parent-speaker observation."""

    speaker: int
    source_id: str
    location: str
    batch_index: int | None = None


@dataclass(frozen=True)
class SynthSelection:
    """One synthetic observation plus visit-level commit metadata."""

    key: frozenset
    col: int
    event: str
    left: SourceRef
    right: SourceRef
    visit_size: int = 0
    visit_sources: tuple = ()


@torch.no_grad()
def reset_optimizer_columns(optimizer, parameter, columns):
    """Clear Adam-family moments for selected matrix columns."""
    state = optimizer.state.get(parameter, {})
    if not state:
        return
    index = torch.tensor(
        sorted(set(int(column) for column in columns)),
        dtype=torch.long,
        device=parameter.device,
    )
    for name in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
        value = state.get(name)
        if torch.is_tensor(value) and value.shape == parameter.shape:
            value.index_fill_(1, index, 0.0)


def lerp(p0, p1, t=0.5):
    """Linear interpolation used by the original CAARMA implementation."""
    return (1.0 - t) * p0 + t * p1


def slerp(p0, p1, t=0.5, eps=1e-7):
    """Spherical linear interpolation on the unit hypersphere.

    p0, p1: (..., D). Returns a unit vector (..., D). Falls back to normalised
    lerp when the two points are nearly (anti-)parallel (sin(omega) -> 0).
    """
    p0n = F.normalize(p0, dim=-1, eps=eps)
    p1n = F.normalize(p1, dim=-1, eps=eps)
    dot = (p0n * p1n).sum(dim=-1, keepdim=True).clamp(-1.0 + eps, 1.0 - eps)
    omega = torch.acos(dot)
    so = torch.sin(omega)
    near = so.abs() < 1e-4
    a = torch.sin((1.0 - t) * omega) / so
    b = torch.sin(t * omega) / so
    out = a * p0n + b * p1n
    if near.any():                       # degenerate: plain normalised lerp
        lerp = F.normalize((1.0 - t) * p0n + t * p1n, dim=-1, eps=eps)
        out = torch.where(near, lerp, out)
    return F.normalize(out, dim=-1, eps=eps)


class PersistentSynthState:
    """Cross-batch state for persistent synthetic classes (not an nn.Module).

    Holds the stable pair->column map and the per-speaker embedding memory bank.
    The learnable prototypes W_syn live in the criterion (so DDP syncs them).
    All state here is either deterministic from the (DDP-synced) real prototypes
    W (the pairing) or a local approximation (the bank) -> rank-safe.
    """

    def __init__(self, num_real, max_cols, bank_size=10, pair_strategy="fixed_nn",
                 crp_alpha=1.0, crp_topk=4, reuse_policy="popularity",
                 reuse_power=1.0, candidate_pool="topk", cluster_size=8,
                 source_policy="legacy", observations_per_visit=1,
                 visit_stride=1, source_history_size=4,
                 fresh_start_epoch=1,
                 lifecycle_enabled=False, lifecycle_warmup_epochs=3,
                 lifecycle_min_age_epochs=3, lifecycle_patience_epochs=3,
                 lifecycle_cooldown_epochs=3,
                 lifecycle_min_utility_updates=3,
                 lifecycle_utility_threshold=0.10,
                 lifecycle_collision_max_cos=1.01,
                 adaptive_alpha=False, adaptive_alpha_min=0.25,
                 adaptive_alpha_max=4.0, adaptive_alpha_gain=1.0,
                 adaptive_alpha_target_useful=0.50,
                 creation_mass_policy="popularity"):
        self.num_real = int(num_real)
        self.max_cols = int(max_cols)
        self.bank_size = int(bank_size)
        self.pair_strategy = pair_strategy
        self.crp_alpha = float(crp_alpha)
        self.crp_topk = int(crp_topk)
        self.reuse_policy = str(reuse_policy)
        if self.reuse_policy not in {"popularity", "powered", "uniform", "fisher_ucb"}:
            raise ValueError(
                "reuse_policy must be 'popularity', 'powered', 'uniform', or 'fisher_ucb'"
            )
        self.reuse_power = float(reuse_power)
        if not 0.0 <= self.reuse_power <= 1.0:
            raise ValueError("reuse_power must be in [0, 1]")
        self.creation_mass_policy = str(creation_mass_policy)
        if self.creation_mass_policy not in {"popularity", "count"}:
            raise ValueError("creation_mass_policy must be 'popularity' or 'count'")
        self.candidate_pool = str(candidate_pool)
        self.cluster_size = int(cluster_size)
        if self.candidate_pool not in {"topk", "cluster"}:
            raise ValueError("candidate_pool must be 'topk' or 'cluster'")
        if self.candidate_pool == "cluster" and self.pair_strategy != "crp":
            raise ValueError(
                "candidate_pool='cluster' requires pair_strategy='crp'"
            )
        if self.candidate_pool == "cluster" and self.cluster_size < 2:
            raise ValueError("cluster_size must be >= 2")
        self.source_policy = str(source_policy)
        if self.source_policy not in {"legacy", "fresh_both"}:
            raise ValueError(
                "source_policy must be 'legacy' or 'fresh_both'"
            )
        self.observations_per_visit = int(observations_per_visit)
        if self.observations_per_visit < 1:
            raise ValueError("observations_per_visit must be positive")
        self.visit_stride = int(visit_stride)
        if self.visit_stride < 1:
            raise ValueError("visit_stride must be positive")
        self.source_history_size = int(source_history_size)
        if self.source_history_size < 1:
            raise ValueError("source_history_size must be positive")
        self.fresh_start_epoch = int(fresh_start_epoch)
        if self.fresh_start_epoch < 0:
            raise ValueError("fresh_start_epoch must be non-negative")
        self.lifecycle_enabled = bool(lifecycle_enabled)
        self.lifecycle_warmup_epochs = int(lifecycle_warmup_epochs)
        self.lifecycle_min_age_epochs = int(lifecycle_min_age_epochs)
        self.lifecycle_patience_epochs = int(lifecycle_patience_epochs)
        self.lifecycle_cooldown_epochs = int(lifecycle_cooldown_epochs)
        self.lifecycle_min_utility_updates = int(
            lifecycle_min_utility_updates
        )
        self.lifecycle_utility_threshold = float(
            lifecycle_utility_threshold
        )
        self.lifecycle_collision_max_cos = float(
            lifecycle_collision_max_cos
        )
        self.adaptive_alpha = bool(adaptive_alpha)
        self.adaptive_alpha_min = float(adaptive_alpha_min)
        self.adaptive_alpha_max = float(adaptive_alpha_max)
        self.adaptive_alpha_gain = float(adaptive_alpha_gain)
        self.adaptive_alpha_target_useful = float(
            adaptive_alpha_target_useful
        )
        self._validate_lifecycle_config()
        self.lifecycle_epoch = -1
        self.effective_alpha = self.crp_alpha
        self.pair_created_epoch = {}
        self.pair_last_visit_epoch = {}
        self.pair_retired_until_epoch = {}
        self.retired_total = 0
        self.retired_by_reason = defaultdict(int)
        self.last_retired = []
        self.released_cols = set()
        self.last_recycled_cols = []
        self.last_useful_ratio = 0.0
        self.cluster_assign = []
        self.bank = defaultdict(lambda: deque(maxlen=self.bank_size))
        self.bank_source_ids = defaultdict(
            lambda: deque(maxlen=self.bank_size)
        )
        self._anonymous_source_counter = 0
        self.pair_source_history = {}
        self.pair_col = {}            # frozenset({s,j}) -> col (PERSISTENT, never reassigned)
        self.col_pair = {}            # inverse map used by DDP tensor reductions
        self.pair_t = {}              # pair -> frozen geodesic coordinate at creation
        self.spk_partner = {}         # s -> NN(s) for the current epoch
        self.candidate_pairs = defaultdict(list)  # s -> candidate pair keys
        self.created_pairs = set()     # pairs that have produced at least one synthetic sample
        self.pair_visits = defaultdict(int)
        self.total_pair_visits = 0
        self.pair_reward_sum = defaultdict(float)
        self.pair_reward_updates = defaultdict(int)
        self.total_reward_updates = 0
        self.pair_last_p = {}
        self.activated_cols = set()   # columns used this epoch (reset each epoch)
        self._reset_pending()
        self.last_stats = self._empty_stats()

    def _validate_lifecycle_config(self):
        if self.lifecycle_warmup_epochs < 0:
            raise ValueError("lifecycle_warmup_epochs must be non-negative")
        if self.lifecycle_min_age_epochs < 0:
            raise ValueError("lifecycle_min_age_epochs must be non-negative")
        if self.lifecycle_patience_epochs < 1:
            raise ValueError("lifecycle_patience_epochs must be positive")
        if self.lifecycle_cooldown_epochs < 1:
            raise ValueError("lifecycle_cooldown_epochs must be positive")
        if self.lifecycle_min_utility_updates < 1:
            raise ValueError(
                "lifecycle_min_utility_updates must be positive"
            )
        if not 0.0 <= self.lifecycle_utility_threshold <= 1.0:
            raise ValueError(
                "lifecycle_utility_threshold must be in [0, 1]"
            )
        if not self.adaptive_alpha_min > 0.0:
            raise ValueError("adaptive_alpha_min must be positive")
        if self.adaptive_alpha_max < self.adaptive_alpha_min:
            raise ValueError(
                "adaptive_alpha_max must be >= adaptive_alpha_min"
            )
        if self.adaptive_alpha_gain < 0.0:
            raise ValueError("adaptive_alpha_gain must be non-negative")
        if not 0.0 <= self.adaptive_alpha_target_useful <= 1.0:
            raise ValueError(
                "adaptive_alpha_target_useful must be in [0, 1]"
            )

    @staticmethod
    @torch.no_grad()
    def _spherical_kmeans(points, num_clusters, iters=20, seed=0):
        """Deterministic cosine k-means over unit prototype rows."""
        points = F.normalize(
            points.detach().to(dtype=torch.float32, device="cpu"), dim=1
        )
        num_points = points.size(0)
        num_clusters = max(1, min(int(num_clusters), num_points))
        generator = torch.Generator().manual_seed(int(seed))

        first = int(torch.randint(num_points, (1,), generator=generator))
        centers = [points[first]]
        for _ in range(1, num_clusters):
            similarity = torch.stack(
                [points @ center for center in centers], dim=1
            ).max(dim=1).values
            distance = (1.0 - similarity).clamp(min=0.0)
            total = float(distance.sum())
            probabilities = (
                distance / total
                if total > 0
                else torch.full((num_points,), 1.0 / num_points)
            )
            index = int(torch.multinomial(
                probabilities, 1, generator=generator
            ))
            centers.append(points[index])
        centers = torch.stack(centers, dim=0)

        assignment = None
        for _ in range(max(1, int(iters))):
            similarity = points @ F.normalize(centers, dim=1).t()
            new_assignment = similarity.argmax(dim=1)
            if assignment is not None and torch.equal(
                    new_assignment, assignment):
                break
            assignment = new_assignment
            for cluster in range(num_clusters):
                members = points[assignment == cluster]
                if members.size(0) == 0:
                    served = similarity.max(dim=1).values
                    centers[cluster] = points[int(served.argmin())]
                else:
                    centers[cluster] = members.mean(dim=0)
        return [int(cluster) for cluster in assignment.tolist()]

    def _cluster_candidates(self, prototype_rows, cosine):
        """Return each anchor's top-k neighbours inside its natural cluster."""
        num_clusters = max(1, round(self.num_real / self.cluster_size))
        self.cluster_assign = self._spherical_kmeans(
            prototype_rows, num_clusters
        )
        members = defaultdict(list)
        for speaker, cluster in enumerate(self.cluster_assign):
            members[cluster].append(speaker)

        k = max(1, min(self.crp_topk, self.num_real - 1))
        candidates = {}
        for speaker in range(self.num_real):
            neighbours = [
                other for other in members[self.cluster_assign[speaker]]
                if other != speaker
            ]
            if neighbours:
                neighbours.sort(
                    key=lambda other: float(cosine[speaker][other]),
                    reverse=True,
                )
                candidates[speaker] = neighbours[:k]
            else:
                candidates[speaker] = [self.spk_partner[speaker]]
        return candidates

    def _mean_utility(self, key):
        updates = self.pair_reward_updates[key]
        if updates <= 0:
            return None
        return self.pair_reward_sum[key] / updates

    @torch.no_grad()
    def _nonparent_collision(self, key, col, W, W_syn):
        if W_syn is None or self.lifecycle_collision_max_cos > 1.0:
            return -1.0
        real = F.normalize(W.detach(), dim=0)
        synthetic = F.normalize(W_syn[:, int(col)].detach(), dim=0)
        similarity = synthetic @ real
        mask = torch.ones(self.num_real, dtype=torch.bool, device=real.device)
        for parent in self._members(key):
            mask[int(parent)] = False
        if not bool(mask.any()):
            return -1.0
        return float(similarity[mask].max())

    def _retirement_reason(self, key, W, W_syn):
        created_epoch = self.pair_created_epoch.get(
            key, self.lifecycle_epoch
        )
        age = self.lifecycle_epoch - created_epoch
        if age < self.lifecycle_min_age_epochs:
            return None

        col = self.pair_col.get(key)
        collision = (
            self._nonparent_collision(key, col, W, W_syn)
            if col is not None else -1.0
        )
        if collision >= self.lifecycle_collision_max_cos:
            return "collision"

        last_visit = self.pair_last_visit_epoch.get(key, created_epoch)
        if self.lifecycle_epoch - last_visit >= self.lifecycle_patience_epochs:
            return "inactive"

        utility = self._mean_utility(key)
        if (
            self.pair_reward_updates[key]
            >= self.lifecycle_min_utility_updates
            and utility is not None
            and utility < self.lifecycle_utility_threshold
        ):
            return "low_utility"
        return None

    def _drop_pair(self, key, reason):
        col = self.pair_col.pop(key, None)
        if col is not None:
            self.col_pair.pop(int(col), None)
            self.released_cols.add(int(col))
        self.created_pairs.discard(key)
        self.pair_visits.pop(key, None)
        self.pair_reward_sum.pop(key, None)
        self.pair_reward_updates.pop(key, None)
        self.pair_last_p.pop(key, None)
        self.pair_t.pop(key, None)
        self.pair_created_epoch.pop(key, None)
        self.pair_last_visit_epoch.pop(key, None)
        self.pair_source_history.pop(key, None)
        self.pair_retired_until_epoch[key] = (
            self.lifecycle_epoch + self.lifecycle_cooldown_epochs
        )
        self.retired_total += 1
        self.retired_by_reason[str(reason)] += 1
        return col

    def _retire_lifecycle_pairs(self, W, W_syn):
        self.last_retired = []
        if (
            not self.lifecycle_enabled
            or self.lifecycle_epoch < self.lifecycle_warmup_epochs
        ):
            return
        for key in sorted(self.created_pairs, key=self._serialise_key):
            reason = self._retirement_reason(key, W, W_syn)
            if reason is None:
                continue
            col = self._drop_pair(key, reason)
            self.last_retired.append((key, col, reason))

    def _update_effective_alpha(self):
        self.effective_alpha = self.crp_alpha
        self.last_useful_ratio = 0.0
        if (
            not self.lifecycle_enabled
            or not self.adaptive_alpha
            or self.lifecycle_epoch < self.lifecycle_warmup_epochs
        ):
            return
        eligible = [
            key for key in self.created_pairs
            if self.pair_reward_updates[key]
            >= self.lifecycle_min_utility_updates
        ]
        if not eligible:
            return
        useful = sum(
            self._mean_utility(key) >= self.lifecycle_utility_threshold
            for key in eligible
        )
        self.last_useful_ratio = float(useful) / len(eligible)
        raw = self.crp_alpha * math.exp(
            self.adaptive_alpha_gain
            * (self.adaptive_alpha_target_useful - self.last_useful_ratio)
        )
        self.effective_alpha = min(
            self.adaptive_alpha_max,
            max(self.adaptive_alpha_min, raw),
        )

    @torch.no_grad()
    def rebuild_pairing(self, W, W_syn=None):
        """Recompute candidate pair sets from current real prototypes W (D, C).

        Columns are assigned persistently: a pair already in `pair_col` keeps its
        column; only genuinely new pairs consume a fresh column (until max_cols).
        Resets the per-epoch activated set. Identical on all DDP ranks because W
        is synchronised at the epoch boundary.
        """
        self.lifecycle_epoch += 1
        self._retire_lifecycle_pairs(W, W_syn)
        self._update_effective_alpha()

        Wn = F.normalize(W.detach(), dim=0)          # (D, C)
        cos = Wn.t() @ Wn                            # (C, C)
        cos.fill_diagonal_(-2.0)
        k = max(1, min(self.crp_topk, self.num_real - 1))
        topk_idx = cos.topk(k=k, dim=1).indices.tolist()
        self.spk_partner = {s: int(topk_idx[s][0]) for s in range(self.num_real)}
        self.candidate_pairs = defaultdict(list)

        # Columns reserved for candidates that were never visited carry no
        # learned pseudo-class identity and can be safely recycled. Created
        # classes keep their columns until an explicit lifecycle retirement.
        self.pair_col = {
            key: col for key, col in self.pair_col.items()
            if key in self.created_pairs
        }
        self.pair_t = {
            key: value for key, value in self.pair_t.items()
            if key in self.pair_col
        }
        self.col_pair = {col: key for key, col in self.pair_col.items()}

        if self.pair_strategy == "crp" and self.candidate_pool == "cluster":
            per_anchor = self._cluster_candidates(Wn.t(), cos)
        else:
            per_anchor = None
            self.cluster_assign = []

        all_candidate_keys = set()
        for s in range(self.num_real):
            partners = [self.spk_partner[s]]
            if self.pair_strategy == "crp":
                partners = (
                    [int(j) for j in per_anchor[s]]
                    if per_anchor is not None
                    else [int(j) for j in topk_idx[s]]
                )
            for j in partners:
                key = self._key(s, j)
                if self.pair_retired_until_epoch.get(key, -1) > self.lifecycle_epoch:
                    continue
                all_candidate_keys.add(key)
                if key not in self.candidate_pairs[s]:
                    self.candidate_pairs[s].append(key)

        # Reserve coverage pairs before the remaining candidates. A plain
        # global sort can spend a small registry entirely on low-index pairs,
        # leaving some anchors without any assigned column. Coverage-first
        # reservation keeps synth_max_factor=1 usable while preserving a
        # deterministic pair->column map on every DDP rank. Reserving a column
        # does not create a CRP class; creation still requires a committed visit.
        covered_speakers = set()
        for key in self.pair_col:
            covered_speakers.update(self._members(key))

        reservation_order = []
        reservation_set = set()
        for speaker in range(self.num_real):
            if speaker in covered_speakers:
                continue
            candidates = self.candidate_pairs.get(speaker, [])
            if not candidates:
                continue
            key = candidates[0]
            if key not in self.pair_col and key not in reservation_set:
                reservation_order.append(key)
                reservation_set.add(key)
            covered_speakers.update(self._members(key))

        for key in sorted(all_candidate_keys, key=self._serialise_key):
            if key not in self.pair_col and key not in reservation_set:
                reservation_order.append(key)
                reservation_set.add(key)

        free_cols = iter(sorted(set(range(self.max_cols)) - set(self.col_pair)))
        newly_reserved = []
        for key in reservation_order:
            try:
                col = next(free_cols)
            except StopIteration:
                break
            self.pair_col[key] = col
            self.col_pair[col] = key
            newly_reserved.append((key, col))

        newly_reserved_cols = {int(col) for _, col in newly_reserved}
        self.last_recycled_cols = sorted(
            self.released_cols.intersection(newly_reserved_cols)
        )
        self.released_cols.difference_update(self.last_recycled_cols)

        self._rebuild_pairs_by_speaker()
        self.activated_cols = set()
        self.last_stats = self._empty_stats()
        return newly_reserved

    def seed_fixed_bank(self, target_cols, slerp_low=0.3, slerp_high=0.7, seed=42):
        """Deterministically activate up to ``target_cols`` pairs round-robin across speakers.

        Separates the created synthetic identity count (fixed to ``target_cols``) from the
        subsequent exposure distribution governed by ``reuse_policy`` / ``reuse_power``.
        """
        cap = max(0, min(int(target_cols), self.max_cols))
        if cap == 0:
            return 0
        # Build balanced round-robin candidate order: rank 0 for all speakers, then rank 1, etc.
        ordered_keys = []
        seen = set(self.created_pairs)
        max_rank = max((len(v) for v in self.candidate_pairs.values()), default=0)
        for rank in range(max_rank):
            for s in range(self.num_real):
                cands = self.candidate_pairs.get(s, ())
                if rank < len(cands):
                    k = cands[rank]
                    if k not in seen:
                        seen.add(k)
                        ordered_keys.append(k)
        # Reclaim unvisited candidate columns beyond existing created pairs, then fill round-robin
        self.pair_col = {k: c for k, c in self.pair_col.items() if k in self.created_pairs}
        self.col_pair = {c: k for k, c in self.pair_col.items()}
        free_cols = iter(sorted(set(range(self.max_cols)) - set(self.col_pair)))
        rng = random.Random(int(seed) + max(0, len(self.created_pairs)))
        for key in ordered_keys:
            if len(self.created_pairs) >= cap:
                break
            col = self.pair_col.get(key)
            if col is None:
                try:
                    col = next(free_cols)
                except StopIteration:
                    break
                self.pair_col[key] = col
                self.col_pair[col] = key
            self.created_pairs.add(key)
            self.pair_created_epoch.setdefault(key, self.lifecycle_epoch)
            if key not in self.pair_t:
                self.pair_t[key] = float(slerp_low + (slerp_high - slerp_low) * rng.random())
        # Keep remaining uncreated candidates out of creation when bank is pinned at cap
        if len(self.created_pairs) >= cap:
            created_set = set(self.created_pairs)
            for s in range(self.num_real):
                self.candidate_pairs[s] = [k for k in self.candidate_pairs.get(s, ()) if k in created_set]
        self._rebuild_pairs_by_speaker()
        return len(self.created_pairs)

    def occupancy_audit(self):
        """Return separate identity creation metrics and exposure distribution metrics."""
        n_alloc = len(self.pair_col)
        n_created = len(self.created_pairs)
        visits = sorted(int(self.pair_visits[k]) for k in self.created_pairs if self.pair_visits[k] > 0)
        total_v = float(sum(visits))
        n_v = len(visits)
        if n_v > 1 and total_v > 0.0:
            probs = [v / total_v for v in visits]
            raw_ent = -sum(p * math.log(p + 1e-12) for p in probs)
            norm_ent = raw_ent / math.log(n_v)
            perplexity = math.exp(raw_ent)
            gini_num = sum((2 * (i + 1) - n_v - 1) * v for i, v in enumerate(visits))
            gini = float(gini_num) / (float(n_v) * total_v)
        elif n_v == 1 and total_v > 0.0:
            norm_ent = 0.0
            perplexity = 1.0
            gini = 0.0
        else:
            norm_ent = 0.0
            perplexity = 0.0
            gini = 0.0
        median_v = float(visits[n_v // 2]) if n_v else 0.0
        p90_v = float(visits[min(n_v - 1, int(math.floor(0.9 * (n_v - 1))))]) if n_v else 0.0
        eff_beta = 0.0 if self.reuse_policy == "uniform" else (
            self.reuse_power if self.reuse_policy == "powered" else 1.0
        )
        return {
            "crp_num_allocated": float(n_alloc),
            "crp_num_created": float(n_created),
            "crp_capacity": float(self.max_cols),
            "crp_creation_utilization": float(n_created) / float(max(1, self.max_cols)),
            "crp_beta": float(eff_beta),
            "crp_total_visits": float(total_v),
            "crp_mean_visits": float(total_v) / float(max(1, n_v)),
            "crp_min_visits": float(visits[0]) if n_v else 0.0,
            "crp_median_visits": median_v,
            "crp_p90_visits": p90_v,
            "crp_max_visits": float(visits[-1]) if n_v else 0.0,
            "crp_pair_visit_entropy": float(norm_ent),
            "crp_exposure_perplexity": float(perplexity),
            "crp_exposure_gini": float(gini),
        }

    @staticmethod
    def _key(s, j):
        return frozenset((int(s), int(j))) if s != j else frozenset((int(s),))

    @staticmethod
    def _serialise_key(key):
        return tuple(sorted(int(v) for v in key))

    @staticmethod
    def _deserialise_key(values):
        return frozenset(int(v) for v in values)

    @staticmethod
    def _members(key):
        vals = tuple(key)
        if len(vals) == 1:
            return vals[0], vals[0]
        return vals[0], vals[1]

    def freshness_active(self):
        return (
            self.source_policy == "fresh_both"
            and self.lifecycle_epoch >= self.fresh_start_epoch
        )

    @staticmethod
    def normalise_source_ids(source_paths, batch_size, required=False):
        if source_paths is None:
            if required:
                raise ValueError(
                    "fresh_both source policy requires batch['path']"
                )
            return [f"batch:{index}" for index in range(batch_size)]
        if len(source_paths) != batch_size:
            raise ValueError(
                "source path count does not match embedding batch: "
                f"{len(source_paths)} != {batch_size}"
            )
        return [str(path) for path in source_paths]

    def _history_for(self, key, speaker):
        per_speaker = self.pair_source_history.setdefault(key, {})
        if int(speaker) not in per_speaker:
            per_speaker[int(speaker)] = deque(
                maxlen=self.source_history_size
            )
        return per_speaker[int(speaker)]

    def _source_candidates(
        self,
        speaker,
        idx_in_batch,
        source_ids,
        *,
        preferred_batch_index=None,
    ):
        refs = []
        seen = set()
        batch_indices = list(idx_in_batch.get(int(speaker), []))
        if (
            preferred_batch_index is not None
            and preferred_batch_index in batch_indices
        ):
            batch_indices.remove(preferred_batch_index)
            batch_indices.insert(0, preferred_batch_index)
        for batch_index in batch_indices:
            source_id = source_ids[int(batch_index)]
            if source_id in seen:
                continue
            seen.add(source_id)
            refs.append(SourceRef(
                speaker=int(speaker),
                source_id=source_id,
                location="batch",
                batch_index=int(batch_index),
            ))
        for source_id in reversed(self.bank_source_ids[int(speaker)]):
            if source_id in seen:
                continue
            seen.add(source_id)
            refs.append(SourceRef(
                speaker=int(speaker),
                source_id=str(source_id),
                location="bank",
            ))
        return refs

    def _legacy_partner_ref(self, speaker, idx_in_batch, source_ids):
        candidates = self._source_candidates(
            speaker, idx_in_batch, source_ids
        )
        return candidates[0] if candidates else None

    def plan_sources(
        self,
        key,
        col,
        event,
        anchor_speaker,
        partner_speaker,
        anchor_batch_index,
        idx_in_batch,
        source_ids,
        reserved,
    ):
        """Build one visit while keeping both parent recordings traceable."""
        if not self.freshness_active():
            left = SourceRef(
                speaker=int(anchor_speaker),
                source_id=source_ids[int(anchor_batch_index)],
                location="batch",
                batch_index=int(anchor_batch_index),
            )
            right = self._legacy_partner_ref(
                partner_speaker, idx_in_batch, source_ids
            )
            if right is None:
                return []
            return [SynthSelection(
                key=key,
                col=int(col),
                event=event,
                left=left,
                right=right,
                visit_size=1,
                visit_sources=((left, right),),
            )]

        count = self.observations_per_visit
        left_candidates = self._source_candidates(
            anchor_speaker,
            idx_in_batch,
            source_ids,
            preferred_batch_index=anchor_batch_index,
        )
        right_candidates = self._source_candidates(
            partner_speaker, idx_in_batch, source_ids
        )
        left_blocked = set(self._history_for(key, anchor_speaker))
        right_blocked = set(self._history_for(key, partner_speaker))
        left_blocked.update(reserved[(key, int(anchor_speaker))])
        right_blocked.update(reserved[(key, int(partner_speaker))])

        left = [ref for ref in left_candidates if ref.source_id not in left_blocked]
        right = [ref for ref in right_candidates if ref.source_id not in right_blocked]
        rejected = (len(left_candidates) - len(left)) + (
            len(right_candidates) - len(right)
        )
        if hasattr(self, "_batch_stats"):
            self._batch_stats["source_reuse_rejections"] += rejected
        if len(left) < count or len(right) < count:
            if hasattr(self, "_batch_stats"):
                self._batch_stats["fresh_visit_skips"] += 1
            return []

        left = left[:count]
        right = right[:count]
        if any(a.source_id == b.source_id for a, b in zip(left, right)):
            if hasattr(self, "_batch_stats"):
                self._batch_stats["fresh_visit_skips"] += 1
            return []

        reserved[(key, int(anchor_speaker))].update(
            ref.source_id for ref in left
        )
        reserved[(key, int(partner_speaker))].update(
            ref.source_id for ref in right
        )
        source_pairs = tuple(zip(left, right))
        return [
            SynthSelection(
                key=key,
                col=int(col),
                event=event,
                left=left_ref,
                right=right_ref,
                visit_size=count if index == 0 else 0,
                visit_sources=source_pairs if index == 0 else (),
            )
            for index, (left_ref, right_ref) in enumerate(source_pairs)
        ]

    def resolve_source(self, ref, x):
        if ref.location == "batch":
            return x[int(ref.batch_index)]
        ids = list(self.bank_source_ids[int(ref.speaker)])
        values = list(self.bank[int(ref.speaker)])
        for source_id, embedding in zip(reversed(ids), reversed(values)):
            if source_id == ref.source_id:
                return embedding.to(x.device)
        return None

    def _other(self, key, s):
        a, b = self._members(key)
        return b if int(s) == a else a

    def _ensure_col(self, key):
        if key not in self.pair_col and len(self.pair_col) < self.max_cols:
            used = set(self.pair_col.values())
            col = next(c for c in range(self.max_cols) if c not in used)
            self.pair_col[key] = col
            self.col_pair[col] = key
        return self.pair_col.get(key)

    def _rebuild_pairs_by_speaker(self):
        self.pairs_by_spk = defaultdict(list)
        self.col_pair = {}
        for key in self.pair_col:
            self.col_pair[self.pair_col[key]] = key
            a, b = self._members(key)
            self.pairs_by_spk[a].append(key)
            if b != a:
                self.pairs_by_spk[b].append(key)

    def col_of(self, s):
        """Return (col, partner) for speaker s under the current epoch pairing.
        Returns (None, None) if the pair has no column (table full / not built)."""
        key, col, j, _ = self.select_pair(s)
        if key is None:
            return None, None
        return col, j

    def _ucb_score(self, key):
        """Standard UCB1 score for one persistent synthetic class."""
        n = self.pair_reward_updates[key]
        if n <= 0:
            return float("inf")
        total_updates = max(2, self.total_reward_updates)
        mean_reward = self.pair_reward_sum[key] / n
        return mean_reward + math.sqrt(2.0 * math.log(total_updates) / n)

    def _select_reusable(self, keys):
        if not keys:
            return None
        if self.reuse_policy == "fisher_ucb":
            # Stable tie breaks make the policy reproducible and avoid adding a
            # second exploration hyperparameter on top of standard UCB1.
            return min(
                keys,
                key=lambda key: (
                    -self._ucb_score(key),
                    self.pair_visits[key],
                    self._serialise_key(key),
                ),
            )
        weights = [self._reuse_mass(key) for key in keys]
        return random.choices(keys, weights=weights, k=1)[0]

    def _reuse_mass(self, key):
        """Occupancy mass used by create-vs-reuse and reusable-class sampling."""
        if self.reuse_policy == "uniform" or self.reuse_power == 0.0:
            return 1.0
        visits = float(max(1, self.pair_visits[key]))
        if self.reuse_policy == "powered":
            return visits ** self.reuse_power
        return visits

    def select_pair(self, s):
        """Choose a synthetic pair for anchor speaker s.

        fixed_nn: always use the current nearest-neighbour pair.
        crp: choose between reusing an introduced pair containing s and creating
        a new top-k-neighbour pair, with alpha controlling the create mass.
        Returns (key, col, partner, event), where event is "new" or "reuse".
        The caller commits the visit only after a usable partner embedding exists.
        """
        s = int(s)
        if self.pair_strategy != "crp":
            j = self.spk_partner.get(s)
            if j is None:
                return None, None, None, "none"
            key = self._key(s, j)
            col = self._ensure_col(key)
            event = "reuse" if key in self.created_pairs else "new"
            return key, col, j, event

        candidates = list(self.candidate_pairs.get(s, []))
        if not candidates:
            return self._select_assigned_fallback(s)

        assigned = [k for k in candidates if k in self.pair_col]
        existing = [k for k in assigned if k in self.created_pairs]
        novel = [k for k in assigned if k not in self.created_pairs]

        if existing and novel:
            if self.creation_mass_policy == "count":
                existing_mass = float(len(existing))
            else:
                existing_mass = sum(self._reuse_mass(key) for key in existing)
            p_new = self.effective_alpha / (
                existing_mass + self.effective_alpha
            )
            choose_new = random.random() < p_new
        else:
            choose_new = bool(novel)

        if choose_new:
            key = random.choice(novel)
            col = self.pair_col[key]
            event = "new"
        else:
            if not existing:
                reusable = assigned or self.pairs_by_spk.get(s, [])
                if not reusable:
                    return None, None, None, "none"
                key = random.choice(reusable)
                return key, self.pair_col[key], self._other(key, s), "reuse"
            key = self._select_reusable(existing)
            event = "reuse"
            col = self.pair_col[key]

        return key, col, self._other(key, s), event

    def _select_assigned_fallback(self, s):
        """Reuse any already assigned pair for s when top-k creation is blocked.

        This keeps training valid after the synthetic table reaches max_cols.
        """
        s = int(s)
        reusable = [
            key for key in self.pairs_by_spk.get(s, [])
            if key in self.created_pairs
        ]
        if reusable:
            key = self._select_reusable(reusable)
            return key, self.pair_col[key], self._other(key, s), "reuse"
        j = self.spk_partner.get(s)
        if j is None:
            return None, None, None, "none"
        key = self._key(s, j)
        col = self.pair_col.get(key)
        if col is None:
            return None, None, None, "none"
        event = "reuse" if key in self.created_pairs else "new"
        return key, col, j, event

    def commit_visit(
        self,
        key,
        col,
        event,
        source,
        *,
        source_pairs=(),
        num_observations=1,
    ):
        """Stage one successful visit; global state is committed after DDP sync."""
        self._pending_visits[int(col)] += 1
        self._pending_activated.add(int(col))
        self.activated_cols.add(int(col))
        self._batch_stats["num_synth"] += int(num_observations)
        if event == "new":
            self._batch_stats["new"] += 1
        elif event == "reuse":
            self._batch_stats["reuse"] += 1
        source_kinds = [source]
        if source_pairs:
            source_kinds = [
                "bank"
                if left.location == "bank" or right.location == "bank"
                else "batch"
                for left, right in source_pairs
            ]
        self._batch_stats["bank"] += source_kinds.count("bank")
        self._batch_stats["batch"] += source_kinds.count("batch")
        if self.freshness_active():
            self._batch_stats["fresh_visits"] += 1
            self._batch_stats["fresh_observations"] += int(
                num_observations
            )
            for left, right in source_pairs:
                self._pending_sources.extend((
                    (
                        self._serialise_key(key),
                        int(left.speaker),
                        left.source_id,
                    ),
                    (
                        self._serialise_key(key),
                        int(right.speaker),
                        right.source_id,
                    ),
                ))

    def begin_batch_stats(self, batch_size):
        self._reset_pending()
        self._batch_stats = {
            "batch_size": int(batch_size),
            "num_synth": 0,
            "new": 0,
            "reuse": 0,
            "bank": 0,
            "batch": 0,
            "fresh_visits": 0,
            "fresh_observations": 0,
            "fresh_visit_skips": 0,
            "source_reuse_rejections": 0,
            "utility_sum": 0.0,
            "utility_count": 0,
        }

    def _reset_pending(self):
        self._pending_visits = defaultdict(int)
        self._pending_reward_sum = defaultdict(float)
        self._pending_reward_count = defaultdict(int)
        self._pending_p_sum = defaultdict(float)
        self._pending_p_count = defaultdict(int)
        self._pending_activated = set()
        self._pending_sources = []

    @torch.no_grad()
    def record_utilities(self, cols, probabilities, fisher_utilities):
        """Stage bounded class-level rewards from the current joint-L_syn logits.

        One arm pull is one class exposure on one rank. Repeated samples of the
        same class in a batch are averaged before the Fisher utility and positive
        learning-progress signal are combined.
        """
        grouped_p = defaultdict(list)
        grouped_u = defaultdict(list)
        for col, probability, utility in zip(
                cols, probabilities.detach().cpu().tolist(),
                fisher_utilities.detach().cpu().tolist()):
            grouped_p[int(col)].append(float(probability))
            grouped_u[int(col)].append(float(utility))

        for col, values in grouped_p.items():
            key = self.col_pair.get(col)
            if key is None:
                continue
            mean_p = sum(values) / len(values)
            mean_fisher = sum(grouped_u[col]) / len(grouped_u[col])
            previous_p = self.pair_last_p.get(key)
            progress = 0.0 if previous_p is None else max(0.0, mean_p - previous_p)
            reward = max(mean_fisher, progress)
            reward = min(1.0, max(0.0, reward))

            self._pending_reward_sum[col] += reward
            self._pending_reward_count[col] += 1
            self._pending_p_sum[col] += mean_p
            self._pending_p_count[col] += 1
            self._batch_stats["utility_sum"] += reward
            self._batch_stats["utility_count"] += 1

    @torch.no_grad()
    def synchronize_pending(self, device):
        """All-reduce visit/reward deltas so every DDP rank has one CRP state."""
        distributed = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
        if not distributed:
            device = torch.device("cpu")
        pending = torch.zeros((6, self.max_cols), dtype=torch.float64, device=device)
        for col, count in self._pending_visits.items():
            pending[0, col] = count
        for col, value in self._pending_reward_sum.items():
            pending[1, col] = value
        for col, count in self._pending_reward_count.items():
            pending[2, col] = count
        for col, value in self._pending_p_sum.items():
            pending[3, col] = value
        for col, count in self._pending_p_count.items():
            pending[4, col] = count
        for col in self._pending_activated:
            pending[5, col] = 1.0

        if distributed:
            dist.all_reduce(pending, op=dist.ReduceOp.SUM)

        source_records = list(self._pending_sources)
        if distributed:
            gathered = [None for _ in range(dist.get_world_size())]
            dist.all_gather_object(gathered, source_records)
            source_records = [
                record for rank_records in gathered for record in rank_records
            ]
        for key_values, speaker, source_id in source_records:
            key = self._deserialise_key(key_values)
            history = self._history_for(key, int(speaker))
            if source_id in history:
                history.remove(source_id)
            history.append(source_id)

        changed = torch.nonzero(pending.abs().sum(dim=0) > 0, as_tuple=False)
        for col in changed.flatten().cpu().tolist():
            key = self.col_pair.get(int(col))
            if key is None:
                continue
            visits = int(round(pending[0, col].item()))
            if visits > 0:
                if key not in self.created_pairs:
                    self.pair_created_epoch[key] = self.lifecycle_epoch
                self.created_pairs.add(key)
                self.pair_visits[key] += visits
                self.total_pair_visits += visits
                self.pair_last_visit_epoch[key] = self.lifecycle_epoch
            reward_count = int(round(pending[2, col].item()))
            if reward_count > 0:
                self.pair_reward_sum[key] += pending[1, col].item()
                self.pair_reward_updates[key] += reward_count
                self.total_reward_updates += reward_count
            p_count = int(round(pending[4, col].item()))
            if p_count > 0:
                self.pair_last_p[key] = pending[3, col].item() / p_count
            if pending[5, col].item() > 0:
                self.activated_cols.add(int(col))

        self._reset_pending()
        return self.finalize_batch_stats()

    def finalize_batch_stats(self):
        bs = max(1, self._batch_stats["batch_size"])
        ns = max(1, self._batch_stats["num_synth"])
        visits = [self.pair_visits[k] for k in self.created_pairs if self.pair_visits[k] > 0]
        total = float(sum(visits))
        if len(visits) > 1 and total > 0:
            probs = [v / total for v in visits]
            entropy = -sum(p * math.log(p + 1e-12) for p in probs) / math.log(len(probs))
        else:
            entropy = 0.0
        created = max(1, len(self.created_pairs))
        utility_count = max(1, self._batch_stats["utility_count"])
        scored = [
            self._ucb_score(key) for key in self.created_pairs
            if self.pair_reward_updates[key] > 0
        ]
        self.last_stats = {
            "synth_table_size": float(len(self.created_pairs)),
            "active_synth_cols": float(len(self.activated_cols)),
            "reuse_rate": float(self._batch_stats["reuse"]) / ns,
            "new_pair_rate": float(self._batch_stats["new"]) / ns,
            "mean_visits_per_pair": float(self.total_pair_visits) / created,
            "pair_visit_entropy": float(entropy),
            "Ns_over_B": float(self._batch_stats["num_synth"]) / bs,
            "bank_hit_rate": float(self._batch_stats["bank"]) / ns,
            "batch_hit_rate": float(self._batch_stats["batch"]) / ns,
            "fresh_visit_rate": float(
                self._batch_stats["fresh_visits"]
            ) / max(
                1,
                self._batch_stats["fresh_visits"]
                + self._batch_stats["fresh_visit_skips"],
            ),
            "fresh_observations": float(
                self._batch_stats["fresh_observations"]
            ),
            "fresh_visit_skips": float(
                self._batch_stats["fresh_visit_skips"]
            ),
            "source_reuse_rejections": float(
                self._batch_stats["source_reuse_rejections"]
            ),
            "mean_fisher_ucb_reward": self._batch_stats["utility_sum"] / utility_count,
            "mean_ucb_score": sum(scored) / max(1, len(scored)),
            "utility_coverage": float(len(scored)) / created,
            "lifecycle_effective_alpha": float(self.effective_alpha),
            "lifecycle_useful_ratio": float(self.last_useful_ratio),
            "lifecycle_retired_epoch": float(len(self.last_retired)),
            "lifecycle_retired_total": float(self.retired_total),
            "lifecycle_retired_low_utility": float(
                self.retired_by_reason["low_utility"]
            ),
            "lifecycle_retired_collision": float(
                self.retired_by_reason["collision"]
            ),
            "lifecycle_retired_inactive": float(
                self.retired_by_reason["inactive"]
            ),
        }
        return self.last_stats

    def _empty_stats(self):
        return {
            "synth_table_size": 0.0,
            "active_synth_cols": 0.0,
            "reuse_rate": 0.0,
            "new_pair_rate": 0.0,
            "mean_visits_per_pair": 0.0,
            "pair_visit_entropy": 0.0,
            "Ns_over_B": 0.0,
            "bank_hit_rate": 0.0,
            "batch_hit_rate": 0.0,
            "fresh_visit_rate": 0.0,
            "fresh_observations": 0.0,
            "fresh_visit_skips": 0.0,
            "source_reuse_rejections": 0.0,
            "mean_fisher_ucb_reward": 0.0,
            "mean_ucb_score": 0.0,
            "utility_coverage": 0.0,
            "lifecycle_effective_alpha": float(self.effective_alpha),
            "lifecycle_useful_ratio": 0.0,
            "lifecycle_retired_epoch": 0.0,
            "lifecycle_retired_total": float(self.retired_total),
            "lifecycle_retired_low_utility": float(
                self.retired_by_reason["low_utility"]
            ),
            "lifecycle_retired_collision": float(
                self.retired_by_reason["collision"]
            ),
            "lifecycle_retired_inactive": float(
                self.retired_by_reason["inactive"]
            ),
        }

    def state_dict(self):
        """Serialise non-module state for Lightning/PyTorch checkpoints.

        The learnable W_syn is saved by the criterion as a normal Parameter.
        This method saves the identity table, visit counts, and memory bank.
        Bank tensors are moved to CPU to keep checkpoints device-agnostic.
        """
        return {
            "num_real": self.num_real,
            "max_cols": self.max_cols,
            "bank_size": self.bank_size,
            "pair_strategy": self.pair_strategy,
            "crp_alpha": self.crp_alpha,
            "crp_topk": self.crp_topk,
            "reuse_policy": self.reuse_policy,
            "reuse_power": self.reuse_power,
            "creation_mass_policy": self.creation_mass_policy,
            "candidate_pool": self.candidate_pool,
            "cluster_size": self.cluster_size,
            "source_policy": self.source_policy,
            "observations_per_visit": self.observations_per_visit,
            "visit_stride": self.visit_stride,
            "source_history_size": self.source_history_size,
            "fresh_start_epoch": self.fresh_start_epoch,
            "lifecycle_enabled": self.lifecycle_enabled,
            "lifecycle_warmup_epochs": self.lifecycle_warmup_epochs,
            "lifecycle_min_age_epochs": self.lifecycle_min_age_epochs,
            "lifecycle_patience_epochs": self.lifecycle_patience_epochs,
            "lifecycle_cooldown_epochs": self.lifecycle_cooldown_epochs,
            "lifecycle_min_utility_updates": (
                self.lifecycle_min_utility_updates
            ),
            "lifecycle_utility_threshold": self.lifecycle_utility_threshold,
            "lifecycle_collision_max_cos": (
                self.lifecycle_collision_max_cos
            ),
            "adaptive_alpha": self.adaptive_alpha,
            "adaptive_alpha_min": self.adaptive_alpha_min,
            "adaptive_alpha_max": self.adaptive_alpha_max,
            "adaptive_alpha_gain": self.adaptive_alpha_gain,
            "adaptive_alpha_target_useful": (
                self.adaptive_alpha_target_useful
            ),
            "lifecycle_epoch": self.lifecycle_epoch,
            "effective_alpha": self.effective_alpha,
            "cluster_assign": [int(cluster) for cluster in self.cluster_assign],
            "bank": {
                int(spk): [emb.detach().cpu() for emb in queue]
                for spk, queue in self.bank.items()
            },
            "bank_source_ids": {
                int(spk): list(queue)
                for spk, queue in self.bank_source_ids.items()
            },
            "anonymous_source_counter": self._anonymous_source_counter,
            "pair_source_history": [
                (
                    self._serialise_key(key),
                    {
                        int(speaker): list(history)
                        for speaker, history in per_speaker.items()
                    },
                )
                for key, per_speaker in self.pair_source_history.items()
            ],
            "pair_col": [
                (self._serialise_key(key), int(col))
                for key, col in self.pair_col.items()
            ],
            "pair_t": [
                (self._serialise_key(key), float(value))
                for key, value in self.pair_t.items()
            ],
            "spk_partner": {int(s): int(j) for s, j in self.spk_partner.items()},
            "candidate_pairs": {
                int(s): [self._serialise_key(key) for key in keys]
                for s, keys in self.candidate_pairs.items()
            },
            "created_pairs": [self._serialise_key(key) for key in self.created_pairs],
            "pair_visits": [
                (self._serialise_key(key), int(count))
                for key, count in self.pair_visits.items()
            ],
            "total_pair_visits": int(self.total_pair_visits),
            "pair_reward_sum": [
                (self._serialise_key(key), float(value))
                for key, value in self.pair_reward_sum.items()
            ],
            "pair_reward_updates": [
                (self._serialise_key(key), int(value))
                for key, value in self.pair_reward_updates.items()
            ],
            "total_reward_updates": int(self.total_reward_updates),
            "pair_last_p": [
                (self._serialise_key(key), float(value))
                for key, value in self.pair_last_p.items()
            ],
            "pair_created_epoch": [
                (self._serialise_key(key), int(value))
                for key, value in self.pair_created_epoch.items()
            ],
            "pair_last_visit_epoch": [
                (self._serialise_key(key), int(value))
                for key, value in self.pair_last_visit_epoch.items()
            ],
            "pair_retired_until_epoch": [
                (self._serialise_key(key), int(value))
                for key, value in self.pair_retired_until_epoch.items()
            ],
            "retired_total": int(self.retired_total),
            "retired_by_reason": dict(self.retired_by_reason),
            "released_cols": sorted(int(col) for col in self.released_cols),
            "last_useful_ratio": float(self.last_useful_ratio),
            "activated_cols": [int(c) for c in self.activated_cols],
            "last_stats": dict(self.last_stats),
        }

    def load_state_dict(self, state):
        """Restore state saved by state_dict().

        Missing fields are tolerated so older checkpoints can still be loaded.
        """
        if not state:
            return

        self.bank_size = int(state.get("bank_size", self.bank_size))
        self.pair_strategy = state.get("pair_strategy", self.pair_strategy)
        self.crp_alpha = float(state.get("crp_alpha", self.crp_alpha))
        self.crp_topk = int(state.get("crp_topk", self.crp_topk))
        self.reuse_policy = state.get("reuse_policy", self.reuse_policy)
        self.reuse_power = float(state.get("reuse_power", self.reuse_power))
        self.creation_mass_policy = str(state.get("creation_mass_policy", self.creation_mass_policy))
        self.candidate_pool = state.get(
            "candidate_pool", self.candidate_pool
        )
        self.cluster_size = int(state.get("cluster_size", self.cluster_size))
        self.source_policy = str(state.get(
            "source_policy", self.source_policy
        ))
        self.observations_per_visit = int(state.get(
            "observations_per_visit", self.observations_per_visit
        ))
        self.visit_stride = int(state.get(
            "visit_stride", self.visit_stride
        ))
        self.source_history_size = int(state.get(
            "source_history_size", self.source_history_size
        ))
        self.fresh_start_epoch = int(state.get(
            "fresh_start_epoch", self.fresh_start_epoch
        ))
        self.lifecycle_enabled = bool(state.get(
            "lifecycle_enabled", self.lifecycle_enabled
        ))
        self.lifecycle_warmup_epochs = int(state.get(
            "lifecycle_warmup_epochs", self.lifecycle_warmup_epochs
        ))
        self.lifecycle_min_age_epochs = int(state.get(
            "lifecycle_min_age_epochs", self.lifecycle_min_age_epochs
        ))
        self.lifecycle_patience_epochs = int(state.get(
            "lifecycle_patience_epochs", self.lifecycle_patience_epochs
        ))
        self.lifecycle_cooldown_epochs = int(state.get(
            "lifecycle_cooldown_epochs", self.lifecycle_cooldown_epochs
        ))
        self.lifecycle_min_utility_updates = int(state.get(
            "lifecycle_min_utility_updates",
            self.lifecycle_min_utility_updates,
        ))
        self.lifecycle_utility_threshold = float(state.get(
            "lifecycle_utility_threshold", self.lifecycle_utility_threshold
        ))
        self.lifecycle_collision_max_cos = float(state.get(
            "lifecycle_collision_max_cos",
            self.lifecycle_collision_max_cos,
        ))
        self.adaptive_alpha = bool(state.get(
            "adaptive_alpha", self.adaptive_alpha
        ))
        self.adaptive_alpha_min = float(state.get(
            "adaptive_alpha_min", self.adaptive_alpha_min
        ))
        self.adaptive_alpha_max = float(state.get(
            "adaptive_alpha_max", self.adaptive_alpha_max
        ))
        self.adaptive_alpha_gain = float(state.get(
            "adaptive_alpha_gain", self.adaptive_alpha_gain
        ))
        self.adaptive_alpha_target_useful = float(state.get(
            "adaptive_alpha_target_useful",
            self.adaptive_alpha_target_useful,
        ))
        self.lifecycle_epoch = int(state.get(
            "lifecycle_epoch", self.lifecycle_epoch
        ))
        self.effective_alpha = float(state.get(
            "effective_alpha", self.crp_alpha
        ))
        self.cluster_assign = [
            int(cluster) for cluster in state.get("cluster_assign", [])
        ]

        self.bank = defaultdict(lambda: deque(maxlen=self.bank_size))
        for spk, queue in state.get("bank", {}).items():
            self.bank[int(spk)] = deque(
                [emb.detach().cpu() for emb in queue],
                maxlen=self.bank_size,
            )
        self.bank_source_ids = defaultdict(
            lambda: deque(maxlen=self.bank_size)
        )
        saved_source_ids = state.get("bank_source_ids", {})
        for spk, queue in self.bank.items():
            source_ids = list(saved_source_ids.get(int(spk), []))
            if len(source_ids) != len(queue):
                source_ids = [
                    f"legacy:{int(spk)}:{index}"
                    for index in range(len(queue))
                ]
            self.bank_source_ids[int(spk)] = deque(
                source_ids, maxlen=self.bank_size
            )
        self._anonymous_source_counter = int(state.get(
            "anonymous_source_counter", 0
        ))
        self.pair_source_history = {}
        for key_values, per_speaker in state.get(
            "pair_source_history", []
        ):
            key = self._deserialise_key(key_values)
            self.pair_source_history[key] = {
                int(speaker): deque(
                    [str(source_id) for source_id in history],
                    maxlen=self.source_history_size,
                )
                for speaker, history in per_speaker.items()
            }

        self.pair_col = {}
        for key_values, col in state.get("pair_col", []):
            self.pair_col[self._deserialise_key(key_values)] = int(col)

        self.pair_t = {}
        for key_values, value in state.get("pair_t", []):
            self.pair_t[self._deserialise_key(key_values)] = float(value)

        self.spk_partner = {
            int(s): int(j) for s, j in state.get("spk_partner", {}).items()
        }

        self.candidate_pairs = defaultdict(list)
        for s, keys in state.get("candidate_pairs", {}).items():
            self.candidate_pairs[int(s)] = [
                self._deserialise_key(key_values) for key_values in keys
            ]

        self.created_pairs = {
            self._deserialise_key(key_values)
            for key_values in state.get("created_pairs", [])
        }

        self.pair_visits = defaultdict(int)
        for key_values, count in state.get("pair_visits", []):
            self.pair_visits[self._deserialise_key(key_values)] = int(count)

        self.total_pair_visits = int(state.get("total_pair_visits", 0))
        self.pair_reward_sum = defaultdict(float)
        for key_values, value in state.get("pair_reward_sum", []):
            self.pair_reward_sum[self._deserialise_key(key_values)] = float(value)
        self.pair_reward_updates = defaultdict(int)
        for key_values, value in state.get("pair_reward_updates", []):
            self.pair_reward_updates[self._deserialise_key(key_values)] = int(value)
        self.total_reward_updates = int(
            state.get("total_reward_updates", sum(self.pair_reward_updates.values()))
        )
        self.pair_last_p = {}
        for key_values, value in state.get("pair_last_p", []):
            self.pair_last_p[self._deserialise_key(key_values)] = float(value)
        self.pair_created_epoch = {}
        for key_values, value in state.get("pair_created_epoch", []):
            self.pair_created_epoch[
                self._deserialise_key(key_values)
            ] = int(value)
        self.pair_last_visit_epoch = {}
        for key_values, value in state.get("pair_last_visit_epoch", []):
            self.pair_last_visit_epoch[
                self._deserialise_key(key_values)
            ] = int(value)
        self.pair_retired_until_epoch = {}
        for key_values, value in state.get("pair_retired_until_epoch", []):
            self.pair_retired_until_epoch[
                self._deserialise_key(key_values)
            ] = int(value)
        self.retired_total = int(state.get("retired_total", 0))
        self.retired_by_reason = defaultdict(int)
        for reason, count in state.get("retired_by_reason", {}).items():
            self.retired_by_reason[str(reason)] = int(count)
        self.last_retired = []
        self.released_cols = {
            int(col) for col in state.get("released_cols", [])
        }
        self.last_recycled_cols = []
        self.last_useful_ratio = float(state.get("last_useful_ratio", 0.0))
        self.activated_cols = set(int(c) for c in state.get("activated_cols", []))
        self.last_stats = dict(state.get("last_stats", self._empty_stats()))
        self._validate_lifecycle_config()
        self._reset_pending()
        self._rebuild_pairs_by_speaker()

    @torch.no_grad()
    def update_bank(self, emb_detached, labels, source_ids=None):
        """Push current (detached) embeddings into their speakers' queues."""
        if source_ids is not None and len(source_ids) != len(labels):
            raise ValueError("source_ids must align with labels")
        for index, (embedding, label) in enumerate(
            zip(emb_detached, labels.tolist())
        ):
            speaker = int(label)
            if source_ids is None:
                source_id = (
                    f"anonymous:{speaker}:{self._anonymous_source_counter}"
                )
                self._anonymous_source_counter += 1
            else:
                source_id = str(source_ids[index])
            self.bank[speaker].append(embedding.detach().clone())
            self.bank_source_ids[speaker].append(source_id)

    def partner_embedding(self, j, idx_in_batch, x):
        """Embedding for partner j: current batch (with grad) if present, else a
        recent bank embedding (detached). Returns (None, None) if unavailable."""
        if j in idx_in_batch:
            return x[idx_in_batch[j][0]], "batch"
        if len(self.bank[j]) > 0:
            return self.bank[j][-1].to(x.device), "bank"
        return None, None
