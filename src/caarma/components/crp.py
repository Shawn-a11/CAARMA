"""generator/crp: persistent synthetic classes chosen by a Chinese restaurant process (fresh-CRP of the 3.05 run).

Same state machine as tools/fresh_crp_loss.py + tools/fresh_crp_state.py (unchanged, imported):
  * registry: each pair of real speakers gets a fixed column of W_syn (learnable, up to max_factor x num_speakers);
  * when a speaker is in the batch, it reuses one of its pairs with probability proportional to visits, or creates
    one among its crp_topk nearest speakers with probability alpha / (visits + alpha);
  * fresh_both: both parents use recordings not used in the pair's last source_history_size visits (memory bank of
    the last bank_size detached embeddings per speaker); sample = lerp(parent_a, parent_b, 0.5);
  * one plan per batch, shared by the D and G updates; committed (visit counts, bank, cross-rank sync) after the
    batch when a G update ran. Like the 3.05 run, the plan's samples are built at the batch's first update, so under
    the paired schedule (D first, no gradient) the synthetic samples carry no encoder gradient; W_syn is trained.
  * before any table exists (first batches) it falls back to the one-batch midpoint against the real W.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from caarma.components.base import SyntheticBatch, SyntheticGenerator
from caarma.registry import ConfigError, register


@dataclass(frozen=True)
class CRPParams:
    alpha: float = 1.0
    topk: int = 4
    max_factor: int = 4                # W_syn columns = max_factor x num_speakers
    bank_size: int = 10
    source_policy: str = "fresh_both"  # fresh_both (3.05 run) | legacy (partner may be a reused bank copy)
    source_history_size: int = 4
    fresh_start_epoch: int = 1
    t: float = 0.5                     # interpolation point between the parents
    interpolation: str = "lerp"        # lerp | slerp (3.028 run uses slerp)
    refresh_in_g_step: bool = False    # true: re-resolve plan on live grad-carrying embeddings during G step

    def check(self) -> None:
        if self.alpha <= 0 or self.topk < 1 or self.max_factor < 1 or self.bank_size < 1:
            raise ConfigError("generator/crp: alpha > 0, topk >= 1, max_factor >= 1, bank_size >= 1")
        if self.source_policy not in ("fresh_both", "legacy"):
            raise ConfigError("generator/crp: source_policy must be fresh_both or legacy")
        if self.interpolation not in ("lerp", "slerp"):
            raise ConfigError("generator/crp: interpolation must be lerp or slerp")


@register("generator", "crp")
class CRPGenerator(SyntheticGenerator):
    Params = CRPParams

    def __init__(self, params: CRPParams, num_speakers: int, embedding_dim: int, **_):
        super().__init__()
        from tools.fresh_crp_state import PersistentSynthState
        self.p = params
        with torch.random.fork_rng(devices=[]):   # extra prototypes must not shift the run's other random streams
            self.W_syn = nn.Parameter(torch.empty(embedding_dim, num_speakers * params.max_factor))
            nn.init.xavier_normal_(self.W_syn)
        self.state = PersistentSynthState(
            num_speakers, num_speakers * params.max_factor, bank_size=params.bank_size, pair_strategy="crp",
            crp_alpha=params.alpha, crp_topk=params.topk, reuse_policy="popularity",
            source_policy=params.source_policy, observations_per_visit=1,
            source_history_size=params.source_history_size, fresh_start_epoch=params.fresh_start_epoch)
        self.cache: dict[str, Any] | None = None
        self.paths: Any = None
        self.bootstrap_fallbacks = 0

    # ---------------------------------------------------------------- lifecycle
    def on_epoch_start(self, epoch, class_weights):
        self.state.rebuild_pairing(class_weights.detach())
        if self.state.lifecycle_epoch != epoch:
            raise RuntimeError(f"CRP epoch clock drift: state {self.state.lifecycle_epoch}, trainer {epoch}")

    def begin_batch(self, epoch, batch_idx, rank, batch=None):
        if self.cache is not None or self.paths is not None:
            raise RuntimeError("previous CRP batch was not closed")
        if batch is None or batch.get("path") is None:
            raise ValueError("generator/crp needs the loader batch with 'path'")
        self.paths = batch["path"]

    def end_batch(self, main_update):
        cache, stats = self.cache, None
        if cache is not None and main_update:
            for item in cache["plan"]:
                source = "bank" if "bank" in (item.left.location, item.right.location) else "batch"
                self.state.commit_visit(item.key, item.col, item.event, source,
                                        source_pairs=item.visit_sources, num_observations=item.visit_size)
            stats = self.state.synchronize_pending(cache["x"].device)
            self.state.update_bank(cache["x"].detach().cpu(), cache["labels"].detach().cpu(), cache["paths"])
            stats = {**stats, "bootstrap_fallbacks": self.bootstrap_fallbacks}
        self.cache, self.paths = None, None
        return stats

    def _mix_rows(self, plan, x):
        from tools.fresh_crp_state import lerp, slerp
        mixer = slerp if self.p.interpolation == "slerp" else lerp
        synthetic = []
        for item in plan:
            if frozenset((item.left.speaker, item.right.speaker)) != item.key or len(item.key) != 2:
                raise RuntimeError("synthetic parent identity mismatch")
            left, right = self.state.resolve_source(item.left, x), self.state.resolve_source(item.right, x)
            if left is None or right is None:
                raise RuntimeError("selected CRP source disappeared")
            synthetic.append(mixer(left, right, t=self.p.t))
        return torch.stack(synthetic)

    # ---------------------------------------------------------------- sampling
    def _plan(self, x, labels, class_weights):
        from helper.mixup_avg import mixup_data_euc_avg
        state = self.state
        ids = labels.detach().cpu().tolist()
        paths = state.normalise_source_ids(self.paths, len(ids), required=True)
        state.begin_batch_stats(len(ids))
        indices, reserved = defaultdict(list), defaultdict(set)
        for index, speaker in enumerate(ids):
            indices[int(speaker)].append(index)
        plan = []
        for index, speaker in enumerate(ids):
            key, col, partner, event = state.select_pair(speaker)
            if col is not None:
                plan.extend(state.plan_sources(key, col, event, speaker, partner, index, indices, paths, reserved))
        if not plan:
            if state.freshness_active():
                raise RuntimeError("fresh CRP has no eligible parent files; refusing a stale fallback")
            if len(set(ids)) < 3:
                raise RuntimeError("the one-batch bootstrap needs three distinct speakers")
            self.bootstrap_fallbacks += 1
            synthetic, targets, weights = mixup_data_euc_avg(x, class_weights, labels)
            return dict(x=x, labels=labels, paths=paths, plan=[], bootstrap=True,
                        synthetic=synthetic, targets=targets, weights=weights)
        synthetic = self._mix_rows(plan, x)
        columns = sorted({item.col for item in plan})
        remap = {col: i for i, col in enumerate(columns)}
        targets = torch.tensor([remap[item.col] for item in plan], device=x.device)
        return dict(x=x, labels=labels, paths=paths, plan=plan, bootstrap=False,
                    synthetic=synthetic, columns=columns, targets=targets)

    def generate(self, embeddings, labels, class_weights):
        if self.paths is None:
            raise RuntimeError("generator/crp: begin_batch was not called")
        if self.cache is None:
            self.cache = self._plan(embeddings, labels, class_weights)
        elif not torch.equal(self.cache["labels"], labels):
            raise RuntimeError("CRP plan crossed a physical batch")
        elif self.p.refresh_in_g_step and torch.is_grad_enabled() and not self.cache["bootstrap"]:
            self.cache["synthetic"] = self._mix_rows(self.cache["plan"], embeddings)
        self.cache["x"] = embeddings            # bank the latest view of the real batch
        weights = self.cache["weights"] if self.cache["bootstrap"] else self.W_syn[:, self.cache["columns"]]
        return SyntheticBatch(embeddings=self.cache["synthetic"], labels=self.cache["targets"], class_weights=weights)

    # ---------------------------------------------------------------- checkpoint
    def checkpoint_state(self):
        return {"crp_state": self.state.state_dict(), "bootstrap_fallbacks": self.bootstrap_fallbacks}

    def restore_checkpoint_state(self, state, device):
        self.state.load_state_dict(state["crp_state"])
        self.bootstrap_fallbacks = int(state["bootstrap_fallbacks"])

    def epoch_summary(self):
        s = self.state
        return {"created_pairs": len(getattr(s, "created_pairs", ())),
                "total_pair_visits": int(getattr(s, "total_pair_visits", 0)),
                "bootstrap_fallbacks": self.bootstrap_fallbacks}
