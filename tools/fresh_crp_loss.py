"""Fresh-parent persistent CRP on the frozen single-GPU Full loss contract."""

from collections import defaultdict

import torch
from torch import nn

from criterion.amsoftmax_mix_gan import amsoftmax_gan
from criterion.utils import accuracy
from helper.mixup_avg import mixup_data_euc_avg
from tools.fresh_crp_state import PersistentSynthState, lerp


CRP = dict(pair_strategy="crp", crp_alpha=1.0, crp_topk=4,
           reuse_policy="popularity", reuse_power=1.0, candidate_pool="topk",
           source_policy="fresh_both", observations_per_visit=1, visit_stride=1,
           source_history_size=4, fresh_start_epoch=1, bank_size=10,
           max_factor=4, interpolation="lerp", t=0.5, prototype_init="xavier")


class FreshCRPLoss(amsoftmax_gan):
    def __init__(self, embedding_dim, num_classes, margin=.2, scale=30):
        super().__init__(embedding_dim, num_classes, margin=margin, scale=scale)
        # Additional prototypes must not perturb the control's discriminator RNG.
        with torch.random.fork_rng(devices=[]):
            self.W_syn = nn.Parameter(torch.empty(embedding_dim, num_classes * 4))
            nn.init.xavier_normal_(self.W_syn)
        self.state = PersistentSynthState(
            num_classes, num_classes * 4, bank_size=10, pair_strategy="crp",
            crp_alpha=1.0, crp_topk=4, reuse_policy="popularity",
            source_policy="fresh_both", observations_per_visit=1,
            source_history_size=4, fresh_start_epoch=1)
        self.cache = None
        self.source_paths = None
        self.bootstrap_fallbacks = 0

    def begin_batch(self, paths):
        if self.source_paths is not None:
            raise RuntimeError("Previous CRP visit was not closed")
        if paths is None:
            raise ValueError("Fresh CRP requires batch['path']")
        self.source_paths = paths

    def _generate(self, x, label):
        state = self.state
        labels = label.detach().cpu().tolist()
        paths = state.normalise_source_ids(self.source_paths, len(labels), required=True)
        state.begin_batch_stats(len(labels))
        indices, reserved = defaultdict(list), defaultdict(set)
        for index, speaker in enumerate(labels):
            indices[int(speaker)].append(index)
        plan = []
        for index, speaker in enumerate(labels):
            key, col, partner, event = state.select_pair(speaker)
            if col is not None:
                plan.extend(state.plan_sources(key, col, event, speaker, partner,
                                               index, indices, paths, reserved))
        if not plan:
            if state.freshness_active():
                raise RuntimeError("Fresh CRP has no eligible parent files; refusing stale fallback")
            if len(set(labels)) < 3:
                raise RuntimeError("One-shot bootstrap requires three distinct real speaker identities")
            # Empty early bank: retain one-shot control loss without inventing a
            # persistent label for embeddings from the wrong parent speakers.
            self.bootstrap_fallbacks += 1
            synthetic, targets, weights = mixup_data_euc_avg(x, self.W, label)
            self.cache = dict(x=x, labels=label, paths=paths, plan=[], bootstrap=True,
                              synthetic=synthetic, targets=targets, weights=weights)
            return
        synthetic = []
        for item in plan:
            if frozenset((item.left.speaker, item.right.speaker)) != item.key or len(item.key) != 2:
                raise RuntimeError("Synthetic parent identity mismatch")
            left, right = state.resolve_source(item.left, x), state.resolve_source(item.right, x)
            if left is None or right is None:
                raise RuntimeError("Selected CRP source disappeared")
            synthetic.append(lerp(left, right, t=.5))
        columns = sorted({item.col for item in plan})
        remap = {col: index for index, col in enumerate(columns)}
        targets = torch.tensor([remap[item.col] for item in plan], device=x.device)
        self.cache = dict(x=x, labels=label, paths=paths, plan=plan, bootstrap=False,
                          synthetic=torch.stack(synthetic), columns=columns, targets=targets)

    def _classify(self, x, weights, label):
        xn = x / torch.norm(x, p=2, dim=1, keepdim=True).clamp(min=1e-12)
        wn = weights / torch.norm(weights, p=2, dim=0, keepdim=True).clamp(min=1e-12)
        cos = torch.mm(xn, wn)
        # Match the control's FP32 margin tensor even under FP16 autocast.
        margin = torch.zeros(cos.shape, device=x.device).scatter_(1, label.view(-1, 1), self.m)
        logits = self.s * (cos - margin)
        return self.ce(logits, label), accuracy(logits.detach(), label.detach(), topk=(1,))[0]

    def forward(self, x, label=None, flagSyn=False):
        if self.source_paths is None:
            raise RuntimeError("Call begin_batch before fresh CRP loss")
        current_paths = self.state.normalise_source_ids(
            self.source_paths, len(label), required=True
        )
        if self.cache is None:
            self._generate(x, label)
        if (self.cache["paths"] != current_paths
                or not torch.equal(self.cache["labels"], label)):
            raise RuntimeError("CRP cache crossed a physical batch")
        # The discriminator and generator each re-encode the same loader batch.
        # Keep one synthetic plan for both phases, but bank the latest real view.
        self.cache["x"] = x
        synthetic = self.cache["synthetic"]
        if flagSyn:
            weights = self.cache["weights"] if self.cache["bootstrap"] else self.W_syn[:, self.cache["columns"]]
            loss, acc = self._classify(synthetic, weights, self.cache["targets"])
        else:
            loss, acc = self._classify(x, self.W, label)
        return loss, acc, synthetic

    def end_batch(self, main_update):
        cache = self.cache
        if cache is None:
            raise RuntimeError("CRP visit has no forward")
        if main_update:
            for item in cache["plan"]:
                source = "bank" if "bank" in (item.left.location, item.right.location) else "batch"
                self.state.commit_visit(item.key, item.col, item.event, source,
                                        source_pairs=item.visit_sources, num_observations=item.visit_size)
            stats = self.state.synchronize_pending(cache["x"].device)
            # Store detached CPU rows, not full GPU batches or their graphs.
            self.state.update_bank(cache["x"].detach().cpu(), cache["labels"].detach().cpu(), cache["paths"])
            stats = {**stats, "bootstrap_fallbacks": self.bootstrap_fallbacks}
        else:
            stats = None
        self.cache, self.source_paths = None, None
        return stats
