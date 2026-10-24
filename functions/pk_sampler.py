"""P speakers x K utterances per local batch, split across DDP ranks.

Subclasses DistributedSampler so Lightning keeps it as is (no sampler
injection) and calls set_epoch every epoch. Each epoch:
  1. shuffle every speaker's utterances and cut them into groups of K
     (the remainder, fewer than K, is left out this epoch and rotates);
  2. build batches of P groups from P different speakers, picking speakers
     in proportion to their remaining groups, until fewer than P speakers remain;
  3. deal batches to ranks round-robin, the same number per rank.
All ranks use the same seed, so they agree on the batch list.
"""

import numpy as np
from torch.utils.data.distributed import DistributedSampler


def pk_batches(labels, speakers_per_batch, utterances_per_speaker, seed):
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    groups = {}
    for speaker in np.unique(labels):
        index = np.flatnonzero(labels == speaker)
        rng.shuffle(index)
        full = len(index) // utterances_per_speaker
        if full:
            groups[int(speaker)] = [index[g * utterances_per_speaker:(g + 1) * utterances_per_speaker].tolist()
                                    for g in range(full)]
    speakers = np.array(sorted(groups))
    remaining = np.array([len(groups[s]) for s in speakers], dtype=np.int64)
    batches = []
    while np.count_nonzero(remaining) >= speakers_per_batch:
        chosen = rng.choice(len(speakers), size=speakers_per_batch, replace=False,
                            p=remaining / remaining.sum())
        batch = []
        for position in chosen:
            remaining[position] -= 1
            batch.extend(groups[int(speakers[position])][remaining[position]])
        batches.append(batch)
    return batches


class DistributedPKSampler(DistributedSampler):
    def __init__(self, labels, speakers_per_batch, utterances_per_speaker, num_replicas=1, rank=0, seed=42):
        self.labels = np.asarray(labels)
        self.speakers_per_batch = int(speakers_per_batch)
        self.utterances_per_speaker = int(utterances_per_speaker)
        self.batch_size = self.speakers_per_batch * self.utterances_per_speaker
        super().__init__(range(len(self.labels)), num_replicas=num_replicas, rank=rank,
                         shuffle=False, seed=seed, drop_last=True)

    def rank_batches(self):
        if getattr(self, "_cached_epoch", None) != self.epoch:
            batches = pk_batches(self.labels, self.speakers_per_batch, self.utterances_per_speaker,
                                 self.seed + self.epoch)
            per_rank = len(batches) // self.num_replicas
            self._cached = batches[self.rank::self.num_replicas][:per_rank]
            self._cached_epoch = self.epoch
        return self._cached

    def __iter__(self):
        for batch in self.rank_batches():
            yield from batch

    def __len__(self):
        return len(self.rank_batches()) * self.batch_size
