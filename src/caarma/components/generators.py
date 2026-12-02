"""generator slot: how synthetic speakers are made."""

from __future__ import annotations

from dataclasses import dataclass

from caarma.components.base import SyntheticBatch, SyntheticGenerator
from caarma.registry import register


@dataclass(frozen=True)
class NoParams:
    pass


@register("generator", "none")
class NoGenerator(SyntheticGenerator):
    """No synthetic speakers (plain speaker training)."""

    Params = NoParams

    def __init__(self, params: NoParams, **_):
        super().__init__()

    def generate(self, embeddings, labels, class_weights):
        return None


@register("generator", "midpoint")
class MidpointGenerator(SyntheticGenerator):
    """Original CAARMA: each in-batch speaker is mixed with its nearest in-batch speaker by W;
    sample = 0.5 (x_i + x_partner), class weight = (W_a + W_b) / 2 (helper/mixup_avg.py, unchanged)."""

    Params = NoParams

    def __init__(self, params: NoParams, **_):
        super().__init__()

    def generate(self, embeddings, labels, class_weights):
        from helper.mixup_avg import mixup_data_euc_avg
        x, y, w = mixup_data_euc_avg(embeddings, class_weights, labels)
        return SyntheticBatch(embeddings=x, labels=y, class_weights=w)


@dataclass(frozen=True)
class DistributionParams:
    noise: str = "gaussian"          # gaussian: within-speaker noise from the fitted covariance (gradient to W only)
                                     # residual: the anchor's own real variation (gradient to W and the encoder)
    fit_epoch: int = 16              # zero-based epoch at which the distribution is fitted; midpoint before it
    seed: int = 42                   # pair-offset seed (z_pair is a function of (seed, a, b))
    min_utterances: int = 2          # speakers with fewer training utterances are left out of the fit
    held_out: float = 0.02           # share of utterances kept out of the fit for the realism record

    def check(self) -> None:
        from caarma.registry import ConfigError
        if self.noise not in ("gaussian", "residual"):
            raise ConfigError("generator/distribution: noise must be gaussian or residual")
        if self.fit_epoch < 0 or self.min_utterances < 1 or not 0 <= self.held_out < 0.5:
            raise ConfigError("generator/distribution: fit_epoch >= 0, min_utterances >= 1, 0 <= held_out < 0.5")


@register("generator", "distribution")
class DistributionGenerator(SyntheticGenerator):
    """A synthetic speaker is a distribution, not a point (criterion/reparam_speaker_generator.py, unchanged maths).

    Same position as CAARMA, w_c = (W_a + W_b) / 2. Each sample = |x_mix| * exp_mu(g A z_pair + e): z_pair is the
    pair's fixed identity offset, e the per-recording change. A, B and g are fitted once (fit_epoch) on the run's own
    training embeddings, PLDA-style, then fixed, so the spread cannot collapse. Before fit_epoch: the midpoint.
    """

    Params = DistributionParams

    def __init__(self, params: DistributionParams, **_):
        super().__init__()
        from criterion.reparam_speaker_generator import ReparamSpeakerGenerator
        self.p = params
        self.fit_epoch = params.fit_epoch
        self.impl = ReparamSpeakerGenerator(noise=params.noise, seed=params.seed)

    def begin_batch(self, epoch, batch_idx, rank, batch=None):
        self.impl.seed_batch(epoch, batch_idx, rank)

    def generate(self, embeddings, labels, class_weights):
        x, y, w = self.impl(embeddings, class_weights, labels)
        return SyntheticBatch(embeddings=x, labels=y, class_weights=w)

    def fit(self, units, labels, class_directions):
        import torch
        from criterion.reparam_speaker_generator import sample_like_real
        order = torch.randperm(len(units), generator=torch.Generator().manual_seed(self.p.seed)).to(units.device)
        cut = int(self.p.held_out * len(order))
        held, used = order[:cut], order[cut:]
        state, record = self.impl.fit_state(units[used], labels[used], class_directions, seed=self.p.seed,
                                            min_utterances=self.p.min_utterances)
        if cut:
            base = class_directions[labels[held]]
            fake = sample_like_real(state, base, labels[held], torch.Generator(device=units.device).manual_seed(1))
            real = units[held]
            record["held_out"] = {"rows": int(cut),
                                  "cos_to_class_real": float((real * base).sum(1).median()),
                                  "cos_to_class_generated": float((fake * base).sum(1).median())}
        return state, record

    def empty_state(self, dim, num_speakers, device):
        return self.impl.empty_state(dim, num_speakers, device)

    def load_state(self, state):
        self.impl.activate_state(state)

    def state_tensors(self):
        return None if self.impl.state is None else {k: v.detach().cpu() for k, v in self.impl.state.items()}

    def epoch_summary(self):
        if not self.impl.active:
            return None
        summary = self.impl.summary()
        self.impl.reset_stats()
        return summary
