"""New components vs the code they replace: same numbers on the same inputs.

Run on a GPU host or Kaggle (project rule: no compute on the local Mac). CUDA is used when present.
"""

import unittest

import torch
from torch import nn

import caarma.components  # noqa: F401
from caarma.registry import build

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def batch(num_speakers=20, per_speaker=3, dim=192, seed=0):
    g = torch.Generator().manual_seed(seed)
    labels = torch.arange(num_speakers).repeat_interleave(per_speaker)
    labels = labels[torch.randperm(len(labels), generator=g)][:50]
    x = torch.randn(len(labels), dim, generator=g)
    return x.to(DEVICE), labels.to(DEVICE)


class LossParityTest(unittest.TestCase):
    def setUp(self):
        from criterion.amsoftmax_mix_gan import amsoftmax_gan
        torch.manual_seed(3)
        self.old = amsoftmax_gan(embedding_dim=192, num_classes=40).to(DEVICE)
        self.new = build("loss", "am_softmax", {"margin": 0.2, "scale": 30.0},
                         embedding_dim=192, num_speakers=40).to(DEVICE)
        with torch.no_grad():
            self.new.W.copy_(self.old.W)

    def test_real_loss_and_accuracy_match(self):
        x, y = batch(num_speakers=40)
        old_loss, old_acc, _ = self.old(x, y)
        new_loss, new_acc = self.new.real(x, y)
        torch.testing.assert_close(new_loss, old_loss)
        self.assertAlmostEqual(float(new_acc), float(old_acc), places=4)

    def test_synthetic_loss_matches_midpoint_through_old_criterion(self):
        x, y = batch(num_speakers=40)
        old_loss, _, old_syn = self.old(x, y, flagSyn=True)
        generator = build("generator", "midpoint", {})
        syn = generator.generate(x, y, self.new.W)
        torch.testing.assert_close(syn.embeddings, old_syn)
        new_loss, _ = self.new.synthetic(syn)
        torch.testing.assert_close(new_loss, old_loss)

    def test_gradients_match(self):
        x, y = batch(num_speakers=40)
        xo, xn = x.clone().requires_grad_(), x.clone().requires_grad_()
        (self.old(xo, y)[0] + self.old(xo, y, flagSyn=True)[0]).backward()
        generator = build("generator", "midpoint", {})
        (self.new.real(xn, y)[0] + self.new.synthetic(generator.generate(xn, y, self.new.W))[0]).backward()
        torch.testing.assert_close(xn.grad, xo.grad)
        torch.testing.assert_close(self.new.W.grad, self.old.W.grad)

    def test_margin_and_scale_are_honoured(self):
        x, y = batch(num_speakers=40)
        other = build("loss", "am_softmax", {"margin": 0.35, "scale": 30.0},
                      embedding_dim=192, num_speakers=40).to(DEVICE)
        with torch.no_grad():
            other.W.copy_(self.new.W)
        self.assertGreater(float(other.real(x, y)[0]), float(self.new.real(x, y)[0]))


class CriticFormulaTest(unittest.TestCase):
    """Loss formulas and lambda rule of hubert_mixup_d, with a small stand-in network (no HuBERT download)."""

    def make(self, **params):
        from caarma.components.critics import HubertMixupCritic, HubertMixupParams
        critic = HubertMixupCritic.__new__(HubertMixupCritic)
        nn.Module.__init__(critic)
        critic.p = HubertMixupParams(**params)
        critic.net = nn.Sequential(nn.Linear(192, 16), nn.LeakyReLU(), nn.Linear(16, 1)).to(DEVICE)
        critic.lambda_adv = critic.p.lambda_init
        return critic

    def test_sum_and_mean_reductions(self):
        bce = nn.BCEWithLogitsLoss()
        critic = self.make(reduction="sum")
        real, fake = torch.randn(8, 192, device=DEVICE), torch.randn(8, 192, device=DEVICE)
        unit = lambda t: t / t.norm(dim=1, keepdim=True)
        preds = critic.net(torch.cat([unit(real), unit(fake)]))
        expected_d = bce(preds[:8], torch.ones_like(preds[:8])) + bce(preds[8:], torch.zeros_like(preds[8:]))
        torch.testing.assert_close(critic.d_loss(real, fake), expected_d)
        preds = critic.net(torch.cat([unit(fake), unit(real)]))
        expected_g = bce(preds[:8], torch.ones_like(preds[:8])) + bce(preds[8:], torch.zeros_like(preds[8:]))
        torch.testing.assert_close(critic.g_loss(real, fake), expected_g)
        critic.p = critic.p.__class__(reduction="mean")
        torch.testing.assert_close(critic.g_loss(real, fake), expected_g / 2)

    def test_dynamic_lambda_carries_across_batches(self):
        critic = self.make()
        high, low, mid = torch.tensor(10.0), torch.tensor(0.1), torch.tensor(1.0)
        self.assertAlmostEqual(critic.adversarial_weight(20, high, torch.tensor(1.0)), 0.01)   # capped
        self.assertAlmostEqual(critic.adversarial_weight(20, low, torch.tensor(1.0)), 0.009)   # x0.9
        self.assertAlmostEqual(critic.adversarial_weight(20, mid, torch.tensor(1.0)), 0.009)   # unchanged

    def test_paired_schedule(self):
        critic = self.make()
        self.assertEqual(tuple(critic.updates(0, 0)), ("d", "g"))
        source = self.make(schedule="source_state_machine")
        self.assertEqual([tuple(source.updates(0, i)) for i in range(6)], [("g",)] * 5 + [("d",)])


if __name__ == "__main__":
    unittest.main()
