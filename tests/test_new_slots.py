"""Shared softmax and the distribution generator as registered components. GPU host or Kaggle (no local compute)."""

import unittest

import torch
import torch.nn.functional as F

import caarma.components  # noqa: F401
from caarma.components.base import SyntheticBatch
from caarma.registry import build

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def batch(num_speakers=40, n=50, dim=192, seed=0):
    g = torch.Generator().manual_seed(seed)
    labels = torch.randint(num_speakers, (n,), generator=g)
    return torch.randn(n, dim, generator=g).to(DEVICE), labels.to(DEVICE)


class SharedSoftmaxTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.loss = build("loss", "am_softmax", {"margin": 0.2, "scale": 30.0},
                          embedding_dim=192, num_speakers=40).to(DEVICE)
        self.gen = build("generator", "midpoint", {})

    def test_matches_one_softmax_over_concatenated_classes(self):
        x, y = batch()
        syn = self.gen.generate(x, y, self.loss.W)
        real, synthetic, _ = self.loss.shared(x, y, syn)
        W = torch.cat([self.loss.W, syn.class_weights], dim=1)
        unit = lambda a, d: a / a.norm(dim=d, keepdim=True)

        def am(rows, labels):
            cos = unit(rows, 1) @ unit(W, 0)
            return F.cross_entropy(30.0 * (cos - 0.2 * F.one_hot(labels, W.shape[1])), labels)

        torch.testing.assert_close(real, am(x, y))
        torch.testing.assert_close(synthetic, am(syn.embeddings, syn.labels + 40))

    def test_real_rows_now_see_synthetic_negatives(self):
        x, y = batch()
        syn = self.gen.generate(x, y, self.loss.W)
        separate, _ = self.loss.real(x, y)
        shared, _, _ = self.loss.shared(x, y, syn)
        self.assertGreater(float(shared), float(separate))   # extra negative classes can only raise the loss

    def test_gradient_reaches_w_through_synthetic_columns(self):
        x, y = batch()
        syn = self.gen.generate(x, y, self.loss.W)
        real, _, _ = self.loss.shared(x, y, syn)
        real.backward()
        self.assertGreater(float(self.loss.W.grad.abs().sum()), 0.0)


class DistributionGeneratorTest(unittest.TestCase):
    def make(self, noise="gaussian"):
        return build("generator", "distribution", {"noise": noise, "fit_epoch": 1, "seed": 7}).to(DEVICE)

    def fitted(self, noise="gaussian"):
        torch.manual_seed(1)
        speakers, per, dim = 60, 20, 192
        U = F.normalize(torch.randn(speakers, dim), dim=1).to(DEVICE)
        labels = torch.arange(speakers).repeat_interleave(per).to(DEVICE)
        units = F.normalize(U[labels] + 0.35 * torch.randn(len(labels), dim, device=DEVICE), dim=1)
        gen = self.make(noise)
        state, record = gen.fit(units, labels, U)
        gen.load_state(state)
        return gen, state, record, U

    def test_before_fit_it_is_the_midpoint(self):
        loss = build("loss", "am_softmax", {}, embedding_dim=192, num_speakers=40).to(DEVICE)
        x, y = batch()
        a = self.make().generate(x, y, loss.W)
        b = build("generator", "midpoint", {}).generate(x, y, loss.W)
        torch.testing.assert_close(a.embeddings, b.embeddings)
        torch.testing.assert_close(a.class_weights, b.class_weights)

    def test_fit_record_and_state(self):
        gen, state, record, U = self.fitted()
        self.assertEqual(set(state), {"A", "B", "offsets", "gain"})
        self.assertIn("held_out", record)
        empty = gen.empty_state(192, U.shape[0], DEVICE)
        self.assertEqual({k: tuple(v.shape) for k, v in empty.items()}, {k: tuple(v.shape) for k, v in state.items()})
        saved = gen.state_tensors()
        again = self.make()
        again.load_state({k: v.to(DEVICE) for k, v in saved.items()})
        for k in saved:
            torch.testing.assert_close(again.state_tensors()[k], saved[k])

    def test_after_fit_position_is_kept_and_samples_spread(self):
        for noise in ("gaussian", "residual"):
            gen, _, _, U = self.fitted(noise)
            W = torch.nn.Parameter(U.t().clone())
            x, y = batch(num_speakers=60)
            gen.begin_batch(3, 0, 0)
            out = gen.generate(x, y, W)
            mid = build("generator", "midpoint", {}).generate(x, y, W)
            torch.testing.assert_close(out.class_weights, mid.class_weights)       # same position as CAARMA
            torch.testing.assert_close(out.labels, mid.labels)
            self.assertFalse(torch.allclose(out.embeddings, mid.embeddings))       # but different samples
            self.assertTrue(torch.isfinite(out.embeddings).all())

    def test_same_batch_seed_same_samples(self):
        gen, _, _, U = self.fitted()
        W = U.t().clone()
        x, y = batch(num_speakers=60)
        gen.begin_batch(5, 3, 0)
        a = gen.generate(x, y, W).embeddings
        gen.begin_batch(5, 3, 0)
        b = gen.generate(x, y, W).embeddings
        torch.testing.assert_close(a, b)


if __name__ == "__main__":
    unittest.main()
