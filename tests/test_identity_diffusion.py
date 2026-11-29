"""generator/identity_diffusion: new identities, their recordings and the joint loss. GPU host or Kaggle."""

import unittest

import torch
import torch.nn.functional as F

import caarma.components  # noqa: F401
from caarma.registry import ConfigError, build

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SMALL = {"start_epoch": 1, "bank_size": 40, "classes_per_batch": 8, "samples_per_class": 3, "steps": 8, "hidden": 64}


def make(**params):
    return build("generator", "identity_diffusion", {**SMALL, **params}, embedding_dim=192, num_speakers=300).to(DEVICE)


def weights(n=300):
    g = torch.Generator().manual_seed(0)
    return torch.randn(192, n, generator=g).to(DEVICE)


def use_bank(generator, size=20):
    """Skip the acceptance rule, which test_kept_identities_respect_the_rule covers."""
    z = F.normalize(torch.randn(size, 192, generator=torch.Generator().manual_seed(3)), dim=1).to(DEVICE)
    generator._draw = lambda real, epoch: z
    generator.on_epoch_start(1, weights())
    return z


class JointLossTest(unittest.TestCase):
    def grads(self, **params):
        gen = make(**params)
        x = torch.randn(50, 192, device=DEVICE, requires_grad=True)
        w = weights().requires_grad_()
        gen.begin_batch(0, 0, 0)
        gen.auxiliary_loss(x, torch.randint(300, (50,), device=DEVICE), w).backward()
        size = lambda t: 0.0 if t.grad is None else float(t.grad.abs().sum())
        return size(x), size(w), sum(size(p) for p in gen.parameters())

    def test_joint_reaches_the_encoder_and_stop_gradient_does_not(self):
        encoder, classes, denoisers = self.grads(joint=True)
        self.assertTrue(encoder > 0 and classes > 0 and denoisers > 0)
        encoder, classes, denoisers = self.grads(joint=False)
        self.assertTrue(encoder == 0 and classes == 0 and denoisers > 0)

    def test_distribution_recordings_leave_the_encoder_without_a_diffusion_gradient(self):
        encoder, classes, denoisers = self.grads(joint=True, recordings="distribution")
        self.assertTrue(encoder == 0 and classes > 0 and denoisers > 0)

    def test_building_and_the_loss_leave_the_global_streams_alone(self):
        def streams():
            return [torch.get_rng_state()] + (torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])
        before = streams()
        gen = make()
        gen.begin_batch(0, 0, 0)
        gen.auxiliary_loss(torch.randn(4, 192, generator=torch.Generator().manual_seed(1)).to(DEVICE),
                           torch.arange(4, device=DEVICE), weights())
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(before, streams())))

    def test_the_denoiser_learns(self):
        gen = make(hidden=256)
        directions = F.normalize(weights(8).t(), dim=1)
        data = directions[torch.arange(512, device=DEVICE) % 8]
        optimiser = torch.optim.Adam(gen.identity_net.parameters(), lr=2e-3)
        g = torch.Generator(device=DEVICE).manual_seed(0)
        losses = []
        for _ in range(300):
            optimiser.zero_grad()
            loss = gen.identity_net.loss(data, torch.zeros_like(data), g)
            loss.backward()
            optimiser.step()
            losses.append(float(loss))
        self.assertLess(sum(losses[-20:]), 0.8 * sum(losses[:20]))


class NewIdentityTest(unittest.TestCase):
    def test_kept_identities_respect_the_rule(self):
        gen = make(identity="gaussian")
        real = F.normalize(weights().t(), dim=1)
        kept, record = gen._draw(real, 1), gen.record
        self.assertGreaterEqual(len(kept), 2)
        near = (kept @ real.t()).max(1).values
        self.assertGreaterEqual(float(near.min()), record["nearest_low"] - 1e-5)
        self.assertLessEqual(float(near.max()), record["nearest_high"] + 1e-5)
        between = kept @ kept.t()
        between.fill_diagonal_(-2.0)
        self.assertLessEqual(float(between.max()), record["nearest_high"] + 1e-5)
        self.assertEqual(record["accepted"], len(kept))

    def test_diffusion_draws_are_finite_and_rejections_are_counted(self):
        gen = make(identity="diffusion")
        kept = gen._draw(F.normalize(weights().t(), dim=1), 1)
        self.assertTrue(torch.isfinite(kept).all())
        self.assertGreater(gen.record["drawn"], 0)

    def test_nothing_before_start_epoch_or_without_usable_identities(self):
        gen = make()
        gen.on_epoch_start(0, weights())
        self.assertIsNone(gen.generate(torch.randn(4, 192, device=DEVICE), torch.arange(4, device=DEVICE), weights()))
        gen._draw = lambda real, epoch: real[:1]
        gen.on_epoch_start(1, weights())
        self.assertIsNone(gen.bank)

    def test_one_identity_has_several_recordings_and_persists(self):
        gen = make()
        bank = use_bank(gen)
        args = (torch.randn(4, 192, device=DEVICE), torch.arange(4, device=DEVICE), weights())
        gen.begin_batch(1, 0, 0)
        first = gen.generate(*args)
        self.assertIs(first, gen.generate(*args))                       # every update of a batch sees the same samples
        self.assertEqual(torch.bincount(first.labels).tolist(), [3] * 8)
        self.assertFalse(torch.allclose(first.embeddings[0], first.embeddings[1]))
        self.assertFalse(first.embeddings.requires_grad or first.class_weights.requires_grad)
        self.assertTrue(all(bool((bank == z).all(1).any()) for z in first.class_weights.t()))
        gen.begin_batch(1, 1, 0)
        self.assertFalse(torch.equal(first.embeddings, gen.generate(*args).embeddings))
        gen.begin_batch(1, 0, 0)
        torch.testing.assert_close(first.embeddings, gen.generate(*args).embeddings)
        gen.on_epoch_start(2, weights())                                # not due for a refresh: same identities
        self.assertTrue(torch.equal(gen.bank["z"], bank))

    def test_distribution_recordings_and_checkpoint(self):
        gen = make(recordings="distribution")
        self.assertEqual(gen.fit_epoch, 1)
        directions = F.normalize(weights().t(), dim=1)
        labels = torch.arange(300, device=DEVICE).repeat_interleave(10)
        noise = torch.randn(3000, 192, generator=torch.Generator().manual_seed(5)).to(DEVICE)
        state, _ = gen.fit(F.normalize(directions[labels] + 0.05 * noise, dim=1), labels, directions)
        gen.load_state(state)
        use_bank(gen)
        args = (torch.randn(4, 192, device=DEVICE), torch.arange(4, device=DEVICE), weights())
        gen.begin_batch(1, 0, 0)
        out = gen.generate(*args)
        torch.testing.assert_close(out.embeddings.norm(dim=1), torch.ones(24, device=DEVICE))
        again = make(recordings="distribution")
        again.restore_checkpoint_state(gen.checkpoint_state(), DEVICE)
        again.begin_batch(1, 0, 0)
        torch.testing.assert_close(again.generate(*args).embeddings, out.embeddings)

    def test_invalid_choices_are_rejected(self):
        for bad in ({"identity": "gan"}, {"recordings": "copy"}, {"nearest_band": [0.9, 0.1]}, {"steps": 1}):
            with self.assertRaises(ConfigError):
                make(**bad)


if __name__ == "__main__":
    unittest.main()
