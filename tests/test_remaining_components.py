"""waveform features, LoRA, ReDimNet2 (random init), PaCMAP / ParamRepulsor structure loss, repulsor_diffusion.
GPU host or Kaggle (no local compute)."""

import unittest

import torch
import torch.nn.functional as F
from torch import nn

import caarma.components  # noqa: F401
from caarma.registry import build

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class LoRATest(unittest.TestCase):
    def test_identity_at_init_and_only_adapters_train(self):
        from caarma.components.lora import add_lora
        torch.manual_seed(0)
        net = nn.Sequential(nn.Conv1d(8, 16, 1), nn.ReLU(), nn.Conv1d(16, 16, 3, padding=1), nn.Flatten(),
                            nn.Linear(16 * 10, 4)).to(DEVICE)
        x = torch.randn(3, 8, 10, device=DEVICE)
        before = net(x).detach()
        wrapped = add_lora(net, rank=2, alpha=4.0)
        self.assertEqual(wrapped, 2)                                   # 1x1 conv and linear; the 3-tap conv is not
        torch.testing.assert_close(net(x), before)                     # B = 0: exactly the base model
        trainable = {n for n, p in net.named_parameters() if p.requires_grad}
        self.assertTrue(trainable and all(n.endswith(("A", "B", "A.weight", "B.weight")) for n in trainable))
        opt = torch.optim.SGD([p for p in net.parameters() if p.requires_grad], lr=0.1)
        net(x).pow(2).sum().backward()
        opt.step()
        self.assertFalse(torch.allclose(net(x), before))


class ReDimNet2Test(unittest.TestCase):
    def make(self, mode):
        return build("encoder", "redimnet2", {"pretrained": False, "mode": mode}).to(DEVICE)

    def test_forward_and_modes(self):
        wave = torch.randn(2, 32000, device=DEVICE)
        full = self.make("full")
        self.assertEqual(tuple(full(wave).shape), (2, 192))
        # full = the official trainable set (upstream keeps single-feature aggregation weights fixed on purpose)
        from redimnet2.redimnet2 import ReDimNet2Wrap
        official = {n for n, p in ReDimNet2Wrap(causal="none").named_parameters() if p.requires_grad}
        self.assertEqual({n for n, p in full.net.named_parameters() if p.requires_grad}, official)
        self.assertTrue(official)

        frozen = self.make("frozen")
        frozen.train()
        self.assertFalse(any(p.requires_grad for p in frozen.parameters()))
        self.assertFalse(frozen.net.training)                         # BatchNorm statistics stay fixed
        self.assertEqual(frozen.eval_prefixes, ("net",))

        lora = self.make("lora")
        lora.train()
        self.assertGreater(lora.lora_layers, 0)
        trainable = [n for n, p in lora.named_parameters() if p.requires_grad]
        self.assertTrue(trainable and all(".A" in n or ".B" in n for n in trainable))
        bns = [m for m in lora.net.modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))]
        self.assertTrue(all(not m.training for m in bns))

    def test_output_head_starts_as_the_base_model_and_is_all_that_trains(self):
        encoder = build("encoder", "redimnet2", {"pretrained": False, "mode": "frozen", "output_head": True}).to(DEVICE)
        encoder.train()
        wave = torch.randn(2, 32000, device=DEVICE)
        out = encoder(wave)
        torch.testing.assert_close(out, encoder.net(wave))
        self.assertEqual({n for n, p in encoder.named_parameters() if p.requires_grad}, {"head.weight", "head.bias"})
        self.assertTrue(encoder.head.training and not encoder.net.training)
        out.pow(2).sum().backward()
        self.assertGreater(float(encoder.head.weight.grad.abs().sum()), 0.0)

    def test_checkpoint_hash_is_enforced(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "b6-vox2-lm.pt").write_bytes(b"not a checkpoint")
            with self.assertRaisesRegex(RuntimeError, "sha256"):
                build("encoder", "redimnet2", {}, model_cache_dir=tmp)


def pacmap(num_speakers=8, **params):
    return build("structure", "pacmap", params, num_speakers=num_speakers, embedding_dim=192).to(DEVICE)


class PaCMAPTest(unittest.TestCase):
    def batch(self, spread):
        torch.manual_seed(0)
        centres = F.normalize(torch.randn(8, 192), dim=1)
        labels = torch.arange(8).repeat_interleave(4)
        x = centres[labels] + spread * torch.randn(32, 192)
        return x.to(DEVICE).requires_grad_(), labels.to(DEVICE)

    def test_tight_speakers_cost_less_and_gradients_flow(self):
        for source in ("bank", "batch"):
            tight_x, labels = self.batch(0.05)
            loose_x, _ = self.batch(0.8)
            args = dict(variant="pacmap", phase_epochs=[0, 0], neighbour_source=source, space="embedding")
            tight, loose = pacmap(**args)(tight_x, labels), pacmap(**args)(loose_x, labels)
            self.assertLess(float(tight), float(loose), source)
            tight.backward()
            self.assertTrue(torch.isfinite(tight_x.grad).all() and tight_x.grad.abs().sum() > 0)

    def test_schedule_and_repulsor_weights(self):
        loss = pacmap(variant="pacmap", phase_epochs=[10, 20])
        loss.set_epoch(0)
        self.assertEqual(loss.weights()[0][2], 1000.0)
        loss.set_epoch(15)
        self.assertEqual(loss.weights()[0], (3.0, 1.0, 3.0))
        loss.set_epoch(25)
        self.assertEqual(loss.weights()[0], (1.0, 1.0, 0.0))
        rep = pacmap(variant="repulsor")
        self.assertEqual(rep.weights()[0], (1.0, 8.0, -12.0))
        x, labels = self.batch(0.3)
        self.assertTrue(torch.isfinite(rep(x, labels)))

    def test_reproducible_and_does_not_touch_global_rng(self):
        x, labels = self.batch(0.3)
        for space in ("embedding", "map"):
            torch.manual_seed(5)
            a = pacmap(seed=3, space=space)
            torch.manual_seed(5)
            b = pacmap(seed=3, space=space)                            # same initial head from the same stream
            state = torch.get_rng_state()
            torch.testing.assert_close(a(x, labels), b(x, labels))
            self.assertTrue(torch.equal(state, torch.get_rng_state()))
        state = torch.get_rng_state()
        pacmap(space="map")                                            # building the head leaves the stream alone
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_invalid_source_is_rejected(self):
        from caarma.registry import ConfigError
        with self.assertRaises(ConfigError):
            pacmap(neighbour_source="map")
        with self.assertRaises(ConfigError):
            pacmap(bank_per_speaker=0)
        with self.assertRaises(ConfigError):
            pacmap(space="pca")
        with self.assertRaises(ConfigError):
            pacmap(map_dim=0)


class PaCMAPMapTest(unittest.TestCase):
    """space: map, pairs chosen in 192-d, loss on 2-D coordinates from a head trained with the encoder."""

    def speakers(self, count=20, per=3, spread=0.05, seed=0):
        g = torch.Generator().manual_seed(seed)
        centres = F.normalize(torch.randn(count, 192, generator=g), dim=1)
        labels = torch.arange(count).repeat_interleave(per)
        return (centres[labels] + spread * torch.randn(count * per, 192, generator=g)).to(DEVICE), labels.to(DEVICE)

    @staticmethod
    def separation(points, labels):
        """Mean same-speaker distance / mean different-speaker distance (lower = better separated)."""
        d = torch.cdist(points, points)
        same = labels[:, None] == labels[None, :]
        eye = torch.eye(len(labels), dtype=torch.bool, device=points.device)
        return float(d[same & ~eye].mean() / d[~same].mean())

    def test_coordinates_and_gradients(self):
        loss = pacmap(20)
        x, labels = self.speakers()
        x.requires_grad_()
        self.assertEqual(tuple(loss.coordinates(x).shape), (60, 2))
        value = loss(x, labels)
        value.backward()
        self.assertTrue(torch.isfinite(value))
        self.assertTrue(torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0)          # reaches the encoder
        self.assertTrue(all(p.grad is not None and p.grad.abs().sum() > 0 for p in loss.head.parameters()))
        with self.assertRaises(RuntimeError):
            pacmap(20, space="embedding").coordinates(x)

    def test_training_the_head_separates_speakers_in_2d(self):
        torch.manual_seed(0)
        loss = pacmap(20, variant="pacmap", phase_epochs=[0, 0], neighbour_source="batch")
        x, labels = self.speakers()
        before = self.separation(loss.coordinates(x).detach(), labels)
        optimiser = torch.optim.Adam(loss.head.parameters(), lr=1e-2)
        for _ in range(300):
            optimiser.zero_grad()
            loss(x, labels).backward()
            optimiser.step()
        after = self.separation(loss.coordinates(x).detach(), labels)
        self.assertLess(after, 0.6 * before, (before, after))
        self.assertLess(after, 0.35, (before, after))

    def test_display_only_trains_the_head_but_not_the_encoder(self):
        from caarma.registry import ConfigError
        loss = pacmap(20, train_encoder=False)
        x, labels = self.speakers()
        x.requires_grad_()
        loss(x, labels).backward()
        self.assertTrue(x.grad is None or float(x.grad.abs().sum()) == 0.0)
        self.assertTrue(all(float(p.grad.abs().sum()) > 0 for p in loss.head.parameters()))
        with self.assertRaises(ConfigError):
            pacmap(20, space="embedding", train_encoder=False)

    def test_bank_neighbours_work_in_map_space(self):
        loss = pacmap(20, bank_per_speaker=2)
        x, labels = self.speakers()
        loss(x[::3], labels[::3])                                      # one recording per speaker: no batch pair
        self.assertEqual(loss.stats()["anchors_with_neighbour"], 0.0)
        value = loss(x[1::3], labels[1::3])                           # the bank supplies the neighbour
        self.assertEqual(loss.stats()["anchors_with_neighbour"], 1.0)
        self.assertTrue(torch.isfinite(value))


class PaCMAPRandomBatchTest(unittest.TestCase):
    """Regression for the 29 Nov finding: random batches of 50 from 1,211 speakers. The earlier tests used four
    utterances per speaker per batch, which hid that same-speaker neighbours are then almost absent."""

    N, B = 1211, 50

    def stream(self, steps, spread=0.05, seed=0):
        g = torch.Generator().manual_seed(seed)
        centres = F.normalize(torch.randn(self.N, 192, generator=g), dim=1)
        for _ in range(steps):
            labels = torch.randint(self.N, (self.B,), generator=g)
            x = centres[labels] + spread * torch.randn(self.B, 192, generator=g)
            yield x.to(DEVICE), labels.to(DEVICE)

    def coverage(self, loss, steps):
        shares = []
        for x, labels in self.stream(steps):
            loss(x, labels)
            shares.append(loss.stats()["anchors_with_neighbour"])
        return sum(shares[-20:]) / 20

    def test_batch_only_has_almost_no_neighbours_and_the_bank_fixes_it(self):
        self.assertLess(self.coverage(pacmap(self.N, neighbour_source="batch"), 40), 0.15)
        self.assertGreater(self.coverage(pacmap(self.N, neighbour_source="bank"), 300), 0.95)

    def test_with_the_bank_tight_speakers_cost_less_on_random_batches(self):
        loss = pacmap(self.N, variant="pacmap", phase_epochs=[0, 0], space="embedding")  # final phase: NB + FP
        stream = self.stream(301)
        for _ in range(300):                                          # earlier batches fill the bank
            loss(*next(stream))
        loss.eval()                                                   # evaluation calls do not change the bank
        pointer = loss.pointer.clone()
        x, labels = next(stream)                                      # same speakers' centres, a new random batch
        loose = F.normalize(x, dim=1) + 0.8 * torch.randn(x.shape, device=DEVICE,
                                                          generator=torch.Generator(device=DEVICE).manual_seed(9))
        tight_x = x.clone().requires_grad_()
        tight, loose_value = loss(tight_x, labels), float(loss(loose, labels))
        self.assertGreater(loss.stats()["anchors_with_neighbour"], 0.95)
        self.assertLess(float(tight) + 0.03, loose_value)
        tight.backward()
        self.assertTrue(torch.isfinite(tight_x.grad).all() and tight_x.grad.abs().sum() > 0)
        self.assertFalse(loss.bank.requires_grad)
        self.assertTrue(torch.equal(pointer, loss.pointer))

    def test_store_keeps_each_speakers_latest_rows(self):
        loss = pacmap(3, bank_per_speaker=2)
        rows = F.normalize(torch.randn(5, 192, generator=torch.Generator().manual_seed(2)), dim=1).to(DEVICE)
        loss(rows[:4], torch.tensor([0, 0, 0, 1], device=DEVICE))
        self.assertEqual(loss.filled.tolist(), [2, 1, 0])
        self.assertStored(loss.bank[0], rows[[1, 2]])
        torch.testing.assert_close(loss.bank[1, 0], rows[3])
        loss(rows[4:5], torch.tensor([0], device=DEVICE))                # replaces speaker 0's oldest (rows[1])
        self.assertStored(loss.bank[0], rows[[2, 4]])

    def assertStored(self, slots, expected):
        """Same rows in any slot order. Rows are stored after unit normalisation, so equal up to float rounding
        (exact set equality failed on Delta job 24764336 by one float step)."""
        self.assertEqual(len(slots), len(expected))
        for row in expected:
            self.assertTrue(any(torch.allclose(slot, row, atol=1e-6, rtol=0) for slot in slots))
        for slot in slots:
            self.assertTrue(any(torch.allclose(slot, row, atol=1e-6, rtol=0) for row in expected))

    def test_bank_is_saved_and_restored(self):
        loss = pacmap(self.N)
        for x, labels in self.stream(5):
            loss(x, labels)
        fresh = pacmap(self.N)
        fresh.load_state_dict(loss.state_dict())
        for key, value in loss.state_dict().items():                      # bank, its counters and the map head
            self.assertTrue(torch.equal(fresh.state_dict()[key], value), key)
        self.assertTrue(any(key.startswith("head.") for key in loss.state_dict()))


class ReDimNetSpaceCriticTest(unittest.TestCase):
    def make(self, **params):
        return build("critic", "redimnet_space", {"teacher": {"pretrained": False}, "hidden": 32, **params},
                     embedding_dim=192).to(DEVICE)

    def test_critic_update_trains_the_bridge_and_discriminator_only(self):
        critic = self.make()
        critic.train()
        self.assertFalse(critic.teacher.net.training or any(p.requires_grad for p in critic.teacher.parameters()))
        real = torch.randn(4, 192, device=DEVICE, requires_grad=True)
        fake = torch.randn(6, 192, device=DEVICE, requires_grad=True)
        with self.assertRaisesRegex(RuntimeError, "begin_batch"):
            critic.d_loss(real, fake)
        critic.begin_batch(torch.randn(4, 32000, device=DEVICE))
        loss = critic.d_loss(real, fake)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(real.grad is None and fake.grad is None)
        for part in (critic.bridge, critic.net):
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in part.parameters()))
        self.assertGreater(float(critic.bridge.weight.grad.abs().sum()), 0.0)
        optimised = {id(p) for group in critic.optimizer(0.0).param_groups for p in group["params"]}
        self.assertFalse(optimised & {id(p) for p in critic.teacher.parameters()})
        self.assertEqual(set(critic.stats()), {"bridge_cosine", "real_correct", "fake_correct"})

    def test_discriminator_loss_does_not_move_the_bridge(self):
        critic = self.make(bridge_weight=1e-12)                           # leaves only the discriminator's BCE
        critic.begin_batch(torch.randn(4, 32000, device=DEVICE))
        critic.d_loss(torch.randn(4, 192, device=DEVICE), torch.randn(4, 192, device=DEVICE)).backward()
        self.assertLess(float(critic.bridge.weight.grad.abs().max()), 1e-9)

    def test_main_update_reaches_the_synthetic_embeddings(self):
        critic = self.make()
        fake = torch.randn(4, 192, device=DEVICE, requires_grad=True)
        critic.g_loss(torch.randn(4, 192, device=DEVICE), fake).backward()
        self.assertGreater(float(fake.grad.abs().sum()), 0.0)

    def test_the_teacher_cannot_be_unfrozen(self):
        from caarma.registry import ConfigError
        for teacher in ({"mode": "full"}, {"output_head": True}):
            with self.assertRaises(ConfigError):
                build("critic", "redimnet_space", {"teacher": teacher})


class RepulsorDiffusionTest(unittest.TestCase):
    def test_midpoint_before_fit_then_fitted_state(self):
        loss = build("loss", "am_softmax", {}, embedding_dim=192, num_speakers=40).to(DEVICE)
        gen = build("generator", "repulsor_diffusion", {"iterations": 30, "batch": 256, "placement_steps": 5},
                    embedding_dim=192).to(DEVICE)
        torch.manual_seed(1)
        x, y = torch.randn(50, 192, device=DEVICE), torch.randint(40, (50,), device=DEVICE)
        mid = build("generator", "midpoint", {}).generate(x, y, loss.W)
        before = gen.generate(x, y, loss.W)
        torch.testing.assert_close(before.embeddings, mid.embeddings)

        U = F.normalize(loss.W.detach().t(), dim=1)
        labels = torch.arange(40, device=DEVICE).repeat_interleave(10)
        units = F.normalize(U[labels] + 0.3 * torch.randn(400, 192, device=DEVICE), dim=1)
        state, record = gen.fit(units, labels, U)
        self.assertIn("held_out", record)
        empty = gen.empty_state(192, 40, DEVICE)
        self.assertEqual({k: v.shape for k, v in empty.items()}, {k: v.shape for k, v in state.items()})
        gen.load_state(state)
        self.assertEqual(sum(1 for _ in gen.parameters()), 0)          # diffusion is not a task parameter
        gen.begin_batch(16, 0, 0)
        after = gen.generate(x, y, loss.W)
        self.assertTrue(torch.isfinite(after.embeddings).all())
        self.assertEqual(after.embeddings.shape, mid.embeddings.shape)
        saved = gen.state_tensors()
        again = build("generator", "repulsor_diffusion", {}, embedding_dim=192)
        again.restore_checkpoint_state(saved, DEVICE)
        for k in saved:
            torch.testing.assert_close(again.state_tensors()[k], saved[k])


class WaveformTest(unittest.TestCase):
    def test_passthrough(self):
        wave = torch.randn(2, 100)
        self.assertIs(build("features", "waveform", {})(wave), wave)


if __name__ == "__main__":
    unittest.main()
