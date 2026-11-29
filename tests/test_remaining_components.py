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

    def test_checkpoint_hash_is_enforced(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "b6-vox2-lm.pt").write_bytes(b"not a checkpoint")
            with self.assertRaisesRegex(RuntimeError, "sha256"):
                build("encoder", "redimnet2", {}, model_cache_dir=tmp)


class PaCMAPTest(unittest.TestCase):
    def batch(self, spread):
        torch.manual_seed(0)
        centres = F.normalize(torch.randn(8, 192), dim=1)
        labels = torch.arange(8).repeat_interleave(4)
        x = centres[labels] + spread * torch.randn(32, 192)
        return x.to(DEVICE).requires_grad_(), labels.to(DEVICE)

    def test_tight_speakers_cost_less_and_gradients_flow(self):
        loss = build("structure", "pacmap", {"variant": "pacmap", "phase_epochs": [0, 0]})   # final phase
        tight_x, labels = self.batch(0.05)
        loose_x, _ = self.batch(0.8)
        tight, loose = loss(tight_x, labels), loss(loose_x, labels)
        self.assertLess(float(tight), float(loose))
        tight.backward()
        self.assertTrue(torch.isfinite(tight_x.grad).all() and tight_x.grad.abs().sum() > 0)

    def test_schedule_and_repulsor_weights(self):
        loss = build("structure", "pacmap", {"variant": "pacmap", "phase_epochs": [10, 20]})
        loss.set_epoch(0)
        self.assertEqual(loss.weights()[0][2], 1000.0)
        loss.set_epoch(15)
        self.assertEqual(loss.weights()[0], (3.0, 1.0, 3.0))
        loss.set_epoch(25)
        self.assertEqual(loss.weights()[0], (1.0, 1.0, 0.0))
        rep = build("structure", "pacmap", {"variant": "repulsor"})
        self.assertEqual(rep.weights()[0], (1.0, 8.0, -12.0))
        x, labels = self.batch(0.3)
        self.assertTrue(torch.isfinite(rep(x, labels)))

    def test_reproducible_and_does_not_touch_global_rng(self):
        x, labels = self.batch(0.3)
        a = build("structure", "pacmap", {"seed": 3})
        b = build("structure", "pacmap", {"seed": 3})
        state = torch.get_rng_state()
        torch.testing.assert_close(a(x, labels), b(x, labels))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))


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
