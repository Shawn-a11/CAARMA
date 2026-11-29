"""generator/crp vs the fresh-CRP loss of the 3.05 run (tools/fresh_crp_loss.py). GPU host or Kaggle."""

import copy
import tempfile
import unittest
from pathlib import Path

import torch

import caarma.components  # noqa: F401
from caarma.registry import build

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def primed(dim=4, speakers=8):
    torch.manual_seed(42)
    gen = build("generator", "crp", {}, num_speakers=speakers, embedding_dim=dim).to(DEVICE)
    W = torch.randn(dim, speakers, device=DEVICE)
    gen.state.rebuild_pairing(W)
    gen.state.lifecycle_epoch = 1                       # freshness active, as in the original runtime probe
    bank_labels = torch.arange(speakers).repeat(10)
    gen.state.update_bank(torch.randn(10 * speakers, dim), bank_labels,
                          [f"{int(s)}/bank-{i}" for i, s in enumerate(bank_labels)])
    return gen, W


class CRPGeneratorTest(unittest.TestCase):
    def test_one_plan_per_batch_shared_by_d_and_g(self):
        gen, W = primed()
        labels = torch.arange(8, device=DEVICE)
        gen.begin_batch(1, 0, 0, {"path": [f"{i}/visit-0" for i in range(8)]})
        with torch.no_grad():
            d = gen.generate(torch.randn(8, 4, device=DEVICE), labels, W)
        g = gen.generate(torch.randn(8, 4, device=DEVICE, requires_grad=True), labels, W)
        self.assertIs(d.embeddings, g.embeddings)       # the D-phase samples are reused in the G phase
        stats = gen.end_batch(main_update=True)
        self.assertIsNotNone(stats)
        self.assertGreater(gen.state.total_pair_visits, 0)

    def test_columns_persist_and_w_syn_gets_gradient(self):
        gen, W = primed()
        labels = torch.arange(8, device=DEVICE)
        seen = []
        for visit in range(3):
            gen.zero_grad()
            gen.begin_batch(1, visit, 0, {"path": [f"{i}/visit-{visit}" for i in range(8)]})
            batch = gen.generate(torch.randn(8, 4, device=DEVICE, requires_grad=True), labels, W)
            loss = build("loss", "am_softmax", {}, embedding_dim=4, num_speakers=8).to(DEVICE).synthetic(batch)[0]
            loss.backward()
            self.assertTrue(torch.isfinite(gen.W_syn.grad).all())
            self.assertGreater(float(gen.W_syn.grad.abs().sum()), 0.0)
            seen.append(set(gen.cache["columns"]))
            gen.end_batch(main_update=True)
        self.assertTrue(seen[0] & seen[1] or seen[1] & seen[2])   # pairs come back to their own columns

    def test_unclosed_batch_is_an_error(self):
        gen, W = primed()
        gen.begin_batch(1, 0, 0, {"path": [f"{i}/a" for i in range(8)]})
        with self.assertRaises(RuntimeError):
            gen.begin_batch(1, 1, 0, {"path": [f"{i}/b" for i in range(8)]})

    def test_checkpoint_roundtrip(self):
        gen, W = primed()
        labels = torch.arange(8, device=DEVICE)
        for visit in range(2):
            gen.begin_batch(1, visit, 0, {"path": [f"{i}/visit-{visit}" for i in range(8)]})
            gen.generate(torch.randn(8, 4, device=DEVICE), labels, W)
            gen.end_batch(main_update=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "g.pt"
            torch.save(gen.checkpoint_state(), path)
            restored = build("generator", "crp", {}, num_speakers=8, embedding_dim=4)
            restored.restore_checkpoint_state(torch.load(path, weights_only=False), DEVICE)
        self.assertEqual(restored.state.pair_source_history, gen.state.pair_source_history)
        self.assertEqual(restored.state.total_pair_visits, gen.state.total_pair_visits)

    def test_same_samples_as_the_old_fresh_crp_loss(self):
        from tools.fresh_crp_loss import FreshCRPLoss
        gen, W = primed()
        torch.manual_seed(42)
        old = FreshCRPLoss(4, 8).to(DEVICE)
        old.state = copy.deepcopy(gen.state)
        labels = torch.arange(8, device=DEVICE)
        x = torch.randn(8, 4, device=DEVICE)
        paths = [f"{i}/visit-0" for i in range(8)]
        import random
        random.seed(5)
        old.begin_batch(paths)
        _, _, old_syn = old(x, labels, flagSyn=True)
        random.seed(5)
        gen.begin_batch(1, 0, 0, {"path": paths})
        new = gen.generate(x, labels, W)
        torch.testing.assert_close(new.embeddings, old_syn)
        self.assertEqual(gen.cache["columns"], old.cache["columns"])


if __name__ == "__main__":
    unittest.main()
