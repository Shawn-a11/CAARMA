import copy
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from criterion.amsoftmax_mix_gan import amsoftmax_gan
from helper.config_utils import load_experiment_config
from tools.fresh_crp_loss import FreshCRPLoss
from train_caarma_vox1_3p11_full_crp_single_gpu import BRANCH, CRP, source_identity, validate_config


ROOT = Path(__file__).resolve().parents[1]


class ThreePointElevenCRPTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        random.seed(42)

    def test_config_freezes_311_recipe_and_professor_crp(self):
        config = load_experiment_config(ROOT / "config_psc_vox1_3p11_full_crp_single_gpu.yaml")
        validate_config(config)
        self.assertEqual(config["experiment_branch"], BRANCH)
        self.assertEqual(config["previous_full_result_job"], 44709891)
        self.assertEqual(config["batch_size"], 200)
        self.assertEqual(config["init_lr"], 0.002)
        self.assertEqual(config["warmup_step"], 2000)
        self.assertEqual(config["lr_decay_after_epoch"], 16)
        self.assertEqual(config["crp"], CRP)
        self.assertEqual(config["crp"]["source_policy"], "fresh_both")

    def test_archive_identity_marker_without_git(self):
        commit = "a" * 40
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".caarma_commit").write_text(commit + "\n", encoding="utf-8")
            with patch("train_caarma_vox1_3p11_full_crp_single_gpu.Path.cwd", return_value=root):
                self.assertEqual(source_identity(commit), commit)

    def test_real_loss_rng_and_synthetic_cache(self):
        control = amsoftmax_gan(4, 8)
        expected_rng = torch.get_rng_state()
        torch.manual_seed(42)
        method = FreshCRPLoss(4, 8)
        self.assertTrue(torch.equal(control.W, method.W))
        self.assertTrue(torch.equal(expected_rng, torch.get_rng_state()))
        method.state.rebuild_pairing(method.W)
        method.state.lifecycle_epoch = 1
        method.state.update_bank(
            torch.randn(80, 4), torch.arange(8).repeat(10),
            [f"{speaker}/bank-{i}" for i, speaker in enumerate(torch.arange(8).repeat(10))],
        )
        labels = torch.arange(8)
        method.begin_batch([f"{speaker}/current" for speaker in range(8)])
        x = torch.randn(8, 4)
        _, _, first = method(x, labels)
        _, _, second = method(x, labels, flagSyn=True)
        self.assertIs(first, second)

    def test_same_physical_batch_allows_distinct_g_and_d_embeddings(self):
        loss = FreshCRPLoss(4, 8)
        loss.state.rebuild_pairing(loss.W)
        loss.state.lifecycle_epoch = 1
        bank_labels = torch.arange(8).repeat(10)
        loss.state.update_bank(
            torch.randn(80, 4), bank_labels,
            [f"{int(speaker)}/bank-{i}" for i, speaker in enumerate(bank_labels)],
        )
        labels = torch.arange(8)
        paths = [f"{int(speaker)}/current" for speaker in labels]
        loss.begin_batch(paths)
        discriminator_embedding = torch.randn(8, 4)
        generator_embedding = torch.randn(8, 4)
        _, _, synthetic_d = loss(discriminator_embedding, labels)
        _, _, synthetic_g = loss(generator_embedding, labels)
        self.assertIs(synthetic_d, synthetic_g)
        with self.assertRaisesRegex(RuntimeError, "crossed a physical batch"):
            loss(generator_embedding, labels.roll(1))
        loss.end_batch(True)

    def test_fresh_sources_and_state_roundtrip(self):
        loss = FreshCRPLoss(4, 8)
        loss.state.rebuild_pairing(loss.W)
        loss.state.lifecycle_epoch = 1
        labels = torch.arange(8).repeat(10)
        loss.state.update_bank(
            torch.randn(80, 4), labels,
            [f"{int(speaker)}/bank-{i}" for i, speaker in enumerate(labels)],
        )
        current = [f"{speaker}/current" for speaker in range(8)]
        loss.begin_batch(current)
        loss(torch.randn(8, 4), torch.arange(8))
        previous = copy.deepcopy(loss.state.pair_source_history)
        loss.end_batch(True)
        loss.begin_batch(current)
        loss(torch.randn(8, 4), torch.arange(8))
        for item in loss.cache["plan"]:
            for ref in (item.left, item.right):
                self.assertNotIn(ref.source_id, previous.get(item.key, {}).get(ref.speaker, []))
        loss.end_batch(True)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.ckpt"
            torch.save({"weights": loss.state_dict(), "crp": loss.state.state_dict()}, path)
            saved = torch.load(str(path), weights_only=True, mmap=True, map_location="cpu")
            restored = FreshCRPLoss(4, 8)
            restored.load_state_dict(saved["weights"], strict=True)
            restored.state.load_state_dict(saved["crp"])
            self.assertEqual(restored.state.pair_source_history, loss.state.pair_source_history)
            self.assertTrue(torch.equal(restored.W_syn, loss.W_syn))

    def test_fresh_mode_rejects_stale_empty_plan_after_start(self):
        loss = FreshCRPLoss(4, 8)
        loss.state.rebuild_pairing(loss.W)
        loss.state.lifecycle_epoch = 1
        loss.begin_batch(["a", "b"])
        with patch.object(loss.state, "plan_sources", return_value=[]):
            with self.assertRaisesRegex(RuntimeError, "no eligible"):
                loss(torch.randn(2, 4), torch.zeros(2, dtype=torch.long))


if __name__ == "__main__":
    unittest.main()
