"""Tests for tools/diag_2v_suite.py (checkpoint discovery, variance decomposition, geometry, gradients)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from tools.diag_2v_suite import (
    compute_layer_trial_geometry,
    compute_variance_decomposition,
    discover_epoch_checkpoints,
    partition_encoder_param_groups,
    summarize_gradient_pair,
)

from caarma.components.encoders import MFAConformer, MFAConformerParams


class Diag2VSuiteTest(unittest.TestCase):
    def test_discover_epoch_checkpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_dir = Path(tmp) / "checkpoints"
            ckpt_dir.mkdir(parents=True)
            (ckpt_dir / "before_ep16.ckpt").touch()
            (ckpt_dir / "last5_eepoch=44.ckpt").touch()
            (ckpt_dir / "epoch=55_cosine_eer=11.87.ckpt").touch()
            found = discover_epoch_checkpoints(Path(tmp))
            self.assertEqual(sorted(found.keys()), [15, 44, 55])

    def test_variance_decomposition_separates_session_and_speaker(self) -> None:
        rng = np.random.default_rng(7)
        vecs, spks, vids = [], [], []
        for s in range(6):
            spk_vec = rng.normal(0.0, 2.0, size=16)
            for v in range(2):
                sess_shift = rng.normal(0.0, 0.8, size=16)
                for _ in range(3):
                    vecs.append(spk_vec + sess_shift + rng.normal(0.0, 0.1, size=16))
                    spks.append(s)
                    vids.append(s * 10 + v)
        out = compute_variance_decomposition(np.stack(vecs), spks, vids)
        self.assertGreater(out["speaker_variance"], out["session_variance"])
        self.assertGreater(out["session_variance"], out["within_video_variance"])
        self.assertAlmostEqual(
            out["session_to_speaker_ratio"],
            out["session_variance"] / out["speaker_variance"],
            places=8,
        )

    def test_layer_trial_geometry_computes_p99_and_erank(self) -> None:
        rng = np.random.default_rng(11)
        eval_root = Path("/tmp/fake_eval")
        u1 = (eval_root / "id1/v1/a.wav").as_posix()
        u2 = (eval_root / "id1/v2/b.wav").as_posix()
        u3 = (eval_root / "id2/v1/c.wav").as_posix()
        u4 = (eval_root / "id2/v2/d.wav").as_posix()
        base1 = rng.normal(size=12)
        base2 = rng.normal(size=12)
        vecs = np.stack([
            base1 + rng.normal(scale=0.05, size=12),
            base1 + rng.normal(scale=0.05, size=12),
            base2 + rng.normal(scale=0.05, size=12),
            base2 + rng.normal(scale=0.05, size=12),
        ])
        idx_map = {u1: 0, u2: 1, u3: 2, u4: 3}
        trials = [
            (1, "id1/v1/a.wav", "id1/v2/b.wav"),
            (1, "id2/v1/c.wav", "id2/v2/d.wav"),
            (0, "id1/v1/a.wav", "id2/v1/c.wav"),
            (0, "id1/v2/b.wav", "id2/v2/d.wav"),
        ]
        geo = compute_layer_trial_geometry(vecs, idx_map, trials, eval_root)
        self.assertIn("hard_impostor_p99", geo)
        self.assertGreater(geo["genuine_cos_mean"], geo["impostor_cos_mean"])
        self.assertGreater(geo["effective_rank"], 1.0)

    def test_partition_encoder_param_groups_and_gradient_summary(self) -> None:
        enc = MFAConformer(MFAConformerParams(embedding_dim=16, num_blocks=6, output_size=32))
        groups = partition_encoder_param_groups(enc)
        self.assertEqual(
            set(groups.keys()),
            {"embed_subsampling", "blocks_0_to_2", "blocks_3_to_5", "asp_bn_fc"},
        )
        all_grouped = sum(len(v) for v in groups.values())
        params = [p for p in enc.parameters() if p.requires_grad]
        self.assertEqual(all_grouped, len(params))

        x = torch.randn(4, 40, 80)
        emb = enc(x)
        loss_r = emb.pow(2).mean()
        loss_s = (emb - 0.1).pow(2).mean()
        g_r = torch.autograd.grad(loss_r, params, retain_graph=True, allow_unused=True)
        g_s = torch.autograd.grad(loss_s, params, retain_graph=False, allow_unused=True)
        summary = summarize_gradient_pair(g_r, g_s, params, groups)
        self.assertGreater(summary["global"]["real_grad_norm"], 0.0)
        self.assertGreater(summary["global"]["weighted_syn_grad_norm"], 0.0)
        self.assertAlmostEqual(
            sum(v["real_grad_sq_share"] for v in summary["layers"].values()),
            1.0,
            places=5,
        )


if __name__ == "__main__":
    unittest.main()
