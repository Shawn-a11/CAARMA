"""Tests for Pre-Pooling Frame-Level Cross-Video Session-Shift Diffusion."""

from __future__ import annotations

import os
import unittest
from pathlib import Path

from caarma.config import load_config, run_hash
from caarma.registry import ConfigError

ROOT = Path(__file__).resolve().parents[1]
ENV = {
    "CAARMA_TRAIN_MANIFEST": "/data/train.csv",
    "CAARMA_TRIAL_PATH": "/data/trials.txt",
    "CAARMA_VOX1_EVAL_ROOT": "/data/test/",
    "CAARMA_HUBERT_CACHE": "/cache",
    "CAARMA_RUN_ROOT": "/runs",
}


class SessionShiftConfigSchemaTest(unittest.TestCase):
    def setUp(self):
        self._env = {k: os.environ.get(k) for k in ENV}
        os.environ.update(ENV)

    def tearDown(self):
        for k, v in self._env.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)

    def test_prepool_config_loads_and_validates(self):
        cfg = load_config(ROOT / "configs/experiments/vox1_full_prepool_session_diff.yaml", validate_components=True)
        self.assertEqual(cfg.generator.name, "session_shift_diffusion")
        self.assertEqual(cfg.generator.params["layer_idx"], 2)
        self.assertEqual(cfg.generator.params["mode"], "cfm")
        self.assertEqual(cfg.synthetic.weight, 0.25)
        self.assertFalse(cfg.synthetic.shared_softmax)
        self.assertEqual(cfg.critic.name, "none")

    def test_prepool_virtual_speaker_config_loads_and_validates(self):
        cfg = load_config(ROOT / "configs/experiments/vox1_full_prepool_virtual_spk.yaml", validate_components=True)
        self.assertEqual(cfg.generator.name, "session_shift_diffusion")
        self.assertTrue(cfg.generator.params["virtual_speakers"])
        self.assertEqual(cfg.generator.params["sessions_per_virtual"], 2)
        self.assertEqual(cfg.synthetic.weight, 0.12)
        self.assertTrue(cfg.synthetic.shared_softmax)
        self.assertTrue(cfg.synthetic.decoupled_real_softmax)

    def test_invalid_mode_rejected(self):
        with self.assertRaises(ConfigError):
            load_config(
                ROOT / "configs/experiments/vox1_full_prepool_session_diff.yaml",
                overrides=["generator.params.mode=invalid_mode"],
                validate_components=True,
            )

    def test_hash_changes_with_layer_or_mode(self):
        a = load_config(ROOT / "configs/experiments/vox1_full_prepool_session_diff.yaml")
        b = load_config(
            ROOT / "configs/experiments/vox1_full_prepool_session_diff.yaml",
            overrides=["generator.params.mode=gaussian"],
        )
        c = load_config(
            ROOT / "configs/experiments/vox1_full_prepool_session_diff.yaml",
            overrides=["generator.params.layer_idx=3"],
        )
        self.assertNotEqual(run_hash(a), run_hash(b))
        self.assertNotEqual(run_hash(a), run_hash(c))

    def test_build_vox1_subset_manifest_scarce_videos(self) -> None:
        import csv
        import tempfile
        from pathlib import Path

        from tools.build_vox1_subset_manifest import build_subset_manifest

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dev_root = root / "dev"
            for spk in ("id10001", "id10002"):
                for vid in ("vidA", "vidB", "vidC", "vidD"):
                    vdir = dev_root / spk / vid
                    vdir.mkdir(parents=True, exist_ok=True)
                    (vdir / "00001.wav").write_bytes(b"RIFF")
                    (vdir / "00002.wav").write_bytes(b"RIFF")
            trial = root / "veri_test.txt"
            trial.write_text("1 id10999/v1/00001.wav id10999/v2/00002.wav\n")
            out_a = root / "scarce_a.csv"
            out_b = root / "scarce_b.csv"
            sum_a = build_subset_manifest(
                dev_root,
                trial,
                out_a,
                num_speakers=2,
                seed=42,
                max_videos_per_speaker=2,
                min_videos_per_speaker=2,
            )
            build_subset_manifest(
                dev_root,
                trial,
                out_b,
                num_speakers=2,
                seed=42,
                max_videos_per_speaker=2,
                min_videos_per_speaker=2,
            )
            self.assertEqual(sum_a["total_videos_selected"], 4)
            self.assertEqual(sum_a["utterances"], 8)
            self.assertEqual(sum_a["avg_videos_per_speaker"], 2.0)
            self.assertEqual(out_a.read_text(), out_b.read_text())
            rows = list(csv.DictReader(out_a.open()))
            per_spk_vids: dict[str, set[str]] = {}
            for row in rows:
                parts = Path(row["utt_paths"]).parts
                per_spk_vids.setdefault(parts[-3], set()).add(parts[-2])
            self.assertEqual({k: len(v) for k, v in per_spk_vids.items()}, {"id10001": 2, "id10002": 2})

    def test_val_schedule_preserves_run_hash_and_validates(self) -> None:
        base = load_config(ROOT / "configs/experiments/vox1_scarce2v_b0.yaml")
        dense = load_config(
            ROOT / "configs/experiments/vox1_scarce2v_b0.yaml",
            overrides=["optim.val_every_n_epochs=1", "optim.val_dense_from_epoch=null"],
        )
        self.assertEqual(run_hash(base), run_hash(dense))
        with self.assertRaises(ConfigError):
            load_config(
                ROOT / "configs/experiments/vox1_scarce2v_b0.yaml",
                overrides=["optim.val_every_n_epochs=0"],
            )


class SessionShiftRuntimeTest(unittest.TestCase):
    def setUp(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch not installed in this environment")

    def test_video_hash_deterministic_and_distinct(self):
        from caarma.components.session_shift_diffusion import extract_video_hash

        h1 = extract_video_hash("/tmp/vox/id10001/1zcIwhmdeo4/00001.wav")
        h2 = extract_video_hash("/tmp/vox/id10001/1zcIwhmdeo4/00002.wav")
        h3 = extract_video_hash("/tmp/vox/id10001/7gWzK2x9abc/00001.wav")
        self.assertEqual(h1, h2)
        self.assertNotEqual(h1, h3)

    def test_cfm_gaussian_and_real_bank_fit_broadcast_and_sample(self):
        import torch

        from caarma.components.session_shift_diffusion import SessionShiftDiffusion, SessionShiftDiffusionParams

        torch.manual_seed(0)
        dim = 32
        n_spk, vids_per_spk, utts_per_vid = 12, 4, 3
        summaries, labels, vids = [], [], []
        # Structured synthetic channel shift: true session vector depends on speaker + low-rank channel shift
        channel_basis = torch.randn(4, dim)
        for spk in range(n_spk):
            spk_vec = torch.randn(dim) * 1.5
            for v in range(vids_per_spk):
                sess_shift = torch.randn(4) @ channel_basis * 0.5
                vid_id = spk * 100 + v
                for _ in range(utts_per_vid):
                    summaries.append(spk_vec + sess_shift + torch.randn(dim) * 0.1)
                    labels.append(spk)
                    vids.append(vid_id)
        s_t = torch.stack(summaries)
        y_t = torch.tensor(labels, dtype=torch.long)
        v_t = torch.tensor(vids, dtype=torch.long)

        for mode in ("cfm", "gaussian", "real_bank"):
            params = SessionShiftDiffusionParams(
                layer_idx=2,
                mode=mode,
                fit_epoch=16,
                hidden=64,
                cfm_steps=120,
                cfm_batch=32,
                sample_steps=4,
                shift_scale=1.0,
                ramp_epochs=0,
                real_bank_size=64,
                seed=7,
            )
            gen = SessionShiftDiffusion(params, mid_dim=dim)
            # Zero trainable parameters registered on nn.Module -> preserves B0 AdamW state on branch resume
            self.assertEqual(list(gen.parameters()), [])
            gen.on_epoch_start(16, torch.empty(1))

            state, record = gen.fit_sessions(s_t, y_t, v_t)
            self.assertEqual(record["multi_video_speakers"], n_spk)
            self.assertGreater(record["session_to_within_ratio"], 1.0)
            if mode == "cfm":
                self.assertLess(record["cfm_loss_end"], record["cfm_loss_start"])

            # Verify empty_state + load_state DDP broadcast shape match
            empty = gen.empty_state(192, n_spk, torch.device("cpu"))
            self.assertEqual(set(empty.keys()), set(state.keys()))
            for k in state:
                self.assertEqual(tuple(empty[k].shape), tuple(state[k].shape))
            gen.load_state(state)

            # Checkpoint round-trip
            ckpt_st = gen.checkpoint_state()
            gen2 = SessionShiftDiffusion(params, mid_dim=dim)
            gen2.restore_checkpoint_state(ckpt_st, torch.device("cpu"))
            gen2.on_epoch_start(16, torch.empty(1))

            # Sample mid-layer shift and check shape + finiteness + invariance loss + ramp schedule
            mid_frames = torch.randn(6, 20, dim)
            delta = gen2.make_mid_shift(mid_frames)
            self.assertIsNotNone(delta)
            assert delta is not None
            self.assertEqual(tuple(delta.shape), (6, dim))
            self.assertTrue(torch.isfinite(delta).all())
            self.assertFalse(delta.requires_grad)
            self.assertIn("real_shift_to_feat_norm_ratio", record)
            self.assertIn("shift_to_feat_ratio", gen2.batch_metrics() or {})

            # Verify linear warmup schedule (0.2 -> 0.6 -> 1.0 over ramp_epochs=2)
            ramp_gen = SessionShiftDiffusion(
                SessionShiftDiffusionParams(shift_scale=1.0, ramp_epochs=2, ramp_start_scale=0.2, fit_epoch=16),
                mid_dim=dim,
            )
            ramp_gen.on_epoch_start(16, torch.empty(1))
            self.assertAlmostEqual(ramp_gen._effective_scale(), 0.2, places=6)
            ramp_gen.on_epoch_start(17, torch.empty(1))
            self.assertAlmostEqual(ramp_gen._effective_scale(), 0.6, places=6)
            ramp_gen.on_epoch_start(18, torch.empty(1))
            self.assertAlmostEqual(ramp_gen._effective_scale(), 1.0, places=6)

            clean_e = torch.randn(6, 16, requires_grad=True)
            shift_e = torch.randn(6, 16, requires_grad=True)
            inv = gen2.invariance_loss(clean_e, shift_e)
            inv.backward()
            # Stop-grad on clean anchor: clean_e.grad must be None, shift_e.grad must be non-zero
            self.assertIsNone(clean_e.grad)
            self.assertIsNotNone(shift_e.grad)
            assert shift_e.grad is not None
            self.assertGreater(float(shift_e.grad.abs().sum().item()), 0.0)

    def test_mfa_conformer_mid_shift_parity_and_gradients(self):
        try:
            import speechbrain  # noqa: F401
        except ImportError:
            self.skipTest("speechbrain not installed in this environment")
        import torch

        from caarma.components.encoders import MFAConformer, MFAConformerParams

        torch.manual_seed(42)
        enc = MFAConformer(MFAConformerParams(embedding_dim=32, num_blocks=4, output_size=32), n_mels=40)
        enc.eval()
        feat = torch.randn(3, 1, 30, 40)

        # Zero shift in eval mode must match standard MFAConformer.forward bit-closely
        ref = enc(feat)
        clean, shifted = enc.forward_with_mid_shift(
            feat, layer_idx=1, shift_fn=lambda xs: torch.zeros(xs.shape[0], xs.shape[2])
        )
        self.assertIsNotNone(shifted)
        assert shifted is not None
        self.assertTrue(torch.allclose(ref, clean, atol=1e-5))
        self.assertTrue(torch.allclose(ref, shifted, atol=1e-5))

        # Training mode with non-zero shift: grads flow to BOTH lower (block 0..1) and upper (block 2..3 + ASP + FC)
        enc.train()
        clean_t, shifted_t = enc.forward_with_mid_shift(
            feat, layer_idx=1, shift_fn=lambda xs: torch.randn(xs.shape[0], xs.shape[2]) * 0.25
        )
        assert shifted_t is not None
        self.assertFalse(torch.allclose(clean_t, shifted_t))
        loss = clean_t.pow(2).mean() + shifted_t.pow(2).mean()
        loss.backward()
        low_grad = sum(p.grad.abs().sum().item() for p in enc.net.conformer.encoders[0].parameters() if p.grad is not None)
        high_grad = sum(p.grad.abs().sum().item() for p in enc.net.conformer.encoders[3].parameters() if p.grad is not None)
        pool_grad = sum(p.grad.abs().sum().item() for p in enc.net.pooling.parameters() if p.grad is not None)
        self.assertGreater(low_grad, 0.0)
        self.assertGreater(high_grad, 0.0)
        self.assertGreater(pool_grad, 0.0)

        # Variable-length dict output with valid_lengths masks upper Conformer + ASP pooling cleanly
        enc.zero_grad(set_to_none=True)
        _, shifted_vl = enc.forward_with_mid_shift(
            feat,
            layer_idx=1,
            shift_fn=lambda xs, prefix_out: {
                "xs_shifted": xs + 0.1,
                "prefix_shifted": [h + 0.05 for h in prefix_out[:-1]],
                "valid_lengths": torch.tensor([xs.shape[1], max(2, xs.shape[1] // 2), max(2, xs.shape[1] // 3)], device=xs.device),
            },
        )
        assert shifted_vl is not None
        self.assertTrue(torch.isfinite(shifted_vl).all())
        shifted_vl.pow(2).mean().backward()
        self.assertGreater(sum(p.grad.abs().sum().item() for p in enc.net.pooling.parameters() if p.grad is not None), 0.0)

    def test_layer3_prepool_multi_session_virtual_speakers_end_to_end(self):
        import torch
        import torch.nn.functional as F

        from caarma.components.losses import AMSoftmax, AMSoftmaxParams
        from caarma.components.session_shift_diffusion import SessionShiftDiffusion, SessionShiftDiffusionParams

        torch.manual_seed(11)
        dim, emb_dim, n_spk, vids_per_spk, utts_per_vid = 32, 24, 12, 3, 2
        summaries, labels, vids = [], [], []
        for spk in range(n_spk):
            base = torch.randn(dim) * 1.5
            for v in range(vids_per_spk):
                shift = torch.randn(dim) * 0.35
                for _ in range(utts_per_vid):
                    summaries.append(base + shift + torch.randn(dim) * 0.1)
                    labels.append(spk)
                    vids.append(spk * 100 + v)
        s_t = torch.stack(summaries)
        y_t = torch.tensor(labels, dtype=torch.long)
        v_t = torch.tensor(vids, dtype=torch.long)

        params = SessionShiftDiffusionParams(
            layer_idx=2,
            mode="cfm",
            fit_epoch=16,
            hidden=64,
            cfm_steps=80,
            cfm_batch=32,
            sample_steps=4,
            shift_scale=1.0,
            ramp_epochs=2,
            ramp_start_scale=0.2,
            invariance_weight=0.1,
            virtual_speakers=True,
            sessions_per_virtual=2,
            slerp_range=(0.3, 0.7),
            seed=9,
        )
        gen = SessionShiftDiffusion(params, mid_dim=dim)
        self.assertEqual(list(gen.parameters()), [])
        gen.on_epoch_start(16, torch.empty(1))

        state, _ = gen.fit_sessions(s_t, y_t, v_t)
        empty = gen.empty_state(emb_dim, n_spk, torch.device("cpu"))
        self.assertEqual(set(empty.keys()), set(state.keys()))
        self.assertEqual(tuple(state["spk_means"].shape), (n_spk, dim))
        gen.load_state(state)

        mid_frames = torch.randn(8, 16, dim, requires_grad=True)
        prefix0 = torch.randn(8, 16, dim, requires_grad=True)
        prefix1 = torch.randn(8, 16, dim, requires_grad=True)
        out_dict = gen.make_mid_shift(mid_frames, prefix_out=[prefix0, prefix1, mid_frames])
        self.assertIsInstance(out_dict, dict)
        assert isinstance(out_dict, dict)
        xs_s = out_dict["xs_shifted"]
        pref_s = out_dict["prefix_shifted"]
        self.assertEqual(tuple(xs_s.shape), (8, 16, dim))
        self.assertEqual(len(pref_s), 2)
        self.assertTrue(torch.isfinite(xs_s).all())

        # Regression test: clean-only BatchNorm1d backward must NEVER trigger in-place version errors
        # under torch.autograd.set_detect_anomaly(True) and must keep running_mean/running_var clean-only.
        with torch.autograd.set_detect_anomaly(True):
            bn = torch.nn.BatchNorm1d(dim)
            bn.train()
            clean_feat = torch.randn(8, dim, 1, requires_grad=True)
            huge_shifted = (torch.randn(8, dim, 1) + 100.0).detach().requires_grad_(True)
            clean_out = bn(clean_feat)
            rm_after_clean = bn.running_mean.clone()
            rv_after_clean = bn.running_var.clone()
            shifted_out = F.batch_norm(
                huge_shifted, None, None, bn.weight, bn.bias, training=True, momentum=0.0, eps=bn.eps
            )
            self.assertTrue(torch.allclose(bn.running_mean, rm_after_clean))
            self.assertTrue(torch.allclose(bn.running_var, rv_after_clean))
            (clean_out.pow(2).mean() + shifted_out.pow(2).mean()).backward()
            self.assertIsNotNone(clean_feat.grad)
            self.assertIsNotNone(huge_shifted.grad)
            self.assertIsNotNone(bn.weight.grad)

        loss_fn = AMSoftmax(AMSoftmaxParams(margin=0.2, scale=30.0), num_speakers=n_spk, embedding_dim=emb_dim)
        clean_e = (F.normalize(torch.randn(8, emb_dim), dim=1) * 5.0).detach().requires_grad_(True)
        shifted_e = (F.normalize(torch.randn(8, emb_dim), dim=1) * 5.0).detach().requires_grad_(True)
        real_y = torch.randint(0, n_spk, (8,))

        virt_batch, inv_loss = gen.build_virtual_batch(shifted_e, loss_fn.W)
        self.assertEqual(tuple(virt_batch.embeddings.shape), (8, emb_dim))
        self.assertEqual(tuple(virt_batch.class_weights.shape), (emb_dim, 4))
        self.assertIn("virt_xvid_cos", gen.batch_metrics() or {})
        self.assertIn("virt_to_real_1nn", gen.batch_metrics() or {})

        real_loss, syn_loss, _ = loss_fn.shared(clean_e, real_y, virt_batch, decouple_real=True)
        (real_loss + 0.12 * syn_loss + inv_loss + xs_s.pow(2).mean() * 0.01 + pref_s[0].pow(2).mean() * 0.01).backward()
        self.assertIsNotNone(clean_e.grad)
        self.assertIsNotNone(shifted_e.grad)
        self.assertIsNotNone(mid_frames.grad)
        self.assertIsNotNone(prefix0.grad)
        assert shifted_e.grad is not None
        self.assertGreater(float(shifted_e.grad.abs().sum().item()), 0.0)

    def test_cross_session_proto_wakes_am_loss_and_disjoint_halves(self):
        import torch
        import torch.nn.functional as F

        from caarma.components.losses import AMSoftmax, AMSoftmaxParams
        from caarma.components.session_shift_diffusion import SessionShiftDiffusion, SessionShiftDiffusionParams

        torch.manual_seed(23)
        dim, emb_dim, n_spk = 32, 24, 16
        summaries, labels, vids = [], [], []
        for spk in range(n_spk):
            base = torch.randn(dim) * 1.5
            for v in range(3):
                shift = torch.randn(dim) * 0.35
                for _ in range(2):
                    summaries.append(base + shift + torch.randn(dim) * 0.1)
                    labels.append(spk)
                    vids.append(spk * 100 + v)
        s_t = torch.stack(summaries)
        y_t = torch.tensor(labels, dtype=torch.long)
        v_t = torch.tensor(vids, dtype=torch.long)

        params = SessionShiftDiffusionParams(
            layer_idx=2,
            mode="cfm",
            fit_epoch=16,
            hidden=64,
            cfm_steps=60,
            cfm_batch=32,
            sample_steps=4,
            shift_scale=1.0,
            ramp_epochs=2,
            ramp_start_scale=0.25,
            invariance_weight=0.05,
            virtual_speakers=True,
            sessions_per_virtual=2,
            slerp_range=(0.3, 0.7),
            cross_session_proto=True,
            disjoint_halves=True,
            channel_mask_ratio=0.12,
            seed=13,
        )
        gen = SessionShiftDiffusion(params, mid_dim=dim)
        gen.on_epoch_start(16, torch.empty(1))
        state, _ = gen.fit_sessions(s_t, y_t, v_t)
        gen.load_state(state)

        # Verify disjoint_halves + channel_mask_ratio + same-speaker label awareness
        batch_labels = torch.tensor([0, 1, 2, 0, 3, 4, 5, 6], dtype=torch.long)
        gen.begin_batch(16, 0, 0, {"mapped_id": batch_labels})
        mid_frames = torch.randn(8, 16, dim, requires_grad=True)
        prefix0 = torch.randn(8, 16, dim, requires_grad=True)
        out_dict = gen.make_mid_shift(mid_frames, prefix_out=[prefix0, mid_frames])
        self.assertIsInstance(out_dict, dict)
        assert isinstance(out_dict, dict)
        self.assertEqual(tuple(out_dict["xs_shifted"].shape), (8, 16, dim))

        # Construct paired virtual embeddings with realistic cross-session cosine ~0.55
        loss_fn = AMSoftmax(AMSoftmaxParams(margin=0.3, scale=30.0), num_speakers=n_spk, embedding_dim=emb_dim)
        anchor = F.normalize(torch.randn(4, emb_dim), dim=1)
        orth = F.normalize(torch.randn(4, emb_dim), dim=1)
        orth = F.normalize(orth - (orth * anchor).sum(dim=1, keepdim=True) * anchor, dim=1)
        v0 = F.normalize(anchor + 0.5 * orth, dim=1) * 5.0
        v1 = F.normalize(anchor - 0.5 * orth, dim=1) * 5.0
        shifted_e = torch.stack([v0, v1], dim=1).reshape(8, emb_dim).detach().requires_grad_(True)
        clean_e = (F.normalize(torch.randn(8, emb_dim), dim=1) * 5.0).detach().requires_grad_(True)

        # Cross-session leave-one-out prototypes must be exact unit vectors with ZERO self-leakage
        batches, inv_loss = gen.build_virtual_batch(shifted_e, loss_fn.W)
        self.assertIsInstance(batches, list)
        self.assertEqual(len(batches), 2)
        for vb in batches:
            norms = vb.class_weights.float().norm(dim=0)
            self.assertTrue(torch.allclose(norms, torch.ones_like(norms), atol=1e-5))
        self.assertTrue(torch.allclose(batches[0].class_weights.float().t(), F.normalize(v1.float(), dim=1), atol=1e-5))
        self.assertTrue(torch.allclose(batches[1].class_weights.float().t(), F.normalize(v0.float(), dim=1), atol=1e-5))

        real_loss, syn_0, _ = loss_fn.shared(clean_e, batch_labels, batches[0], decouple_real=True)
        _, syn_1, _ = loss_fn.shared(clean_e, batch_labels, batches[1], decouple_real=True)
        syn_xproto = 0.5 * (syn_0 + syn_1)

        # Compare against legacy mean-centroid prototype: cross-session proto MUST wake up am_loss_syn
        gen_legacy = SessionShiftDiffusion(
            SessionShiftDiffusionParams(**{**params.__dict__, "cross_session_proto": False}), mid_dim=dim
        )
        gen_legacy._last_virt_meta = gen._last_virt_meta
        vb_leg, _ = gen_legacy.build_virtual_batch(shifted_e.detach(), loss_fn.W)
        _, syn_legacy, _ = loss_fn.shared(clean_e.detach(), batch_labels, vb_leg, decouple_real=True)
        self.assertGreater(float(syn_xproto.item()), float(syn_legacy.item()) * 5.0)

        with torch.autograd.set_detect_anomaly(True):
            (
                real_loss
                + 0.07 * syn_xproto
                + inv_loss
                + out_dict["xs_shifted"].pow(2).mean() * 0.01
                + out_dict["prefix_shifted"][0].pow(2).mean() * 0.01
            ).backward()
        self.assertIsNotNone(shifted_e.grad)
        self.assertIsNotNone(mid_frames.grad)
        self.assertIsNotNone(prefix0.grad)

    def test_adain_film_512d_fit_ddp_broadcast_and_modulation(self):
        import math

        import torch

        from caarma.components.session_shift_diffusion import SessionShiftDiffusion, SessionShiftDiffusionParams

        torch.manual_seed(31)
        dim, emb_dim, n_spk = 16, 24, 12
        # Summaries are [mu, log_std] of shape (N, 2*dim)
        summaries, labels, vids = [], [], []
        for spk in range(n_spk):
            base_mu = torch.randn(dim) * 1.2
            base_ls = torch.randn(dim) * 0.2
            for v in range(3):
                d_mu = torch.randn(dim) * 0.3
                d_ls = torch.randn(dim) * 0.25
                for _ in range(2):
                    summaries.append(torch.cat([base_mu + d_mu + torch.randn(dim) * 0.05,
                                                base_ls + d_ls + torch.randn(dim) * 0.05]))
                    labels.append(spk)
                    vids.append(spk * 100 + v)
        s_t = torch.stack(summaries)
        y_t = torch.tensor(labels, dtype=torch.long)
        v_t = torch.tensor(vids, dtype=torch.long)

        params = SessionShiftDiffusionParams(
            layer_idx=2,
            mode="cfm",
            fit_epoch=8,
            refit_every_epochs=4,
            hidden=64,
            cfm_steps=60,
            cfm_batch=32,
            sample_steps=4,
            shift_scale=0.55,
            ramp_epochs=2,
            ramp_start_scale=0.2727,
            invariance_weight=0.05,
            virtual_speakers=True,
            sessions_per_virtual=2,
            slerp_range=(0.3, 0.7),
            cross_session_proto=True,
            disjoint_halves=True,
            channel_mask_ratio=0.12,
            affine_film=True,
            log_std_clamp=0.7,
            seed=19,
        )
        gen = SessionShiftDiffusion(params, mid_dim=dim)
        self.assertEqual(gen.stat_dim, 2 * dim)
        gen.on_epoch_start(8, torch.empty(1))
        self.assertAlmostEqual(gen._effective_scale(), 0.15, places=3)
        gen.on_epoch_start(9, torch.empty(1))
        self.assertAlmostEqual(gen._effective_scale(), 0.35, places=3)
        gen.on_epoch_start(10, torch.empty(1))
        self.assertAlmostEqual(gen._effective_scale(), 0.55, places=3)

        state, rec = gen.fit_sessions(s_t, y_t, v_t)
        self.assertIn("real_dmu_norm_mean", rec)
        self.assertIn("real_dlogstd_norm_mean", rec)
        # Exact DDP shape parity between rank-0 fit_sessions and rank-1..3 empty_state
        empty = gen.empty_state(emb_dim, n_spk, torch.device("cpu"))
        self.assertEqual(set(empty.keys()), set(state.keys()))
        for k in state:
            self.assertEqual(tuple(empty[k].shape), tuple(state[k].shape), f"shape mismatch on {k}")

        gen2 = SessionShiftDiffusion(params, mid_dim=dim)
        gen2.load_state(state)
        gen2.on_epoch_start(8, torch.empty(1))
        gen2.begin_batch(8, 0, 0, {"mapped_id": torch.arange(8)})
        mid_frames = torch.randn(8, 16, dim, requires_grad=True)
        prefix0 = torch.randn(8, 16, dim, requires_grad=True)
        out = gen2.make_mid_shift(mid_frames, prefix_out=[prefix0, mid_frames])
        self.assertIsInstance(out, dict)
        assert isinstance(out, dict)
        self.assertEqual(tuple(out["xs_shifted"].shape), (8, 16, dim))
        self.assertTrue(torch.isfinite(out["xs_shifted"]).all())
        m = gen2.batch_metrics() or {}
        self.assertIn("film_gamma_mean", m)
        self.assertGreaterEqual(m["film_gamma_mean"], math.exp(-0.7) - 1e-3)
        self.assertLessEqual(m["film_gamma_mean"], math.exp(0.7) + 1e-3)
        with torch.autograd.set_detect_anomaly(True):
            (out["xs_shifted"].pow(2).mean() + out["prefix_shifted"][0].pow(2).mean()).backward()
        self.assertIsNotNone(mid_frames.grad)
        self.assertIsNotNone(prefix0.grad)

    def test_high_leverage_cosine_asym_crop_hard_pair_m3_and_prepool_critic(self):
        import torch
        import torch.nn.functional as F

        from caarma.components.critics import ProjectionMLPCritic, ProjectionMLPParams
        from caarma.components.losses import AMSoftmax, AMSoftmaxParams
        from caarma.components.session_shift_diffusion import SessionShiftDiffusion, SessionShiftDiffusionParams
        from caarma.config import optimizer_learning_rate

        # 1. Verify Ep 16->29 cosine annealing matches B0 exactly through Ep 15 and decays 1e-3 -> 1e-5 smoothly
        for ep in (0, 5, 15):
            lr_step = optimizer_learning_rate(2e-3, 3000, 2000, ep, 16, 0.5)
            lr_cos = optimizer_learning_rate(
                2e-3, 3000, 2000, ep, 16, 0.5, cosine_start_epoch=16, min_lr=1e-5, total_epochs=30
            )
            self.assertAlmostEqual(lr_step, lr_cos, places=10)
        self.assertAlmostEqual(
            optimizer_learning_rate(2e-3, 3000, 2000, 16, 16, 0.5, cosine_start_epoch=16, min_lr=1e-5, total_epochs=30),
            1e-3,
            places=8,
        )
        lr_mid = optimizer_learning_rate(2e-3, 3000, 2000, 22, 16, 0.5, cosine_start_epoch=16, min_lr=1e-5, total_epochs=30)
        self.assertTrue(1e-5 < lr_mid < 1e-3)
        self.assertAlmostEqual(
            optimizer_learning_rate(2e-3, 3000, 2000, 29, 16, 0.5, cosine_start_epoch=16, min_lr=1e-5, total_epochs=30),
            1e-5,
            places=8,
        )

        # 2. Verify M=3 + asymmetric_crop + time_mask_ratio + hard_pair_topk=4 + LOO 3-view prototypes
        torch.manual_seed(53)
        dim, emb_dim, n_spk = 16, 24, 12
        summaries, labels, vids = [], [], []
        for spk in range(n_spk):
            base_mu = torch.randn(dim)
            base_ls = torch.randn(dim) * 0.2
            for v in range(3):
                for _ in range(2):
                    summaries.append(torch.cat([base_mu + torch.randn(dim) * 0.2, base_ls + torch.randn(dim) * 0.1]))
                    labels.append(spk)
                    vids.append(spk * 100 + v)
        params = SessionShiftDiffusionParams(
            layer_idx=2,
            mode="cfm",
            fit_epoch=16,
            hidden=64,
            cfm_steps=40,
            cfm_batch=32,
            sample_steps=4,
            shift_scale=1.0,
            ramp_epochs=0,
            invariance_weight=0.06,
            virtual_speakers=True,
            sessions_per_virtual=3,
            slerp_range=(0.3, 0.7),
            cross_session_proto=True,
            disjoint_halves=True,
            asymmetric_crop=True,
            short_crop_range=(0.35, 0.50),
            time_mask_ratio=0.15,
            channel_mask_ratio=0.15,
            hard_pair_topk=4,
            affine_film=True,
            seed=23,
        )
        gen = SessionShiftDiffusion(params, mid_dim=dim)
        state, _ = gen.fit_sessions(torch.stack(summaries), torch.tensor(labels), torch.tensor(vids))
        gen.load_state(state)

        loss_fn = AMSoftmax(AMSoftmaxParams(margin=0.2, scale=30.0), embedding_dim=emb_dim, num_speakers=n_spk)
        gen.on_epoch_start(16, loss_fn.W)
        batch_labels = torch.arange(9, dtype=torch.long)
        gen.begin_batch(16, 0, 0, {"mapped_id": batch_labels})
        mid_frames = torch.randn(9, 24, dim, requires_grad=True)
        prefix0 = torch.randn(9, 24, dim, requires_grad=True)
        # Hard partner indices never collide with self speaker
        a_idx = torch.arange(3)
        b_idx = gen._select_partner_indices(mid_frames, batch_labels, a_idx, mid_frames.device)
        self.assertTrue((batch_labels[a_idx] != batch_labels[b_idx]).all())

        out = gen.make_mid_shift(mid_frames, prefix_out=[prefix0, mid_frames])
        assert isinstance(out, dict)
        self.assertIn("valid_lengths", out)
        vl = out["valid_lengths"]
        assert isinstance(vl, torch.Tensor)
        for idx_r in range(9):
            v_i = int(vl[idx_r].item())
            if idx_r % 3 == 0:
                self.assertEqual(v_i, 24)
            else:
                self.assertTrue(2 <= v_i <= 12)
                self.assertEqual(float(out["xs_shifted"][idx_r, v_i:].abs().max().item()), 0.0)  # type: ignore[index]
                self.assertEqual(float(out["prefix_shifted"][0][idx_r, v_i:].abs().max().item()), 0.0)  # type: ignore[index]
        with torch.autograd.set_detect_anomaly(True):
            out["xs_shifted"].pow(2).mean().backward(retain_graph=True)  # type: ignore[union-attr]
        self.assertIsNotNone(mid_frames.grad)
        self.assertTrue(torch.isfinite(mid_frames.grad).all())
        shifted_emb = torch.randn(9, emb_dim, requires_grad=True)
        real_emb = torch.randn(9, emb_dim, requires_grad=True)
        virt_batches, inv_loss = gen.build_virtual_batch(shifted_emb, loss_fn.W)
        self.assertIsInstance(virt_batches, list)
        self.assertEqual(len(virt_batches), 3)  # M=3 recordings per virtual speaker
        real_loss, syn_0, _ = loss_fn.shared(real_emb, batch_labels, virt_batches[0], decouple_real=True)
        syn_losses = [syn_0] + [
            loss_fn.shared(real_emb, batch_labels, vb, decouple_real=True)[1] for vb in virt_batches[1:]
        ]

        # 3. Verify pre-pooling ProjectionMLPCritic D/G wiring + detect_anomaly autograd
        critic = ProjectionMLPCritic(ProjectionMLPParams(hidden=32, lambda_cap=0.015), embedding_dim=emb_dim)
        fake_emb = torch.cat([vb.embeddings for vb in virt_batches], dim=0)
        fake_cond = torch.cat([vb.class_weights[:, vb.labels].detach().t() for vb in virt_batches], dim=0)
        real_cond = loss_fn.W[:, batch_labels].detach().t()
        critic.set_conditions(real_cond, fake_cond)
        d_loss = critic.d_loss(real_emb.detach(), fake_emb.detach())
        with torch.autograd.set_detect_anomaly(True):
            d_loss.backward()
        critic.zero_grad(set_to_none=True)
        critic.set_conditions(real_cond, fake_cond)
        g_loss = critic.g_loss(real_emb, fake_emb)
        total = real_loss + 0.09 * (sum(syn_losses) / 3.0) + inv_loss + 0.015 * g_loss
        with torch.autograd.set_detect_anomaly(True):
            total.backward()
        self.assertIsNotNone(shifted_emb.grad)
        self.assertIsNotNone(real_emb.grad)
        self.assertTrue(torch.isfinite(shifted_emb.grad).all())
        self.assertGreater(float(F.normalize(shifted_emb.grad, dim=1).norm().item()), 0.0)

    def test_persistent_powered_crp_and_prefix_bank_roundtrip(self):
        import random

        import torch

        from caarma.components.losses import AMSoftmax, AMSoftmaxParams
        from caarma.components.session_shift_diffusion import SessionShiftDiffusion, SessionShiftDiffusionParams

        torch.manual_seed(31)
        random.seed(31)
        dim, emb_dim, n_spk = 16, 12, 10
        summaries, labels, vids = [], [], []
        for spk in range(n_spk):
            base_mu = torch.randn(dim) * 1.2
            base_ls = torch.randn(dim) * 0.2
            for v in range(2):
                shift_mu = torch.randn(dim) * 0.25
                shift_ls = torch.randn(dim) * 0.1
                for _ in range(2):
                    summaries.append(
                        torch.cat([base_mu + shift_mu + torch.randn(dim) * 0.08, base_ls + shift_ls])
                    )
                    labels.append(spk)
                    vids.append(spk * 10 + v)
        s_t = torch.stack(summaries)
        y_t = torch.tensor(labels, dtype=torch.long)
        v_t = torch.tensor(vids, dtype=torch.long)
        loss_fn = AMSoftmax(AMSoftmaxParams(margin=0.2, scale=20.0), num_speakers=n_spk, embedding_dim=emb_dim)

        for crp_mode, beta in (
            ("persistent_uniform", 0.0),
            ("persistent_crp", 1.0),
            ("persistent_powered_crp", 0.75),
            ("persistent_powered_crp", 0.5),
        ):
            params = SessionShiftDiffusionParams(
                layer_idx=2,
                mode="cfm",
                fit_epoch=0,
                hidden=32,
                cfm_steps=20,
                cfm_batch=16,
                sample_steps=2,
                shift_scale=1.0,
                ramp_epochs=0,
                invariance_weight=0.05,
                virtual_speakers=True,
                sessions_per_virtual=3,
                cross_session_proto=True,
                asymmetric_crop=True,
                affine_film=True,
                crp_mode=crp_mode,
                crp_alpha=2.0,
                crp_beta=beta,
                crp_topk=4,
                crp_max_identities=20,
                crp_creation_mass_policy="count",
                seed=31,
            )
            gen = SessionShiftDiffusion(params, mid_dim=dim)
            gen.on_epoch_start(0, loss_fn.W)
            state, _ = gen.fit_sessions(s_t, y_t, v_t)
            gen.load_state(state)

            # Warm bank on all speakers, then run a batch with only a subset so bank fallback runs
            warm_labels = torch.arange(n_spk, dtype=torch.long)
            gen.begin_batch(0, 0, 0, {"mapped_id": warm_labels})
            mid_warm = torch.randn(n_spk, 12, dim, requires_grad=True)
            pref_warm = torch.randn(n_spk, 12, dim, requires_grad=True)
            out_w = gen.make_mid_shift(mid_warm, prefix_out=[pref_warm, mid_warm])
            assert isinstance(out_w, dict)
            stats_w = gen.end_batch(main_update=True)
            assert stats_w is not None

            sub_labels = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1, 2], dtype=torch.long)
            gen.begin_batch(0, 1, 0, {"mapped_id": sub_labels})
            mid_sub = torch.randn(9, 12, dim, requires_grad=True)
            pref_sub = torch.randn(9, 12, dim, requires_grad=True)
            with torch.autograd.set_detect_anomaly(True):
                out_s = gen.make_mid_shift(mid_sub, prefix_out=[pref_sub, mid_sub])
                assert isinstance(out_s, dict)
                out_s["xs_shifted"].pow(2).mean().backward()  # type: ignore[union-attr]
            self.assertIsNotNone(mid_sub.grad)
            stats_s = gen.end_batch(main_update=True)
            assert stats_s is not None
            self.assertGreater(stats_s["crp_num_created"], 0.0)
            self.assertAlmostEqual(stats_s["crp_beta"], beta, places=5)
            ep_sum = gen.epoch_summary()
            assert ep_sum is not None
            self.assertIn("crp_exposure_gini", ep_sum)

        # Checkpoint roundtrip + audit_crp_occupancy compatibility keys
        ckpt = gen.checkpoint_state()
        assert ckpt is not None
        self.assertIn("crp_state", ckpt)
        self.assertTrue({"pair_visits", "pair_col", "max_cols"}.issubset(set(ckpt["crp_state"].keys())))
        gen2 = SessionShiftDiffusion(params, mid_dim=dim)
        gen2.restore_checkpoint_state(ckpt, torch.device("cpu"))
        assert gen2._crp_state is not None
        self.assertEqual(gen2._crp_state.total_pair_visits, gen._crp_state.total_pair_visits)

        # Deterministic DDP registry & pair_t consistency across independent ranks given same W
        gen_rank0 = SessionShiftDiffusion(params, mid_dim=dim)
        gen_rank1 = SessionShiftDiffusion(params, mid_dim=dim)
        gen_rank0.on_epoch_start(0, loss_fn.W)
        gen_rank1.on_epoch_start(0, loss_fn.W)
        gen_rank0.load_state(state)
        gen_rank1.load_state(state)
        assert gen_rank0._crp_state is not None and gen_rank1._crp_state is not None
        self.assertEqual(gen_rank0._crp_state.pair_col, gen_rank1._crp_state.pair_col)
        gen_rank0.begin_batch(0, 0, 0, {"mapped_id": warm_labels})
        gen_rank1.begin_batch(0, 0, 1, {"mapped_id": warm_labels})
        gen_rank0.make_mid_shift(mid_warm.detach().clone().requires_grad_(True))
        gen_rank1.make_mid_shift(mid_warm.detach().clone().requires_grad_(True))
        shared_keys = set(gen_rank0._crp_state.pair_t) & set(gen_rank1._crp_state.pair_t)
        for k in shared_keys:
            self.assertEqual(gen_rank0._crp_state.pair_t[k], gen_rank1._crp_state.pair_t[k])

    def test_fixed_bank_scaling_and_exposure_gini_separation(self):
        import random

        import torch

        from caarma.components.session_shift_diffusion import SessionShiftDiffusion, SessionShiftDiffusionParams

        def _run_exposure(beta: float, fixed_k: int) -> dict[str, float]:
            torch.manual_seed(77)
            random.seed(77)
            dim, n_spk = 16, 12
            w = torch.randn(dim, n_spk)
            summaries, labels, vids = [], [], []
            for spk in range(n_spk):
                for v in range(2):
                    for _ in range(2):
                        summaries.append(torch.randn(dim))
                        labels.append(spk)
                        vids.append(spk * 10 + v)
            params = SessionShiftDiffusionParams(
                layer_idx=2,
                mode="gaussian",
                fit_epoch=0,
                sample_steps=2,
                virtual_speakers=True,
                sessions_per_virtual=3,
                crp_mode="persistent_powered_crp",
                crp_beta=beta,
                crp_topk=11,
                crp_max_identities=fixed_k,
                crp_creation_mass_policy="count",
                crp_fixed_bank=True,
                seed=77,
            )
            gen = SessionShiftDiffusion(params, mid_dim=dim)
            gen.on_epoch_start(0, w)
            state, _ = gen.fit_sessions(torch.stack(summaries), torch.tensor(labels), torch.tensor(vids))
            gen.load_state(state)
            gen.on_epoch_start(0, w)
            for step in range(30):
                lbl = torch.arange(n_spk, dtype=torch.long)
                gen.begin_batch(0, step, 0, {"mapped_id": lbl})
                gen.make_mid_shift(torch.randn(n_spk, 8, dim, requires_grad=True))
                gen.end_batch(main_update=True)
            assert gen._crp_state is not None
            return gen._crp_state.occupancy_audit()

        for k_syn in (10, 40):
            a0 = _run_exposure(0.0, k_syn)
            a1 = _run_exposure(1.0, k_syn)
            self.assertEqual(int(a0["crp_num_created"]), k_syn)
            self.assertEqual(int(a1["crp_num_created"]), k_syn)
            self.assertGreater(a1["crp_exposure_gini"], a0["crp_exposure_gini"])
            self.assertGreater(a0["crp_exposure_perplexity"], a1["crp_exposure_perplexity"])


if __name__ == "__main__":
    unittest.main()
