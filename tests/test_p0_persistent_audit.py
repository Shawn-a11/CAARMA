"""Tests for P0 persistent supervision audit, P1 D/E/F configs, before_ep16 branch preservation, & P3 diagnostics."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import torch
from tools.audit_p0_persistent_identity import run_p0_audit
from tools.diag_synthetic_quality import _exposure_metrics, evaluate_synthetic_quality_from_embeddings

from caarma.config import load_config, run_hash

ROOT = Path(__file__).resolve().parents[1]
ENV = {
    "CAARMA_TRAIN_MANIFEST": "/data/train.csv",
    "CAARMA_TRIAL_PATH": "/data/trials.txt",
    "CAARMA_VOX1_EVAL_ROOT": "/data/test/",
    "CAARMA_HUBERT_CACHE": "/cache",
    "CAARMA_RUN_ROOT": "/runs",
}


class P0PersistentSupervisionTest(unittest.TestCase):
    def setUp(self):
        self._env = {k: os.environ.get(k) for k in ENV}
        os.environ.update(ENV)

    def tearDown(self):
        for k, v in self._env.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)

    def test_sampling_only_vs_persistent_ema_shuffle_delta(self) -> None:
        rep_none = run_p0_audit("none")
        rep_ema = run_p0_audit("ema_proto")

        self.assertTrue(rep_none["parent_blend_identical"])
        self.assertEqual(rep_none["delta_syn_loss"], 0.0)
        self.assertEqual(rep_none["delta_inv_loss"], 0.0)
        self.assertEqual(rep_none["delta_enc_grad_l2"], 0.0)

        self.assertTrue(rep_ema["parent_blend_identical"])
        self.assertTrue(rep_ema["has_persistent_proto_bank"])
        self.assertGreater(rep_ema["proto_init_after_b1"], 0)
        self.assertGreater(rep_ema["batch2_class_weights_shape"][1], len(rep_ema["batch2_vb_labels"]))
        self.assertGreater(rep_ema["delta_syn_loss"], 1e-3)
        self.assertGreater(rep_ema["delta_enc_grad_l2"], 1e-3)
        self.assertTrue(rep_ema["checkpoint_roundtrip_ok"])
        self.assertTrue(rep_ema["pair_t_deterministic_across_ranks"])

    def test_fresh_parent_paths_tracks_source_history(self) -> None:
        from caarma.components.losses import AMSoftmax, AMSoftmaxParams
        from caarma.components.session_shift_diffusion import (
            SessionShiftDiffusion,
            SessionShiftDiffusionParams,
        )

        torch.manual_seed(7)
        loss_fn = AMSoftmax(AMSoftmaxParams(margin=0.3, scale=30.0), embedding_dim=24, num_speakers=6)
        gen = SessionShiftDiffusion(
            SessionShiftDiffusionParams(
                layer_idx=2,
                mode="gaussian",
                fit_epoch=0,
                ramp_epochs=0,
                ramp_start_scale=1.0,
                shift_scale=0.5,
                virtual_speakers=True,
                sessions_per_virtual=3,
                cross_session_proto=True,
                invariance_weight=0.05,
                crp_mode="persistent_powered_crp",
                crp_alpha=2.0,
                crp_beta=0.5,
                crp_topk=4,
                crp_max_identities=12,
                crp_creation_mass_policy="count",
                crp_fixed_bank=True,
                crp_bank_size=6,
                persistent_proto_mode="ema_proto",
                fresh_parent_paths=True,
                fresh_history_size=4,
                seed=7,
            ),
            embedding_dim=24,
            num_speakers=6,
            mid_dim=16,
        )
        summaries = torch.randn(24, 16)
        lbl_fit = torch.arange(6).repeat_interleave(4)
        vids = torch.tensor([0, 0, 1, 1] * 6)
        st, _ = gen.fit_sessions(summaries, lbl_fit, vids)
        gen.load_state(st)
        gen.on_epoch_start(0, loss_fn.W)

        labels = torch.tensor([0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5])
        for step in range(2):
            paths = [f"spk{int(s)}/vid{step}/utt{i}.wav" for i, s in enumerate(labels.tolist())]
            mid = torch.randn(12, 8, 16, requires_grad=True)
            gen.begin_batch(0, step, 0, {"mapped_id": labels, "path": paths})
            shift = gen.make_mid_shift(mid, prefix_out=[mid])
            xs = shift["xs_shifted"] if isinstance(shift, dict) else (mid + shift)
            proj = torch.nn.functional.pad(xs.mean(dim=1), (0, 8))
            vb, inv = gen.build_virtual_batch(proj, loss_fn.W)
            gen.end_batch(main_update=True)

        assert gen._crp_state is not None
        self.assertGreater(len(gen._crp_state.pair_source_history), 0)
        self.assertIn("fresh_path_hit_rate", gen._last_metrics)
        self.assertGreaterEqual(gen._last_metrics["fresh_path_hit_rate"], 0.0)

    def test_stop_after_epoch_preserves_run_hash_and_configs_validate(self) -> None:
        cfg_d = load_config(ROOT / "configs/experiments/vox1_100_prepool_persistent_uniform.yaml", validate_components=True)
        cfg_e = load_config(ROOT / "configs/experiments/vox1_100_prepool_pcrp_b05.yaml", validate_components=True)
        cfg_f = load_config(ROOT / "configs/experiments/vox1_100_prepool_pcrp_b05_fresh.yaml", validate_components=True)
        cfg_e_screen = load_config(
            ROOT / "configs/experiments/vox1_100_prepool_pcrp_b05.yaml",
            overrides=["optim.stop_after_epoch=39"],
            validate_components=True,
        )
        self.assertEqual(run_hash(cfg_e), run_hash(cfg_e_screen))
        for key in ("crp_topk", "crp_max_identities", "crp_fixed_bank", "persistent_proto_mode", "sessions_per_virtual"):
            self.assertEqual(cfg_d.generator.params[key], cfg_e.generator.params[key])
            self.assertEqual(cfg_e.generator.params[key], cfg_f.generator.params[key])
        self.assertEqual(cfg_d.generator.params["crp_beta"], 0.0)
        self.assertEqual(cfg_e.generator.params["crp_beta"], 0.5)
        self.assertFalse(cfg_e.generator.params["fresh_parent_paths"])
        self.assertTrue(cfg_f.generator.params["fresh_parent_paths"])

        for name in (
            "vox1_100_scale_0",
            "vox1_100_scale_100",
            "vox1_100_scale_400",
            "vox1_100_scale_1600",
            "vox1_100_scale_4000",
            "vox1_200_b0",
        ):
            cfg = load_config(ROOT / f"configs/experiments/{name}.yaml", validate_components=True)
            self.assertEqual(cfg.optim.epochs, 60)
            self.assertEqual(cfg.optim.cosine_start_epoch, 32)

    def test_before_ep16_branch_preserves_adamw_optimizer_states(self) -> None:
        try:
            import pytorch_lightning  # noqa: F401
            import speechbrain  # noqa: F401

            from caarma.train import CaarmaTask, _prepare_branch_checkpoint
        except ImportError as exc:
            self.skipTest(f"trainer dependency missing locally: {exc}")
        tiny_ovr = [
            "encoder.params.num_blocks=2",
            "encoder.params.output_size=32",
            "encoder.params.embedding_dim=24",
            "encoder.params.linear_units=64",
        ]
        cfg_b0 = load_config(ROOT / "configs/experiments/vox1_100_b0.yaml", overrides=tiny_ovr, validate_components=True)
        cfg_e = load_config(ROOT / "configs/experiments/vox1_100_prepool_pcrp_b05.yaml", overrides=tiny_ovr, validate_components=True)
        task_b0 = CaarmaTask(cfg_b0, num_speakers=100)
        opt_b0 = task_b0.configure_optimizers()
        # Populate AdamW momentum buffers
        wav = torch.randn(2, 8000)
        lbl = torch.tensor([0, 1])
        emb = task_b0.encoder(task_b0.features(wav))
        loss, _ = task_b0.loss.real(emb, lbl)
        loss.backward()
        opt_b0.step()
        opt_b0.zero_grad()

        task_e = CaarmaTask(cfg_e, num_speakers=100)
        with tempfile.TemporaryDirectory() as tmp:
            src_ckpt = Path(tmp) / "before_ep16.ckpt"
            out_ckpt = Path(tmp) / "branch_init.ckpt"
            torch.save(
                {
                    "state_dict": task_b0.state_dict(),
                    "optimizer_states": [opt_b0.state_dict()],
                    "epoch": 15,
                    "global_step": 960,
                    "caarma": {"run_hash": run_hash(cfg_b0), "generator_name": "none"},
                },
                src_ckpt,
            )
            _, _ = _prepare_branch_checkpoint(src_ckpt, task_e, out_ckpt)
            branched = torch.load(out_ckpt, map_location="cpu", weights_only=False)
            self.assertEqual(len(branched["optimizer_states"]), 1)
            self.assertGreater(len(branched["optimizer_states"][0]["state"]), 0)

    def test_p3_diag_synthetic_quality_metrics(self) -> None:
        torch.manual_seed(11)
        real_protos = torch.nn.functional.normalize(torch.randn(10, 32), dim=1)
        pairs = []
        centers = []
        for i in range(10):
            for j in range(i + 1, 10):
                lam = 0.45
                c = torch.nn.functional.normalize(lam * real_protos[i] + (1.0 - lam) * real_protos[j], dim=0)
                pairs.append((i, j, lam))
                centers.append(c)
        k = len(pairs)
        m = 8
        syn = torch.stack(centers, dim=0).unsqueeze(1).repeat(1, m, 1) + 0.15 * torch.randn(k, m, 32)
        crp_stats = _exposure_metrics([1] * 5 + [4] * (k - 5), allocated=k, created=k)
        rep = evaluate_synthetic_quality_from_embeddings(syn, pairs, real_protos, crp_stats=crp_stats)
        self.assertEqual(rep["num_virtual_speakers"], k)
        self.assertEqual(rep["recordings_per_speaker"], m)
        self.assertGreater(rep["genuine_cos_mean"], rep["impostor_cos_mean"])
        self.assertGreater(rep["shared_parent_impostor_cos_mean"], rep["disjoint_parent_impostor_cos_mean"])
        self.assertEqual(rep["crp_singleton_count"], 5.0)
        self.assertEqual(rep["crp_occupancy"], 1.0)
        self.assertGreater(rep["crp_effective_speaker_count"], 1.0)


if __name__ == "__main__":
    unittest.main()
