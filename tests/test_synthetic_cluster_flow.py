"""Tests for Layer-2 Synthetic Speaker Multi-Session Cluster Flow."""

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


class SyntheticClusterFlowConfigTest(unittest.TestCase):
    def setUp(self):
        self._env = {k: os.environ.get(k) for k in ENV}
        os.environ.update(ENV)

    def tearDown(self):
        for k, v in self._env.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)

    def test_config_loads_and_validates(self):
        cfg = load_config(ROOT / "configs/experiments/vox1_full_syn_cluster_flow.yaml", validate_components=True)
        self.assertEqual(cfg.generator.name, "synthetic_cluster_flow")
        self.assertEqual(cfg.generator.params["session_mode"], "cfm")
        self.assertEqual(cfg.generator.params["sessions_per_class"], 2)
        self.assertEqual(cfg.synthetic.weight, 0.12)
        self.assertTrue(cfg.synthetic.shared_softmax)
        self.assertTrue(cfg.synthetic.decoupled_real_softmax)

    def test_invalid_session_mode_rejected(self):
        with self.assertRaises(ConfigError):
            load_config(
                ROOT / "configs/experiments/vox1_full_syn_cluster_flow.yaml",
                overrides=["generator.params.session_mode=bad_mode"],
                validate_components=True,
            )

    def test_hash_changes_with_session_mode_or_scale(self):
        a = load_config(ROOT / "configs/experiments/vox1_full_syn_cluster_flow.yaml")
        b = load_config(
            ROOT / "configs/experiments/vox1_full_syn_cluster_flow.yaml",
            overrides=["generator.params.session_mode=gaussian"],
        )
        c = load_config(
            ROOT / "configs/experiments/vox1_full_syn_cluster_flow.yaml",
            overrides=["generator.params.session_scale=0.5"],
        )
        self.assertNotEqual(run_hash(a), run_hash(b))
        self.assertNotEqual(run_hash(a), run_hash(c))


class SyntheticClusterFlowRuntimeTest(unittest.TestCase):
    def setUp(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch not installed in this environment")

    def test_riemannian_sphere_ops_exact_isometry(self):
        import torch
        import torch.nn.functional as F

        from caarma.components.synthetic_cluster_flow import (
            sphere_exp_map,
            sphere_log_map,
            sphere_parallel_transport,
        )

        torch.manual_seed(0)
        a = F.normalize(torch.randn(16, 32), dim=1)
        b = F.normalize(torch.randn(16, 32), dim=1)
        tau = sphere_log_map(a, b)
        # Tangency at a
        self.assertLess(float((tau * a).sum(dim=1).abs().max().item()), 1e-5)
        # Exp(Log(b)) == b
        recon = sphere_exp_map(a, tau)
        self.assertTrue(torch.allclose(recon, b, atol=1e-5))
        # Parallel transport preserves exact norm and lands in T_c S^{D-1}
        c = F.normalize(torch.randn(16, 32), dim=1)
        t_tau = sphere_parallel_transport(a, c, tau)
        self.assertLess(float((t_tau * c).sum(dim=1).abs().max().item()), 1e-5)
        self.assertTrue(torch.allclose(t_tau.norm(dim=1), tau.norm(dim=1), atol=1e-5))

    def test_end_to_end_fit_ddp_broadcast_generate_and_decoupled_backward(self):
        import torch
        import torch.nn.functional as F

        from caarma.components.losses import AMSoftmax, AMSoftmaxParams
        from caarma.components.synthetic_cluster_flow import (
            SyntheticClusterFlow,
            SyntheticClusterFlowParams,
        )

        torch.manual_seed(42)
        dim, n_spk, vids_per_spk, utts_per_vid = 32, 24, 4, 3
        dirs = F.normalize(torch.randn(n_spk, dim), dim=1)
        units_list, labels_list, vids_list = [], [], []
        for spk in range(n_spk):
            for v in range(vids_per_spk):
                v_center = F.normalize(dirs[spk] + 0.25 * torch.randn(dim), dim=0)
                vid_id = spk * 100 + v
                for _ in range(utts_per_vid):
                    u = F.normalize(v_center + 0.08 * torch.randn(dim), dim=0)
                    units_list.append(u)
                    labels_list.append(spk)
                    vids_list.append(vid_id)
        units = torch.stack(units_list)
        labels = torch.tensor(labels_list, dtype=torch.long)
        vids = torch.tensor(vids_list, dtype=torch.long)

        loss_fn = AMSoftmax(AMSoftmaxParams(margin=0.2, scale=30.0), num_speakers=n_spk, embedding_dim=dim)

        for mode in ("cfm", "gaussian", "real_bank"):
            params = SyntheticClusterFlowParams(
                fit_epoch=16,
                refit_every_epochs=5,
                bank_size=40,
                max_draws=10,
                classes_per_batch=6,
                neg_classes_per_batch=4,
                sessions_per_class=2,
                subspace_dim=6,
                subspace_residual="anisotropic",
                active_var_cutoff=0.95,
                spectrum_alpha=0.8,
                session_mode=mode,
                hidden=64,
                cfm_steps=100,
                cfm_batch=32,
                sample_steps=4,
                session_scale=1.0,
                within_scale=0.7,
                borrow_gradient=True,
                real_bank_size=48,
                seed=7,
            )
            gen = SyntheticClusterFlow(params, embedding_dim=dim, num_speakers=n_spk)
            # Zero trainable params in opt_main -> preserves B0 AdamW state on branch resume
            self.assertEqual(list(gen.parameters()), [])
            gen.on_epoch_start(16, loss_fn.W)

            state, record = gen.fit_clusters(units, labels, vids, dirs)
            self.assertEqual(record["multi_video_speakers"], n_spk)
            self.assertGreater(record["real_session_angle_deg_mean"], 1.0)
            self.assertGreater(record["syn_session_angle_deg_mean"], 1.0)
            if mode == "cfm":
                self.assertLess(record["cfm_loss_end"], record["cfm_loss_start"])

            # Verify DDP empty_state + load_state exact shape match
            empty = gen.empty_state(dim, n_spk, torch.device("cpu"))
            self.assertEqual(set(empty.keys()), set(state.keys()))
            for k in state:
                self.assertEqual(tuple(empty[k].shape), tuple(state[k].shape))
            gen.load_state(state)

            # Checkpoint round-trip
            ckpt = gen.checkpoint_state()
            gen2 = SyntheticClusterFlow(params, embedding_dim=dim, num_speakers=n_spk)
            gen2.restore_checkpoint_state(ckpt, torch.device("cpu"))
            gen2.begin_batch(16, 0, 0)

            real_emb = (F.normalize(torch.randn(10, dim), dim=1) * 5.0).detach().requires_grad_(True)
            real_y = torch.randint(0, n_spk, (10,))
            syn_batch = gen2.generate(real_emb, real_y, loss_fn.W)
            self.assertIsNotNone(syn_batch)
            assert syn_batch is not None
            self.assertEqual(tuple(syn_batch.embeddings.shape), (12, dim))
            self.assertEqual(tuple(syn_batch.labels.shape), (12,))
            self.assertEqual(tuple(syn_batch.class_weights.shape), (dim, 10))
            self.assertTrue(torch.isfinite(syn_batch.embeddings).all())

            real_loss, syn_loss, _acc = loss_fn.shared(real_emb, real_y, syn_batch, decouple_real=True)
            (real_loss + 0.12 * syn_loss).backward()
            self.assertIsNotNone(real_emb.grad)
            assert real_emb.grad is not None
            self.assertGreater(float(real_emb.grad.abs().sum().item()), 0.0)


if __name__ == "__main__":
    unittest.main()
