"""GeoVirt upgrades: safe manifold gradients, EMA empirical mean base, PCA subspace placement,
Partial Virtual FC negative sampling, and spherical Center Loss control. GPU host or Kaggle."""

import unittest

import torch
import torch.nn.functional as F
from criterion.reparam_speaker_generator import exp_map, log_map, transport

import caarma.components  # noqa: F401
from caarma.components.identity_diffusion import (
    chunked_max_cos,
    fit_subspace,
    subspace_decode,
    subspace_encode,
)
from caarma.registry import ConfigError, build

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SMALL = {"start_epoch": 1, "bank_size": 40, "classes_per_batch": 6, "samples_per_class": 2, "steps": 8, "hidden": 64}


def weights(n=300, dim=192):
    g = torch.Generator().manual_seed(0)
    return torch.randn(dim, n, generator=g).to(DEVICE)


class SafeManifoldGradientTest(unittest.TestCase):
    def test_zero_tangent_has_finite_gradients(self):
        base = F.normalize(torch.randn(16, 192, device=DEVICE, generator=torch.Generator(device=DEVICE).manual_seed(1)), dim=1)
        x = base.clone().requires_grad_()
        v = log_map(base, x)
        v.pow(2).sum().backward()
        self.assertTrue(torch.isfinite(v).all())
        self.assertTrue(torch.isfinite(x.grad).all())

        z = torch.zeros(16, 192, device=DEVICE, requires_grad=True)
        out = exp_map(base, z)
        out.sum().backward()
        self.assertTrue(torch.isfinite(out).all())
        self.assertTrue(torch.isfinite(z.grad).all())

    def test_norm_preserving_positive_logit_identity(self):
        g = torch.Generator(device=DEVICE).manual_seed(2)
        mu = F.normalize(torch.randn(32, 192, device=DEVICE, generator=g), dim=1)
        w_v = F.normalize(torch.randn(32, 192, device=DEVICE, generator=g), dim=1)
        x = F.normalize(mu + 0.3 * torch.randn(32, 192, device=DEVICE, generator=g), dim=1)
        v = log_map(mu, x)
        x_tilde = exp_map(w_v, transport(v, mu, w_v))
        torch.testing.assert_close((x_tilde * w_v).sum(1), (x * mu).sum(1), atol=1e-4, rtol=1e-4)


class SubspacePlacementTest(unittest.TestCase):
    def test_subspace_sign_alignment_and_decode_unit_norm(self):
        real = F.normalize(weights(120, 192).t(), dim=1)  # N < D regime (like Vox1-10% / CUB-200)
        sub1 = fit_subspace(real, 32)
        sub2 = fit_subspace(F.normalize(real + 1e-3 * torch.randn_like(real), dim=1), 32, prev_basis=sub1["basis"])
        dots = (sub1["basis"] * sub2["basis"]).sum(0)
        self.assertTrue((dots > 0.5).all())
        z = subspace_encode(real, sub1)
        self.assertEqual(tuple(z.shape), (120, 32))
        g = torch.Generator(device=DEVICE).manual_seed(9)
        for mode in ("isotropic", "anisotropic"):
            decoded = subspace_decode(torch.randn(64, 32, device=DEVICE, generator=g), sub1, g, residual_mode=mode)
            torch.testing.assert_close(decoded.norm(dim=1), torch.ones(64, device=DEVICE), atol=1e-5, rtol=0.0)

    def test_subspace_diffusion_and_gaussian_respect_goldilocks_and_checkpoint(self):
        real_w = weights(300, 192)
        real = F.normalize(real_w.t(), dim=1)
        for identity in ("gaussian", "diffusion"):
            gen = build(
                "generator", "identity_diffusion",
                {**SMALL, "identity": identity, "recordings": "residual", "subspace_dim": 32, "joint": False},
                embedding_dim=192, num_speakers=300,
            ).to(DEVICE)
            gen.on_epoch_start(0, real_w)
            self.assertIsNotNone(gen.subspace)
            if identity == "diffusion":
                gen.begin_batch(0, 0, 0)
                loss = gen.auxiliary_loss(torch.randn(16, 192, device=DEVICE), torch.arange(16, device=DEVICE), real_w)
                self.assertTrue(torch.isfinite(loss))
            gen.on_epoch_start(1, real_w)
            self.assertIsNotNone(gen.bank)
            kept = gen.bank["z"]
            near = chunked_max_cos(kept, real, block=64)
            self.assertGreaterEqual(float(near.min()), gen.record["nearest_low"] - 1e-5)
            self.assertLessEqual(float(near.max()), gen.record["nearest_high"] + 1e-5)
            self.assertEqual(gen.record["subspace_dim"], 32)
            again = build(
                "generator", "identity_diffusion",
                {**SMALL, "identity": identity, "recordings": "residual", "subspace_dim": 32, "joint": False},
                embedding_dim=192, num_speakers=300,
            ).to(DEVICE)
            again.restore_checkpoint_state(gen.checkpoint_state(), DEVICE)
            torch.testing.assert_close(again.subspace["basis"], gen.subspace["basis"])
            torch.testing.assert_close(again.bank["z"], gen.bank["z"])

    def test_invalid_geovirt_params_rejected(self):
        for bad in (
            {"subspace_dim": -1},
            {"subspace_dim": 192},
            {"identity": "coordinate", "subspace_dim": 32},
            {"subspace_residual": "magic"},
            {"residual_base": "ema_mean", "recordings": "distribution"},
            {"use_identity_offset": False, "recordings": "distribution"},
            {"ema_momentum": 1.0},
            {"neg_classes_per_batch": -5},
            {"mutual_crowding": "bogus"},
        ):
            with self.assertRaises(ConfigError):
                build("generator", "identity_diffusion", {**SMALL, **bad}, embedding_dim=192, num_speakers=300)

    def test_mutual_crowding_none_keeps_real_annulus_without_virtual_rejection(self):
        real_w = weights(300, 192)
        real = F.normalize(real_w.t(), dim=1)
        gen = build(
            "generator", "identity_diffusion",
            {**SMALL, "identity": "gaussian", "recordings": "residual", "subspace_dim": 32,
             "bank_size": 128, "mutual_crowding": "none", "joint": False},
            embedding_dim=192, num_speakers=300,
        ).to(DEVICE)
        gen.on_epoch_start(1, real_w)
        self.assertEqual(len(gen.bank["z"]), 128)
        self.assertEqual(gen.record["crowded"], 0)
        near = chunked_max_cos(gen.bank["z"], real)
        self.assertGreaterEqual(float(near.min()), gen.record["nearest_low"] - 1e-5)
        self.assertLessEqual(float(near.max()), gen.record["nearest_high"] + 1e-5)


class EmaMeanAndPartialFCTest(unittest.TestCase):
    def setUp(self):
        self.w = weights(300, 192)
        self.directions = F.normalize(self.w.t(), dim=1)
        g = torch.Generator().manual_seed(11)
        labels = torch.arange(300, device=DEVICE).repeat_interleave(6)
        units = F.normalize(self.directions[labels] + 0.08 * torch.randn(1800, 192, generator=g).to(DEVICE), dim=1)
        self.units, self.all_labels = units, labels
        rows = torch.arange(0, 300, 6, device=DEVICE)
        self.x, self.labels = units[rows] * 2.0, labels[rows]

    def test_ema_mean_grad_reaches_x_only_and_updates_on_main_step(self):
        gen = build(
            "generator", "identity_diffusion",
            {**SMALL, "identity": "gaussian", "recordings": "residual", "residual_base": "ema_mean",
             "use_identity_offset": False, "neg_classes_per_batch": 14},
            embedding_dim=192, num_speakers=300,
        ).to(DEVICE)
        state, _ = gen.fit(self.units, self.all_labels, self.directions)
        empty = gen.empty_state(192, 300, DEVICE)
        self.assertEqual(sorted(state), sorted(empty))
        gen.load_state(state)
        gen.on_epoch_start(1, self.w)

        before_means = gen.ema_means.clone()
        x = self.x.clone().requires_grad_()
        w = self.w.clone().requires_grad_()
        gen.begin_batch(1, 0, 0)
        with torch.no_grad():
            _ = gen.generate(x, self.labels, w)
        gen.end_batch(main_update=False)
        torch.testing.assert_close(gen.ema_means, before_means)  # critic-only step never mutates EMA

        gen.begin_batch(1, 0, 0)
        out = gen.generate(x, self.labels, w)
        # Partial Virtual FC: 6 positive + 14 negative = 20 columns; labels index 0..5
        self.assertEqual(out.class_weights.shape, (192, 20))
        self.assertEqual(int(out.labels.max()), 5)
        loss = build("loss", "am_softmax", {}, embedding_dim=192, num_speakers=300).to(DEVICE)
        real_l, syn_l, _ = loss.shared(x, self.labels, out)
        syn_l.backward()
        self.assertTrue(x.grad is not None and float(x.grad.abs().sum()) > 0)
        self.assertIsNone(w.grad)  # EMA base is detached from classifier weights W

        gen.end_batch(main_update=True)
        self.assertFalse(torch.allclose(gen.ema_means, before_means))  # main update advances EMA

    def test_euclidean_transport_collapses_variance_and_keeps_grad(self):
        real_w = weights(60, 192)
        real_dirs = F.normalize(real_w.t(), dim=1)
        g = torch.Generator(device=DEVICE).manual_seed(7)
        labels = torch.arange(60, device=DEVICE).repeat_interleave(6)
        units = F.normalize(real_dirs[labels] + 0.55 * torch.randn(len(labels), 192, device=DEVICE, generator=g), dim=1)

        gen_euc = build(
            "generator", "identity_diffusion",
            {**SMALL, "identity": "gaussian", "recordings": "residual", "residual_base": "ema_mean",
             "use_identity_offset": False, "transport_mode": "euclidean", "subspace_dim": 32, "joint": False},
            embedding_dim=192, num_speakers=60,
        ).to(DEVICE)
        state, _ = gen_euc.fit(units, labels, real_dirs)
        gen_euc.load_state(state)
        gen_euc.on_epoch_start(1, real_w)
        self.assertEqual(gen_euc.subspace["basis"].shape[1], 15)  # adaptive k = min(32, 60 // 4) = 15

        x = units[:24].clone().detach().requires_grad_()
        y = labels[:24]
        gen_euc.begin_batch(1, 0, 0)
        batch = gen_euc.generate(x, y, real_w)
        metrics = gen_euc.batch_metrics()
        self.assertIsNotNone(metrics)
        # Proposition 1: Euclidean shift strictly inflates intra-class cosine relative to real intra-class cosine
        self.assertGreater(metrics["syn_intraclass_cos_med"], metrics["real_intraclass_cos_med"] + 0.02)
        loss = (batch.embeddings * batch.class_weights[:, batch.labels].t()).sum()
        loss.backward()
        self.assertTrue(x.grad is not None and torch.isfinite(x.grad).all() and float(x.grad.abs().sum()) > 0)
        summary = gen_euc.epoch_summary()
        self.assertEqual(summary["transport_mode"], "euclidean")


class CenterLossControlTest(unittest.TestCase):
    def test_inactive_before_start_epoch_and_ep16_fit_matches_geovirt(self):
        real_w = weights(30, 192)
        real_dirs = F.normalize(real_w.t(), dim=1)
        g = torch.Generator(device=DEVICE).manual_seed(11)
        labels = torch.arange(30, device=DEVICE).repeat_interleave(4)
        units = F.normalize(real_dirs[labels] + 0.3 * torch.randn(len(labels), 192, device=DEVICE, generator=g), dim=1)

        ctrl = build("structure", "center_loss", {"weight": 0.1, "start_epoch": 2},
                     num_speakers=30, embedding_dim=192).to(DEVICE)
        gen = build(
            "generator", "identity_diffusion",
            {**SMALL, "identity": "gaussian", "recordings": "residual", "residual_base": "ema_mean", "joint": False},
            embedding_dim=192, num_speakers=30,
        ).to(DEVICE)

        # Before start_epoch: strictly zero loss AND zero mutation of EMA buffers (bit-identical to B0)
        x = torch.randn(16, 192, device=DEVICE, requires_grad=True)
        y = torch.arange(16, device=DEVICE)
        ctrl.set_epoch(1)
        l0 = ctrl(x, y)
        self.assertEqual(float(l0), 0.0)
        self.assertFalse(bool(ctrl.seen.any()))

        # At start_epoch: exact fit() produces bit-identical speaker means to GeoVirt
        c_state, _ = ctrl.fit(units, labels, real_dirs)
        g_state, _ = gen.fit(units, labels, real_dirs)
        torch.testing.assert_close(c_state["means"], g_state["means"], atol=1e-6, rtol=0.0)
        ctrl.load_state(c_state)
        self.assertTrue(ctrl.seen.all())

        # Checkpoint save / restore round-trip
        ctrl2 = build("structure", "center_loss", {"weight": 0.1, "start_epoch": 2},
                      num_speakers=30, embedding_dim=192).to(DEVICE)
        ctrl2.restore_checkpoint_state(ctrl.checkpoint_state(), DEVICE)
        torch.testing.assert_close(ctrl2.means, ctrl.means)

        ctrl.set_epoch(2)
        x2 = torch.randn(16, 192, device=DEVICE, requires_grad=True)
        l1 = ctrl(x2, y)
        self.assertGreater(float(l1.detach()), 0.0)
        l1.backward()
        self.assertTrue(torch.isfinite(x2.grad).all() and float(x2.grad.abs().sum()) > 0)


class Stage1OfflineRegressionTest(unittest.TestCase):
    """Regression for incident 2026-12-01 (job 24837345): k == dim unconditional Denoiser cond shape."""

    def test_stage1_offline_full_dim_denoiser_cond_shape(self):
        from tools.geovirt_subspace_offline_check import draw_candidates, train_denoiser

        real_fit = F.normalize(weights(40, 192).t(), dim=1)
        g = torch.Generator(device=DEVICE).manual_seed(0)
        mean = real_fit.mean(0, keepdim=True)
        factor = torch.eye(192, device=DEVICE)
        model, losses = train_denoiser(real_fit, dim=192, unit=True, hidden=32, steps=4,
                                       iterations=2, batch_size=16, lr=1e-3, seed=0)
        self.assertTrue(all(torch.isfinite(torch.tensor(v)) for v in losses))
        cand = draw_candidates("diffusion", 192, "full", 8, real_fit, None, mean, factor, model, g, chunk=8)
        self.assertEqual(tuple(cand.shape), (8, 192))
        torch.testing.assert_close(cand.norm(dim=1), torch.ones(8, device=DEVICE), atol=1e-5, rtol=0.0)


class SpectrumTemperingTest(unittest.TestCase):
    """Regression checks for active-spectrum cutoff and tempering in fit_subspace / subspace_decode."""

    def test_active_spectrum_tempering_zero_null_leakage_and_default_parity(self):
        from caarma.components.identity_diffusion import fit_subspace, subspace_decode

        g = torch.Generator(device=DEVICE).manual_seed(17)
        real_sub = torch.zeros(48, 32, device=DEVICE)
        real_sub[:, :12] = torch.randn(48, 12, device=DEVICE, generator=g)
        real_sub = F.normalize(real_sub, dim=1)

        sub_plain = fit_subspace(real_sub, 4)
        sub_explicit = fit_subspace(real_sub, 4, active_var_cutoff=1.0, spectrum_alpha=1.0)
        for key in ("mean", "basis", "pc_std", "resid_iso_std", "resid_basis", "resid_std", "explained_ratio"):
            torch.testing.assert_close(sub_plain[key], sub_explicit[key], atol=0.0, rtol=0.0)

        sub_temp = fit_subspace(real_sub, 4, active_var_cutoff=0.99, spectrum_alpha=0.7)
        r_act = int(sub_temp["active_rank"].item())
        self.assertLessEqual(r_act, 12)
        self.assertGreaterEqual(r_act, 4)
        self.assertEqual(float(sub_temp["resid_std"][r_act - 4 :].abs().max().item()), 0.0)

        for mode in ("isotropic", "anisotropic"):
            z_k = torch.randn(16, 4, device=DEVICE, generator=g)
            drawn = subspace_decode(z_k, sub_temp, g, residual_mode=mode)
            self.assertEqual(tuple(drawn.shape), (16, 32))
            torch.testing.assert_close(drawn.norm(dim=1), torch.ones(16, device=DEVICE), atol=1e-5, rtol=0.0)
            self.assertLess(float(drawn[:, 12:].abs().max().item()), 1e-6)

    def test_decoupled_real_softmax_isolates_real_denominator_and_shares_syn_denominator(self):
        from caarma.components.base import SyntheticBatch

        loss_fn = build("loss", "am_softmax", {"margin": 0.2, "scale": 30.0},
                        embedding_dim=32, num_speakers=12).to(DEVICE)
        g = torch.Generator(device=DEVICE).manual_seed(77)
        x = F.normalize(torch.randn(8, 32, device=DEVICE, generator=g), dim=1)
        y = torch.arange(8, device=DEVICE)
        syn_x = F.normalize(torch.randn(6, 32, device=DEVICE, generator=g), dim=1)
        syn_y = torch.arange(6, device=DEVICE)
        syn_w = F.normalize(torch.randn(32, 20, device=DEVICE, generator=g), dim=0)
        syn_batch = SyntheticBatch(embeddings=syn_x, labels=syn_y, class_weights=syn_w)

        real_only, acc_only = loss_fn.real(x, y)
        real_coupled, syn_coupled, _ = loss_fn.shared(x, y, syn_batch, decouple_real=False)
        real_decoupled, syn_decoupled, acc_decoupled = loss_fn.shared(x, y, syn_batch, decouple_real=True)

        # Decoupled real loss must equal pure real-only AM-Softmax and strictly differ from coupled MemVir real loss
        torch.testing.assert_close(real_decoupled, real_only, atol=1e-6, rtol=0.0)
        torch.testing.assert_close(acc_decoupled, acc_only, atol=1e-6, rtol=0.0)
        self.assertGreater(float(real_coupled.item()), float(real_decoupled.item()))
        # Synthetic loss still sees the full shared [real | virtual] denominator
        torch.testing.assert_close(syn_decoupled, syn_coupled, atol=1e-6, rtol=0.0)


if __name__ == "__main__":
    unittest.main()
