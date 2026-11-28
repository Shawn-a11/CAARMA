"""Slot tests for the reparam_speaker generator (criterion/reparam_speaker_generator.py) and its entry hook (v6).

Run on a GPU (Kaggle gate or PSC compute node); never on the local CPU. They fall back to CPU only where noted.
"""

import os
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

import criterion.amsoftmax_mix_gan as gan
import criterion.reparam_speaker_generator as rsg
from helper.mixup_avg import mixup_data_euc_avg

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ROOT = Path(__file__).resolve().parents[1]
DIM, SPEAKERS = 192, 1211


def batch(seed=0, size=50):
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(DIM, SPEAKERS, generator=g).to(DEVICE)
    labels = torch.randint(0, SPEAKERS, (size,), generator=g).to(DEVICE)
    x = (torch.randn(size, DIM, generator=g) * 20).to(DEVICE)
    return x, W, labels


def synthetic_space(per_speaker=40, offset_scale=0.25, within_scale=0.05, seed=3):
    """Speakers on the sphere: unit(U_k + offset_k + anisotropic within noise); returns units, labels, U."""
    g = torch.Generator().manual_seed(seed)
    U = F.normalize(torch.randn(SPEAKERS, DIM, generator=g), dim=1)
    rotation, _ = torch.linalg.qr(torch.randn(DIM, DIM, generator=g))
    mix = rotation * torch.linspace(2.0, 0.1, DIM)[None]  # anisotropic: eigenvalues 2.0^2 ... 0.1^2 (top-10 ~0.14)
    offsets = offset_scale * rsg.project(U, torch.randn(SPEAKERS, DIM, generator=g)) / DIM ** 0.5
    labels = torch.arange(SPEAKERS).repeat_interleave(per_speaker)
    within = within_scale * (torch.randn(len(labels), DIM, generator=g) @ mix.t()) / DIM ** 0.5
    units = rsg.exp_map(U[labels], rsg.project(U[labels], offsets[labels] + within))
    return units.to(DEVICE), labels.to(DEVICE), U.to(DEVICE)


def fitted(noise="gaussian"):
    units, labels, U = synthetic_space()
    gen = rsg.ReparamSpeakerGenerator(noise=noise)
    state, record = gen.fit_state(units, labels, U, seed=42, min_utterances=2)
    gen.activate_state(state)
    return gen, state, record, (units, labels, U)


class Geometry(unittest.TestCase):
    def test_log_exp_roundtrip_and_angle(self):
        base = F.normalize(torch.randn(64, DIM, device=DEVICE), dim=1)
        y = F.normalize(base + 0.7 * torch.randn(64, DIM, device=DEVICE) / DIM ** 0.5, dim=1)
        v = rsg.log_map(base, y)
        self.assertTrue(torch.allclose(rsg.exp_map(base, v), y, atol=1e-5))
        angle = torch.acos((base * y).sum(1).clamp(-1, 1))
        self.assertTrue(torch.allclose(v.norm(dim=1), angle, atol=1e-4))
        self.assertLess(float((v * base).sum(1).abs().max()), 1e-5)

    def test_transport_keeps_norm_and_lands_in_the_tangent_space(self):
        p = F.normalize(torch.randn(64, DIM, device=DEVICE), dim=1)
        qd = F.normalize(p + 0.8 * torch.randn(64, DIM, device=DEVICE) / DIM ** 0.5, dim=1)
        v = rsg.project(p, torch.randn(64, DIM, device=DEVICE))
        w = rsg.transport(v, p, qd)
        self.assertTrue(torch.allclose(w.norm(dim=1), v.norm(dim=1), rtol=1e-4))
        self.assertLess(float((w * qd).sum(1).abs().max()), 1e-4)

    def test_pair_offsets_are_persistent_and_pair_specific(self):
        a = rsg.pair_offsets(torch.tensor([[3, 7], [7, 3]]), DIM, 42)
        b = rsg.pair_offsets(torch.tensor([[3, 7]]), DIM, 42)
        self.assertTrue(torch.equal(a[0], b[0]))
        self.assertFalse(torch.equal(a[0], a[1]))
        self.assertFalse(torch.equal(b, rsg.pair_offsets(torch.tensor([[3, 7]]), DIM, 43)))


class Fit(unittest.TestCase):
    def test_fit_recovers_the_spread_and_the_anisotropy(self):
        gen, state, record, (units, labels, U) = fitted()
        self.assertTrue(0.8 < record["gain"] < 1.25, record["gain"])
        self.assertGreater(record["top10_energy_within"], 0.10)  # the anisotropic mix; isotropic would be ~0.05
        g = torch.Generator(device=DEVICE).manual_seed(0)
        rows = torch.arange(0, len(labels), 7, device=DEVICE)
        fake = rsg.sample_like_real(state, U[labels[rows]], labels[rows], g)
        real_cos = (units[rows] * U[labels[rows]]).sum(1).median()
        fake_cos = (fake * U[labels[rows]]).sum(1).median()
        self.assertLess(abs(float(real_cos - fake_cos)), 0.02)
        for key, value in record.items():
            self.assertTrue(value == value, key)

    def test_empty_state_matches_the_fitted_shapes(self):
        _, state, _, _ = fitted()
        empty = rsg.ReparamSpeakerGenerator.empty_state(DIM, SPEAKERS, DEVICE)
        self.assertEqual(sorted(empty), sorted(state))
        for key in state:
            self.assertEqual(empty[key].shape, state[key].shape, key)
            self.assertEqual(empty[key].dtype, state[key].dtype, key)


class Generator(unittest.TestCase):
    def test_inactive_returns_the_source_output(self):
        x, W, labels = batch()
        gen = rsg.ReparamSpeakerGenerator()
        for a, b in zip(gen(x, W, labels), mixup_data_euc_avg(x, W, labels)):
            self.assertTrue(torch.equal(a, b))

    def test_position_is_the_source_and_samples_spread_around_it(self):
        for noise in rsg.NOISES:
            gen, _, record, _ = fitted(noise)
            x, W, labels = batch(1)
            gen.seed_batch(16, 0, 0)
            out_x, y, out_w = gen(x, W, labels)
            src_x, src_y, src_w = mixup_data_euc_avg(x, W, labels)
            self.assertTrue(torch.equal(y, src_y))
            self.assertTrue(torch.equal(out_w, src_w))  # the class weight (position) is unchanged
            self.assertTrue(torch.allclose(out_x.norm(dim=1), src_x.norm(dim=1), rtol=1e-4))
            mu = F.normalize(out_w.t(), dim=1)[y.long()]
            cos = F.cosine_similarity(out_x, mu, dim=1)
            self.assertTrue(bool((cos < 1 - 1e-4).all()), noise)  # a distribution, not the class point
            self.assertTrue(torch.isfinite(out_x).all())
            self.assertEqual(gen.summary()["calls"], 1)

    def test_deterministic_per_batch_and_seed_dependent(self):
        gen, _, _, _ = fitted("gaussian")
        x, W, labels = batch(5)
        gen.seed_batch(16, 10, 2)
        a, b = gen(x, W, labels), gen(x, W, labels)
        for u, v in zip(a, b):
            self.assertTrue(torch.equal(u, v))  # D step and both G calls of a batch see the same samples
        gen.seed_batch(16, 11, 2)
        self.assertFalse(torch.equal(a[0], gen(x, W, labels)[0]))

    def test_gradients_of_the_reparameterisation(self):
        for noise, encoder in (("gaussian", False), ("residual", True)):
            gen, _, _, _ = fitted(noise)
            x, W, labels = batch(2)
            gen.seed_batch(3, 4, 0)
            xs, Ws = x.clone().requires_grad_(), W.clone().requires_grad_()
            out_x, _, out_w = gen(xs, Ws, labels)
            r = torch.linspace(-1, 1, out_x.numel(), device=DEVICE).view_as(out_x)
            gx, gw = torch.autograd.grad((F.normalize(out_x, dim=1) * r).sum(), (xs, Ws), allow_unused=True)
            self.assertGreater(float(gw.abs().sum()), 0.0, noise)  # through mu = unit((W_a + W_b)/2)
            if encoder:
                self.assertGreater(float(gx.abs().sum()), 0.0)
            else:
                self.assertTrue(gx is None or float(gx.abs().sum()) == 0.0)

    def test_many_realistic_batches_and_label_string_collisions(self):
        for noise in rsg.NOISES:
            gen, _, _, _ = fitted(noise)
            for seed in range(40):
                x, W, labels = batch(100 + seed)
                gen.seed_batch(16, seed, 0)
                out_x, _, out_w = gen(x, W, labels)
                self.assertTrue(torch.isfinite(out_x).all() and torch.isfinite(out_w).all())
            W = torch.randn(DIM, SPEAKERS, device=DEVICE)
            W[:, 23] = W[:, 1] + 1e-3
            W[:, 3] = W[:, 12] + 1e-3
            labels = torch.tensor([1, 23, 12, 3, 30, 31], device=DEVICE)
            gen.seed_batch(16, 999, 0)
            self.assertTrue(torch.isfinite(gen(torch.randn(6, DIM, device=DEVICE), W, labels)[0]).all())

    def test_fp16_under_autocast_with_the_source_loss(self):
        if DEVICE.type != "cuda":
            self.skipTest("CUDA only")
        for noise in rsg.NOISES:
            gen, _, _, _ = fitted(noise)
            gen.seed_batch(16, 0, 0)
            original = gan.mixup_data_euc_avg
            gan.mixup_data_euc_avg = gen
            try:
                loss_module = gan.amsoftmax_gan(DIM, SPEAKERS).to(DEVICE)
                x = (torch.randn(50, DIM, device=DEVICE) * 50).requires_grad_()
                labels = torch.randint(0, SPEAKERS, (50,), device=DEVICE)
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    loss, _, syn = loss_module(x, labels, flagSyn=True)
                    real, _, syn_d = loss_module(x, labels)
                self.assertTrue(torch.isfinite(loss) and torch.isfinite(real))
                gx, gw = torch.autograd.grad(loss, (x, loss_module.W), retain_graph=True, allow_unused=True)
                self.assertGreater(float(gw.abs().sum()), 0.0, noise)
                if noise == "residual":
                    self.assertGreater(float(gx.abs().sum()), 0.0)
                self.assertTrue(torch.equal(syn, syn_d))
                (loss + real).backward()
                self.assertTrue(torch.isfinite(x.grad).all() and torch.isfinite(loss_module.W.grad).all())
            finally:
                gan.mixup_data_euc_avg = original


if __name__ == "__main__":
    unittest.main()
