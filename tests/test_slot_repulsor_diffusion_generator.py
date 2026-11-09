"""Slot tests for the source-track generator (criterion/repulsor_diffusion_generator.py) and its entry.

Run on a GPU (Kaggle gate or PSC compute node); never on the local CPU. They fall back to CPU only where noted.
"""

import os
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

import criterion.amsoftmax_mix_gan as gan
import criterion.repulsor_diffusion_generator as rdg
from helper.config_utils import load_experiment_config
from helper.mixup_avg import mixup_data_euc_avg
from pipeline import arms

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ROOT = Path(__file__).resolve().parents[1]


def batch(seed=0, speakers=1211, size=50, dim=192):
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(dim, speakers, generator=g).to(DEVICE)
    labels = torch.randint(0, speakers, (size,), generator=g).to(DEVICE)
    x = (torch.randn(size, dim, generator=g) * 20).to(DEVICE)
    return x, W, labels


def tiny_diffusion(dim=192, rows=4000, iterations=300, batch=512, hidden=128):
    g = torch.Generator().manual_seed(3)
    cond = F.normalize(torch.randn(rows, dim, generator=g), dim=1).to(DEVICE)
    residual = (0.05 * torch.randn(rows, dim, generator=g)).to(DEVICE) - 0.3 * cond
    model, curve = rdg.fit_diffusion(residual, cond, iterations=iterations, batch=batch, hidden=hidden)
    return model, curve, residual, cond


class SourceEquality(unittest.TestCase):
    def test_inactive_returns_the_source_output(self):
        x, W, labels = batch()
        gen = rdg.RepulsorDiffusionGenerator()
        for a, b in zip(gen(x, W, labels), mixup_data_euc_avg(x, W, labels)):
            self.assertTrue(torch.equal(a, b))

    def test_zero_steps_without_diffusion_equals_the_source(self):
        x, W, labels = batch(1)
        gen = rdg.RepulsorDiffusionGenerator(steps=0)
        gen.activate(None)
        gen.seed_batch(0, 0, 0)
        for a, b in zip(gen(x, W, labels), mixup_data_euc_avg(x, W, labels)):
            self.assertTrue(torch.allclose(a, b, atol=1e-6))

    def test_gradients_follow_the_source_path(self):
        diffusion, _, _, _ = tiny_diffusion()
        x, W, labels = batch(2)
        gen = rdg.RepulsorDiffusionGenerator(steps=20)
        gen.activate(diffusion)
        gen.seed_batch(3, 4, 0)
        grads = []
        for fn in (gen, mixup_data_euc_avg):
            xs, Ws = x.clone().requires_grad_(), W.clone().requires_grad_()
            out_x, _, out_w = fn(xs, Ws, labels)
            rx = torch.linspace(-1, 1, out_x.numel(), device=DEVICE).view_as(out_x)
            rw = torch.linspace(-1, 1, out_w.numel(), device=DEVICE).view_as(out_w)
            ((out_x * rx).sum() + (out_w * rw).sum()).backward()
            grads.append((xs.grad, Ws.grad))
        self.assertTrue(torch.allclose(grads[0][0], grads[1][0]))
        self.assertTrue(torch.allclose(grads[0][1], grads[1][1]))


class Placement(unittest.TestCase):
    def test_moves_on_the_sphere_and_lowers_the_paper_loss(self):
        x, W, labels = batch(4)
        U = F.normalize(W.t(), dim=1)
        parents = torch.stack([labels[:10], labels[10:20]], 1)
        p0 = F.normalize(U[parents].sum(1), dim=1)
        g = torch.Generator(device=DEVICE).manual_seed(0)
        p, pairs, (start, end) = rdg.place(p0, parents, U, g, steps=100, lr=0.01)
        self.assertLess(end, start)
        self.assertTrue(torch.allclose(p.norm(dim=1), torch.ones(10, device=DEVICE), atol=1e-5))
        self.assertGreater(float((p - p0).norm(dim=1).min()), 1e-4)
        for key in ("fp", "mn"):
            self.assertFalse(bool((pairs[key][..., None] == parents[:, None]).any()), key)

    def test_loss_matches_the_paramrepulsor_code(self):
        # parampacmap.models.module: NN d2/(10+d2) weight 1; FP 1/(1+d2) weight 8; MN d2/(1+d2) weight -12.
        p = torch.zeros(1, 2)
        q = torch.tensor([[[1.0, 0.0]]])  # d2 = 1 + 1 = 2
        self.assertAlmostEqual(float(rdg.repulsor_loss(p, q, q, q)), 2 / 12 + 8 / 3 - 12 * 2 / 3, places=6)

    def test_skip_parents_never_returns_a_parent(self):
        parents = torch.tensor([[3, 7], [0, 1209], [5, 5]])
        r = torch.arange(0, 1209).repeat(3, 1)
        j = rdg._skip_parents(r, parents)
        self.assertFalse(bool((j[..., None] == parents[:, None]).any()))
        self.assertTrue(bool((j < 1211).all()))


class Generator(unittest.TestCase):
    def test_deterministic_per_batch_and_seed_dependent(self):
        diffusion, _, _, _ = tiny_diffusion()
        x, W, labels = batch(5)
        gen = rdg.RepulsorDiffusionGenerator(steps=30)
        gen.activate(diffusion)
        gen.seed_batch(16, 10, 2)
        a = gen(x, W, labels)
        b = gen(x, W, labels)
        for u, v in zip(a, b):
            self.assertTrue(torch.equal(u, v))
        gen.seed_batch(16, 11, 2)
        c = gen(x, W, labels)
        self.assertFalse(torch.equal(a[0], c[0]))
        self.assertTrue(torch.equal(a[1], c[1]))

    def test_values_are_position_plus_residual(self):
        x, W, labels = batch(6)
        gen = rdg.RepulsorDiffusionGenerator(steps=50)
        gen.activate(None)
        gen.seed_batch(0, 1, 0)
        out_x, y, out_w = gen(x, W, labels)
        src_x, src_y, src_w = mixup_data_euc_avg(x, W, labels)
        self.assertTrue(torch.equal(y, src_y))
        moved = F.cosine_similarity(out_w.t(), src_w.t(), dim=1)
        self.assertTrue(bool((moved < 1 - 1e-6).any()))
        # w_new = w + |w| (p - p0) = |w| p with p0 = unit(w): the class weight keeps its norm, only its direction moves.
        self.assertTrue(torch.allclose(out_w.norm(dim=0), src_w.norm(dim=0), rtol=1e-4))
        # Without diffusion every sample moves by its own norm times its class's displacement.
        delta = F.normalize(out_w.t(), dim=1) - F.normalize(src_w.t(), dim=1)
        expected = src_x + src_x.norm(dim=1, keepdim=True) * delta[y.long()]
        self.assertTrue(torch.allclose(out_x, expected, atol=1e-4))
        summary = gen.summary()
        self.assertEqual(summary["calls"], 1)
        for key in ("cos_p0_p", "cos_nearer_parent", "cos_nearest_other"):
            self.assertTrue(-1 <= summary[key] <= 1, key)

    def test_many_realistic_batches_and_label_string_collisions(self):
        # Source class ids come from str(a) + str(b); pairs such as (1, 23) and (12, 3) share one class.
        gen = rdg.RepulsorDiffusionGenerator(steps=5)
        gen.activate(None)
        for seed in range(60):
            x, W, labels = batch(100 + seed)
            gen.seed_batch(16, seed, 0)
            out_x, y, out_w = gen(x, W, labels)
            self.assertTrue(torch.isfinite(out_x).all() and torch.isfinite(out_w).all())
        W = torch.randn(192, 40, device=DEVICE)
        W[:, 23] = W[:, 1] + 1e-3
        W[:, 3] = W[:, 12] + 1e-3
        labels = torch.tensor([1, 23, 12, 3, 30, 31], device=DEVICE)
        x = torch.randn(6, 192, device=DEVICE)
        gen.seed_batch(16, 999, 0)
        out_x, y, out_w = gen(x, W, labels)
        self.assertTrue(torch.isfinite(out_x).all())

    def test_fp16_under_autocast_with_the_source_loss(self):
        if DEVICE.type != "cuda":
            self.skipTest("CUDA only")
        diffusion, _, _, _ = tiny_diffusion()
        gen = rdg.RepulsorDiffusionGenerator(steps=20)
        gen.activate(diffusion)
        gen.seed_batch(16, 0, 0)
        original = gan.mixup_data_euc_avg
        gan.mixup_data_euc_avg = gen
        try:
            loss_module = gan.amsoftmax_gan(192, 1211).to(DEVICE)
            x = (torch.randn(50, 192, device=DEVICE) * 50).requires_grad_()
            labels = torch.randint(0, 1211, (50,), device=DEVICE)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                loss, acc, syn = loss_module(x, labels, flagSyn=True)
                real, _, syn_d = loss_module(x, labels)
            self.assertTrue(torch.isfinite(loss) and torch.isfinite(real))
            # L_syn alone must reach the encoder output and the classifier (regression: gate 50359024).
            gx, gw = torch.autograd.grad(loss, (x, loss_module.W), retain_graph=True)
            self.assertGreater(float(gx.abs().sum()), 0.0)
            self.assertGreater(float(gw.abs().sum()), 0.0)
            self.assertTrue(torch.equal(syn, syn_d))  # D input equals the L_syn samples within a batch
            (loss + real).backward()
            self.assertTrue(torch.isfinite(x.grad).all() and torch.isfinite(loss_module.W.grad).all())
        finally:
            gan.mixup_data_euc_avg = original


class Diffusion(unittest.TestCase):
    def test_fit_and_sample_match_the_residual_scale(self):
        # Production fit settings (pipeline/arms.py); an underfit toy model (width 128, 1500 iterations) gave ancestral
        # samples 1.55 x too wide on this data (gate 50359180).
        d = arms.SOURCE_ARMS["repulsor_diffusion"]["params"]["diffusion"]
        model, curve, residual, cond = tiny_diffusion(rows=20000, iterations=d["iterations"], batch=d["batch"],
                                                      hidden=d["hidden"])
        self.assertLess(curve[-1][1], curve[0][1])
        g = torch.Generator(device=DEVICE).manual_seed(0)
        sample = model.sample(cond[:2000], g)
        self.assertEqual(sample.shape, (2000, 192))
        real_cos = F.cosine_similarity(cond[:2000] + residual[:2000], cond[:2000], dim=1).median()
        fake_cos = F.cosine_similarity(cond[:2000] + sample, cond[:2000], dim=1).median()
        self.assertLess(abs(float(real_cos - fake_cos)), 0.1)
        ratio = float(sample.norm(dim=1).median() / residual[:2000].norm(dim=1).median())
        self.assertTrue(0.7 < ratio < 1.3, ratio)


class Entry(unittest.TestCase):
    def test_config_differs_from_the_311_config_only_in_the_generator_fields(self):
        import train_caarma_vox1_3p11_source as entry

        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "train.csv"
            manifest.write_text("utt_paths,utt_spk_int_labels\n" + "".join(f"a{i}.wav,{i}\n" for i in range(1211)))
            trials = Path(tmp) / "trials.txt"
            trials.write_text("1 a b\n")
            os.environ.update(CAARMA_TRAIN_MANIFEST=str(manifest), CAARMA_TRIAL_PATH=str(trials),
                              CAARMA_VOX1_EVAL_ROOT=tmp, CAARMA_RUN_ROOT=tmp, CAARMA_HUBERT_CACHE=tmp)
            config = load_experiment_config(str(ROOT / "config_psc_vox1_3p11_source_repulsor_diffusion.yaml"))
            reference = load_experiment_config(str(ROOT / entry.REFERENCE_CONFIG))
            self.assertEqual(entry.validate_config(config, reference), "repulsor_diffusion")
            with self.assertRaises(ValueError):
                entry.validate_config(dict(config, init_lr=0.001), reference)

    def test_registry(self):
        self.assertIsNone(arms.source_generator("mixup"))
        gen = arms.source_generator("repulsor_diffusion")
        self.assertIsInstance(gen, rdg.RepulsorDiffusionGenerator)
        self.assertEqual(arms.SOURCE_ARMS["repulsor_diffusion"]["params"]["start_epoch"], 16)


if __name__ == "__main__":
    unittest.main()
