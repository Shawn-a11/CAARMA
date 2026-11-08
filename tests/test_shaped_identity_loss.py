"""CPU checks for criterion/shaped_identity_loss.py and the placed_shaped identity file (not CUDA/DDP proof)."""

import os
from pathlib import Path
import unittest

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

import train_caarma_vox1_3p11_placed_ft as ft
from criterion.amsoftmax_mix_gan import amsoftmax_gan
from criterion.shaped_identity_loss import ShapedIdentityLoss, rotate, towards_neighbours

ROOT = Path(__file__).resolve().parents[1]
unit = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)


def geometry(n=10, dim=192, seed=0):
    rng = np.random.default_rng(seed)
    return unit(rng.standard_normal((n, dim))).astype(np.float32), unit(rng.standard_normal((n, dim))).astype(np.float32)


def numpy_rotate(v, u, w):
    """Independent reference: Rodrigues rotation in the (u, w) plane via an orthonormal basis."""
    k = unit(w - (u @ w) * u)
    a = np.arctan2(w @ k, w @ u)
    pu, pk = v @ u, v @ k
    rest = v - np.outer(pu, u) - np.outer(pk, k)
    return rest + np.outer(np.cos(a) * pu - np.sin(a) * pk, u) + np.outer(np.sin(a) * pu + np.cos(a) * pk, k)


class RotationTests(unittest.TestCase):
    def test_takes_centre_to_identity_and_keeps_inner_products(self):
        centres, speaker = geometry()
        z = torch.nn.functional.normalize(torch.randn(10, 192), dim=1)
        w, u = torch.tensor(centres), torch.tensor(speaker)
        self.assertTrue(torch.allclose(rotate(u, u, w), w, atol=1e-5))
        r = rotate(z, u, w)
        self.assertTrue(torch.allclose((r * w).sum(1), (z * u).sum(1), atol=1e-5))
        self.assertTrue(torch.allclose(r.norm(dim=1), torch.ones(10), atol=1e-5))
        for i in range(3):
            expected = numpy_rotate(z[i:i + 1].double().numpy(), speaker[i].astype(np.float64), centres[i].astype(np.float64))
            self.assertTrue(np.allclose(r[i].double().numpy(), expected[0], atol=1e-5))

    def test_neighbour_directions_are_tangent_and_nearest(self):
        centres, speaker = geometry(30)
        t = towards_neighbours(torch.tensor(centres), torch.tensor(speaker), 10)
        self.assertEqual(tuple(t.shape), (30, 10, 192))
        self.assertLess(float((t * torch.tensor(centres)[:, None]).sum(-1).abs().max()), 1e-5)
        near = np.argsort(-(centres @ speaker.T), 1)[:, :10]
        s, w = speaker[near], centres[:, None]
        expected = s - (s * w).sum(-1, keepdims=True) * w  # (s - w) with its component along w removed
        self.assertTrue(np.allclose(t.numpy(), expected, atol=1e-5))


class LossTests(unittest.TestCase):
    def test_spread_without_noise_scales_the_angle_exactly(self):
        centres, speaker = geometry()
        loss = ShapedIdentityLoss(centres, speaker, gamma=1.12, sigma=0.0, beta=0.0)
        x = torch.randn(10, 192) * 200
        label = torch.arange(10)
        samples = loss.samples(x, label)
        z = torch.nn.functional.normalize(x, dim=1)
        before = torch.acos((z * torch.tensor(speaker)).sum(1))
        after = torch.acos((samples * torch.tensor(centres)).sum(1).clamp(-1, 1))
        self.assertTrue(torch.allclose(after, 1.12 * before, atol=1e-4))
        # Direction of deviation is the rotated one.
        r = rotate(z, torch.tensor(speaker), torch.tensor(centres))
        tangent = lambda v: torch.nn.functional.normalize(v - (v * torch.tensor(centres)).sum(1, keepdim=True) * torch.tensor(centres), dim=1)
        self.assertTrue(torch.allclose(tangent(samples), tangent(r), atol=1e-4))

    def test_speaker_centre_maps_to_identity_centre(self):
        centres, speaker = geometry()
        loss = ShapedIdentityLoss(centres, speaker, **ft.SHAPED)
        samples = loss.samples(torch.tensor(speaker) * 50, torch.arange(10))
        self.assertTrue(torch.allclose(samples, torch.tensor(centres), atol=1e-3))

    def test_softmax_gradient_and_float32_under_autocast(self):
        centres, speaker = geometry()
        loss = ShapedIdentityLoss(centres, speaker, **ft.SHAPED)
        x = (torch.randn(50, 192) * 200).requires_grad_()
        label = torch.arange(10).repeat_interleave(5)
        torch.manual_seed(1)
        value, samples = loss(x, label)
        logits = 30 * (samples @ torch.tensor(centres).T - 0.2 * nn.functional.one_hot(label, 10))
        self.assertAlmostEqual(float(value), float(nn.functional.cross_entropy(logits, label)), places=5)
        value.backward()
        self.assertTrue(torch.isfinite(x.grad).all() and float(x.grad.abs().sum()) > 0)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            v16, s16 = loss(torch.randn(10, 192).bfloat16() * 200, torch.arange(10))
        self.assertEqual((v16.dtype, s16.dtype), (torch.float32, torch.float32))
        self.assertTrue(torch.allclose(s16.norm(dim=1), torch.ones(10), atol=1e-5))

    def test_noise_is_seeded_and_widths_vary(self):
        centres, speaker = geometry()
        loss = ShapedIdentityLoss(centres, speaker, **ft.SHAPED)
        x = torch.randn(1, 192).repeat(200, 1) * 200
        label = torch.zeros(200, dtype=torch.long)
        a = loss.samples(x, label, torch.Generator().manual_seed(3))
        b = loss.samples(x, label, torch.Generator().manual_seed(3))
        self.assertTrue(torch.equal(a, b))
        angles = torch.acos((a @ torch.tensor(centres[0])).clamp(-1, 1))
        self.assertGreater(float(angles.std()), 0.0)

    def test_rejects_bad_inputs(self):
        centres, speaker = geometry()
        for args in ((centres * 2, speaker), (centres, speaker[:5]), (centres, centres)):
            with self.assertRaises(ValueError):
                ShapedIdentityLoss(*args, **ft.SHAPED)
        with self.assertRaises(ValueError):
            ShapedIdentityLoss(centres, speaker, gamma=0, sigma=0, beta=0)


class IdentityFileTests(unittest.TestCase):
    def test_uses_the_placed_file_and_its_raw_space(self):
        self.assertEqual(ft.IDENTITY_FILES["placed_shaped"], ft.IDENTITY_FILES["placed"])
        loss = ft.identity_loss_for({"ft_arm": "placed_shaped", "num_spk": 1211})
        self.assertIsInstance(loss, ShapedIdentityLoss)
        self.assertEqual((loss.gamma, loss.sigma, loss.beta), (1.12, 0.05, 0.25))
        placed = ft.identity_loss_for({"ft_arm": "placed", "num_spk": 1211})
        self.assertTrue(torch.equal(loss.centres, placed.centres))
        with np.load(ROOT / ft.IDENTITY_FILES["placed"][0]) as data:
            self.assertTrue(np.allclose(loss.speaker_centres.numpy(), data["raw_speaker_centres"]))
            c, w, (a, b) = data["raw_speaker_centres"], data["centres"], data["parents"].T
        nearer = np.median(np.maximum((w * c[a]).sum(1), (w * c[b]).sum(1)))
        self.assertTrue(0.45 < nearer < 0.52)  # placed: 0.48 to the nearer parent


class ScaleInvarianceTests(unittest.TestCase):
    """The source AM-Softmax sees x only through unit(x); a synthetic loss must too, or it can grow norms."""

    def test_loss_gradient_has_no_radial_component(self):
        centres, speaker = geometry()
        loss = ShapedIdentityLoss(centres, speaker, **ft.SHAPED)
        x = (torch.randn(50, 192) * 200).requires_grad_()
        label = torch.arange(10).repeat_interleave(5)
        g = torch.Generator().manual_seed(0)
        samples = loss.samples(x, label, g)
        value = nn.functional.cross_entropy(30 * (samples @ loss.centres.T), label)
        value.backward()
        radial = (x.grad * nn.functional.normalize(x.detach(), dim=1)).sum(1).abs()
        self.assertLess(float(radial.max() / x.grad.norm(dim=1).max()), 1e-4)
        a = loss.samples(x.detach(), label, torch.Generator().manual_seed(1))
        b = loss.samples(x.detach() * 7.0, label, torch.Generator().manual_seed(1))
        self.assertTrue(torch.allclose(a, b, atol=1e-5))


def _ddp_rank(rank, world, port, result):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    torch.manual_seed(0)
    centres, speaker = geometry()

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(16, 192)
            self.real = amsoftmax_gan(192, 10)
            self.identity = ShapedIdentityLoss(centres, speaker, **ft.SHAPED)

        def forward(self, x, label):
            emb = self.proj(x) * 100
            return self.real(emb, label)[0] + ft.SYNTHETIC_WEIGHT * self.identity(emb, label)[0]

    model = nn.parallel.DistributedDataParallel(Head(), find_unused_parameters=True)
    torch.manual_seed(rank + 1)
    model(torch.randn(20, 16), torch.arange(10).repeat_interleave(2)).backward()
    grads = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
    gathered = [torch.zeros_like(grads) for _ in range(world)]
    dist.all_gather(gathered, grads)
    towards = model.module.identity.towards
    all_towards = [torch.zeros_like(towards) for _ in range(world)]
    dist.all_gather(all_towards, towards)
    if rank == 0:
        result.put((all(torch.allclose(gathered[0], g) for g in gathered) and bool(torch.isfinite(grads).all()),
                    all(torch.equal(all_towards[0], t) for t in all_towards)))
    dist.destroy_process_group()


class DistributedTests(unittest.TestCase):
    def test_two_rank_gloo_gradients_and_buffers_agree(self):
        context = mp.get_context("spawn")
        result = context.Queue()
        port = 30000 + os.getpid() % 1000
        procs = [context.Process(target=_ddp_rank, args=(r, 2, port, result)) for r in range(2)]
        for p in procs:
            p.start()
        for p in procs:
            p.join(120)
        self.assertTrue(all(p.exitcode == 0 for p in procs))
        self.assertEqual(result.get(timeout=5), (True, True))


if __name__ == "__main__":
    unittest.main()
