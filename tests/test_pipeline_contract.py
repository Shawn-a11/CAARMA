"""Pipeline contract: frozen core, registry consistency, and the synthetic-loss contract for every registered arm."""

from pathlib import Path
import subprocess
import sys
import unittest

import torch
import torch.nn.functional as F
import yaml

import train_caarma_vox1_3p11_live_identity as live
import train_caarma_vox1_3p11_placed_ft as ft
from criterion.fixed_identity_loss import FixedIdentityLoss
from pipeline import arms

ROOT = Path(__file__).resolve().parents[1]
CONTRACT = 1e-3  # radial/gradient bound, as in tools/gpu_rehearsal.py


def radial_ratio(loss, device):
    labels = (torch.arange(10, device=device) * 100).repeat_interleave(5)
    x = (torch.randn(50, 192, device=device) * 200).requires_grad_()
    autocast = torch.autocast(device_type=device.type, dtype=torch.float16 if device.type == "cuda" else torch.bfloat16)
    with autocast:
        value, samples = loss(x, labels)
    assert value.dtype == torch.float32 and samples.dtype == torch.float32 and torch.isfinite(value)
    value.backward()
    return float((x.grad * F.normalize(x.detach(), dim=1)).sum(1).abs().max() / x.grad.norm(dim=1).max())


class GuardTests(unittest.TestCase):
    def test_core_is_frozen(self):
        result = subprocess.run([sys.executable, str(ROOT / "tools/pipeline_guard.py"), "check"],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


class RegistryTests(unittest.TestCase):
    def test_entries_read_the_registry(self):
        self.assertEqual(ft.ARMS, tuple(arms.FT_ARMS))
        self.assertEqual(live.ARMS, tuple(arms.LIVE_ARMS))
        self.assertEqual(ft.SYNTHETIC_WEIGHT, arms.SYNTHETIC_WEIGHT)
        self.assertEqual(live.SYNTHETIC_WEIGHT, arms.SYNTHETIC_WEIGHT)

    def test_every_arm_has_a_valid_config_and_launcher(self):
        reference = yaml.safe_load((ROOT / ft.REFERENCE_CONFIG).read_text())
        for track, registry, module in (("ft", arms.FT_ARMS, ft), ("live", arms.LIVE_ARMS, live)):
            for arm in registry:
                config = yaml.safe_load((ROOT / f"config_psc_vox1_3p11_{track}_{arm}.yaml").read_text())
                module.validate_config(config, reference)
                launcher = (ROOT / f"scripts/psc/train_vox1_3p11_{track}_{arm}.slurm").read_text()
                self.assertIn(f"config_psc_vox1_3p11_{track}_{arm}.yaml", launcher)
                self.assertNotIn("--exclude", launcher)


class SyntheticLossContractTests(unittest.TestCase):
    """Scale invariance, float32 under autocast, device-safe construction; on CUDA when present (Kaggle GPU)."""

    def setUp(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(0)

    def test_ft_arms(self):
        for arm in arms.FT_ARMS:
            loss = ft.identity_loss_for({"ft_arm": arm, "num_spk": 1211})
            if loss is None:
                continue
            with self.subTest(arm=arm):
                self.assertLess(radial_ratio(loss.to(self.device), self.device), CONTRACT)

    def test_live_arms_built_from_device_tensors(self):
        t = {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in live.load_targets().items()}
        for arm, spec in arms.LIVE_ARMS.items():
            if spec["identities"] is None:
                continue
            with self.subTest(arm=arm):
                centres = F.normalize(torch.randn(1211, 192, device=self.device), dim=1)
                z = arms.live_identities(arm, centres, t, steps=5)
                self.assertEqual(z.device.type, self.device.type)
                loss = FixedIdentityLoss(z, z - centres)
                self.assertLess(radial_ratio(loss, self.device), CONTRACT)

    def test_a_non_invariant_loss_is_caught(self):
        class Centred(torch.nn.Module):  # the 5862452 mistake: unit(x - fixed mean)
            def forward(self, x, label):
                z = F.normalize(x.float() - 20.0, dim=1)
                return (z[:, 0] ** 2).mean(), z
        self.assertGreater(radial_ratio(Centred(), self.device), 3 * CONTRACT)  # Kaggle T4: 7.2e-3


if __name__ == "__main__":
    unittest.main()
