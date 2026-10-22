"""CPU evidence for the Vox1 3.11 samples-per-class arm (K=5); not CUDA/DDP proof."""

import collections
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch
from torch import nn
import yaml
from pytorch_lightning import Trainer, seed_everything
from torch.utils.data import DataLoader, Dataset

import train_caarma_vox1_3p11_synth_k5 as arm
import train_paper_aligned as control
from criterion.amsoftmax_mix_gan import amsoftmax_gan
from criterion.build_criterion import build_criterion
from feature.build_feature import build_feature
from helper.mixup_avg import mixup_data_euc_avg
from model.model_build import build_model


ROOT = Path(__file__).resolve().parents[1]


class TinyHubert(nn.Module):
    """Stand-in for MixupDiscriminator (no HuBERT download); consumes RNG like a head."""

    def __init__(self, **kwargs):
        super().__init__()
        self.freeze_hubert = False
        self.proj = nn.Linear(192, 1)

    def forward(self, x):
        return self.proj(x)


class TrainSet(Dataset):
    def __init__(self, n, speakers):
        self.n, self.speakers = n, speakers

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        g = torch.Generator().manual_seed(i)
        return {"waveform": torch.randn(16000, generator=g) * .1, "mapped_id": i % self.speakers,
                "path": f"id{i % self.speakers}/clip/{i:05d}.wav"}


class EvalSet(Dataset):
    def __init__(self, paths, root):
        self.paths, self.root = paths, root

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        path = os.path.normpath(os.path.join(self.root, self.paths[i]))
        data, _ = sf.read(path, dtype="float32")
        return {"waveform": torch.from_numpy(data), "path": path}


def fixture_config(tmp):
    root = Path(tmp) / "wav"
    names, rng = [], np.random.default_rng(3)
    for s in range(3):
        for u in range(2):
            name = f"id{s}/v/{u:05d}.wav"
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            sf.write(root / name, rng.standard_normal(16000).astype(np.float32) * .1, 16000)
            names.append(name)
    trials = [("1", names[0], names[1]), ("0", names[0], names[2]), ("1", names[2], names[3]),
              ("0", names[1], names[4]), ("1", names[4], names[5]), ("0", names[3], names[5])]
    trial_path = Path(tmp) / "trials.txt"
    trial_path.write_text("".join(" ".join(t) + "\n" for t in trials))
    config = yaml.safe_load((ROOT / "config_psc_vox1_3p11_synth_k5.yaml").read_text())
    config.update(num_spk=8, trial_path=str(trial_path), root=str(root), hubert_cache_dir=str(tmp),
                  save_dir=str(Path(tmp) / "ckpt"), devices=1, batch_size=8, num_workers=0)
    return config


class MixupTests(unittest.TestCase):
    def test_k1_is_bitwise_the_original_mixup(self):
        source = subprocess.check_output(["git", "-C", str(ROOT), "show", "320beb7:helper/mixup_avg.py"], text=True)
        original = types.ModuleType("original_mixup")
        exec(source, original.__dict__)
        torch.manual_seed(0)
        W, x, y = torch.randn(192, 300), torch.randn(50, 192), torch.randint(0, 300, (50,))
        for bank in (None, {}, {int(y[0]): collections.deque([torch.randn(192)], maxlen=4)}):
            new = mixup_data_euc_avg(x, W, y, bank=bank, samples_per_class=1)
            old = original.mixup_data_euc_avg(x, W, y)
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(new, old)))

    def test_k5_gives_every_class_at_least_five_samples_once_bank_is_warm(self):
        torch.manual_seed(1)
        loss = amsoftmax_gan(16, 40, samples_per_class=5)
        for _ in range(200):
            loss(torch.randn(10, 16), torch.randint(0, 40, (10,)), flagSyn=True)
        counts = collections.Counter()
        for _ in range(20):
            _, y, _ = mixup_data_euc_avg(torch.randn(10, 16), loss.W, torch.randint(0, 40, (10,)),
                                         bank=loss.synthetic_bank, samples_per_class=5)
            counts.update(collections.Counter(y.tolist()).values())
        self.assertGreaterEqual(min(counts), 5)

    def test_extra_samples_keep_anchor_gradient_and_class_ids(self):
        torch.manual_seed(2)
        loss = amsoftmax_gan(8, 6, samples_per_class=3)
        labels = torch.tensor([0, 1, 2, 3, 4, 5])
        for _ in range(3):
            loss(torch.randn(6, 8), labels, flagSyn=True)
        x = torch.randn(6, 8, requires_grad=True)
        syn_loss, _, synthetic = loss(x, labels, flagSyn=True)
        self.assertEqual(synthetic.shape[0], 18)
        syn_loss.backward()
        self.assertTrue(torch.isfinite(x.grad).all() and float(x.grad.abs().sum()) > 0)

    def test_bank_updates_only_on_the_flag_syn_call(self):
        loss = amsoftmax_gan(8, 6, samples_per_class=5)
        labels = torch.tensor([0, 1, 2, 3, 4, 5])
        with torch.no_grad():
            loss(torch.randn(6, 8), labels)          # D step
        x = torch.randn(6, 8, requires_grad=True)
        loss(x, labels)                               # first G call
        self.assertEqual(loss.synthetic_bank, {})
        loss(x, labels, flagSyn=True)                 # second G call: one update per step
        self.assertEqual({k: len(v) for k, v in loss.synthetic_bank.items()}, {i: 1 for i in range(6)})
        self.assertFalse(any(v.requires_grad for d in loss.synthetic_bank.values() for v in d))

    def test_runtime_probe_cpu(self):
        self.assertEqual(arm.runtime_probe("cpu")["status"], "PASS")


class ConfigTests(unittest.TestCase):
    def test_only_identity_fields_and_k_differ_from_3p11_control(self):
        config = yaml.safe_load((ROOT / "config_psc_vox1_3p11_synth_k5.yaml").read_text())
        reference = yaml.safe_load((ROOT / "config_psc_vox1_paper_aligned.yaml").read_text())
        arm.validate_config(config, reference)
        self.assertEqual(config["synthetic_samples_per_class"], 5)
        for key, value in (("init_lr", .001), ("batch_size", 200), ("synthetic_samples_per_class", 1),
                           ("lambda_adv_cap", .02)):
            with self.assertRaises(ValueError):
                arm.validate_config(dict(config, **{key: value}), reference)

    def test_launcher(self):
        launcher = (ROOT / "scripts/psc/train_vox1_3p11_synth_k5.slurm").read_text()
        for item in ("--gpus=v100-32:4", "--ntasks-per-node=4", "--time=24:00:00", "--prepare-only",
                     "verify_nccl_allreduce.py", "train_caarma_vox1_3p11_synth_k5.py",
                     "config_psc_vox1_3p11_synth_k5.yaml"):
            self.assertIn(item, launcher)
        self.assertNotIn("--exclude", launcher)
        subprocess.run(["bash", "-n", str(ROOT / "scripts/psc/train_vox1_3p11_synth_k5.slurm")], check=True)


@patch.object(control, "MixupDiscriminator", TinyHubert)
class LifecycleTests(unittest.TestCase):
    def test_initialization_rng_matches_control(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = fixture_config(tmp)
            seed_everything(42)
            control.Task(build_feature(config), build_model(config, "cpu"), build_criterion(config), config,
                         trial_path=config["trial_path"])
            after_control = torch.get_rng_state()
            seed_everything(42)
            arm.build_task(config)
            self.assertTrue(torch.equal(torch.get_rng_state(), after_control))

    def test_fit_splits_at_synthetic_count_and_grows_rows(self):
        records = []
        with tempfile.TemporaryDirectory() as tmp:
            config = fixture_config(tmp)
            seed_everything(42)
            task = arm.build_task(config)
            original = arm.VariableSyntheticGStepMixin._g_step

            def g_step(self, *a, **k):
                calls, bce = [], self.BCE_loss

                class RecordingBCE(nn.BCEWithLogitsLoss):
                    def forward(self, pred, target):
                        calls.append(pred.shape[0])
                        return super().forward(pred, target)

                self.BCE_loss = RecordingBCE()
                try:
                    out = original(self, *a, **k)
                finally:
                    self.BCE_loss = bce
                records.append((calls, int(self.loss.last_synthetic_rows), int(a[2].numel())))
                return out

            with patch.object(arm.VariableSyntheticGStepMixin, "_g_step", g_step):
                paths = sorted({p for row in np.loadtxt(config["trial_path"], str) for p in row[1:]})
                trainer = Trainer(accelerator="cpu", devices=1, max_epochs=2, logger=False,
                                  num_sanity_val_steps=0, enable_progress_bar=False,
                                  enable_checkpointing=False, default_root_dir=config["save_dir"])
                trainer.fit(task, DataLoader(TrainSet(32, 8), batch_size=8, shuffle=True),
                            DataLoader(EvalSet(paths, config["root"]), batch_size=1))
            self.assertEqual(len(records), 8)
            for calls, n, b in records:
                self.assertEqual(calls, [n, b])
            self.assertTrue(any(n > b for _, n, b in records), "bank must add synthetic rows")
            self.assertEqual(records[0][1], records[0][2], "first step has an empty bank")
            self.assertTrue(np.isfinite(float(trainer.callback_metrics["cosine_eer"])))
            path = Path(tmp) / "last.ckpt"
            trainer.save_checkpoint(str(path))
            saved = torch.load(str(path), map_location="cpu", weights_only=False)
            self.assertEqual(saved["method"], arm.METHOD)


class IdentityTests(unittest.TestCase):
    def test_staged_archive_call_path(self):
        commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp) / "stage"
            stage.mkdir()
            archive = subprocess.run(["git", "-C", str(ROOT), "archive", "HEAD"], check=True, capture_output=True)
            subprocess.run(["tar", "-x", "-C", str(stage)], input=archive.stdout, check=True)
            if not (stage / "train_caarma_vox1_3p11_synth_k5.py").exists():
                self.skipTest("entry not committed yet")
            (stage / ".caarma_commit").write_text(commit + "\n")
            env = {**os.environ, "GIT_CEILING_DIRECTORIES": tmp, "PYTHONPATH": str(stage)}
            probe = f"import train_caarma_vox1_3p11_synth_k5 as e; print(e.source_identity({commit!r}))"
            result = subprocess.run([sys.executable, "-c", probe], cwd=stage, env=env,
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr[-2000:])
            self.assertEqual(result.stdout.strip().splitlines()[-1], commit)


if __name__ == "__main__":
    unittest.main()
