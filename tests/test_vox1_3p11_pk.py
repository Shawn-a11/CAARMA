"""CPU evidence for the Vox1 3.11 P x K sampler arms (A1 all, A0 first_per_speaker); not CUDA/DDP proof."""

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

import train_caarma_vox1_3p11_pk as arm
import train_paper_aligned as control
from criterion.amsoftmax_mix_gan import amsoftmax_gan
from criterion.build_criterion import build_criterion
from feature.build_feature import build_feature
from functions.pk_sampler import DistributedPKSampler, pk_batches
from helper.mixup_avg import mixup_data_euc_avg
from model.model_build import build_model

ROOT = Path(__file__).resolve().parents[1]
REAL_MANIFEST = Path(os.environ.get("CAARMA_LOCAL_VOX1_MANIFEST", "/nonexistent"))


class TinyHubert(nn.Module):
    """Stand-in for MixupDiscriminator (no HuBERT download)."""

    def __init__(self, **kwargs):
        super().__init__()
        self.freeze_hubert = False
        self.proj = nn.Linear(192, 1)

    def forward(self, x):
        return self.proj(x)


def pk_labels(speakers=10, per=5):
    return torch.arange(speakers).repeat_interleave(per)


class MixupTests(unittest.TestCase):
    def test_all_policy_is_bitwise_the_original_mixup(self):
        source = subprocess.check_output(["git", "-C", str(ROOT), "show", "320beb7:helper/mixup_avg.py"], text=True)
        original = types.ModuleType("original_mixup")
        exec(source, original.__dict__)
        torch.manual_seed(0)
        W = torch.randn(192, 300)
        for y in (torch.randint(0, 300, (50,)), pk_labels()[torch.randperm(50)]):
            x = torch.randn(50, 192)
            new = mixup_data_euc_avg(x, W, y, anchor_policy="all")
            old = original.mixup_data_euc_avg(x, W, y)
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(new, old)))

    def test_pk_batch_all_gives_five_samples_first_gives_one(self):
        torch.manual_seed(1)
        W, y = torch.randn(16, 30), pk_labels()[torch.randperm(50)]
        x = torch.randn(50, 16, requires_grad=True)
        x_all, y_all, w_all = mixup_data_euc_avg(x, W, y, anchor_policy="all")
        x_first, y_first, w_first = mixup_data_euc_avg(x, W, y, anchor_policy="first_per_speaker")
        self.assertEqual(x_all.shape[0], 50)
        self.assertEqual(set(collections.Counter(y_all.tolist()).values()), {5})
        self.assertEqual(x_first.shape[0], 10)
        self.assertEqual(set(collections.Counter(y_first.tolist()).values()), {1})
        self.assertTrue(torch.equal(w_all, w_first))  # same synthetic classes and prototypes
        first_rows = [y.tolist().index(s) for s in y.tolist() if True]
        keep = sorted(set(first_rows))
        self.assertTrue(torch.equal(x_first, x_all[keep]))
        x_first.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all() and float(x.grad.abs().sum()) > 0)

    def test_unknown_policy_raises(self):
        with self.assertRaises(ValueError):
            mixup_data_euc_avg(torch.randn(10, 4), torch.randn(4, 5), pk_labels(5, 2), anchor_policy="x")

    def test_criterion_reports_rows_and_classes(self):
        for policy, per_class in arm.ARMS.items():
            loss = amsoftmax_gan(8, 30, synthetic_anchor_policy=policy)
            loss(torch.randn(50, 8), pk_labels(), flagSyn=True)
            self.assertEqual(loss.last_synthetic_rows / loss.last_synthetic_classes, per_class)

    def test_runtime_probe_cpu(self):
        for policy in arm.ARMS:
            self.assertEqual(arm.runtime_probe(policy, "cpu")["status"], "PASS")


class SamplerTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.labels = np.repeat(np.arange(40), rng.integers(5, 40, 40))
        rng.shuffle(self.labels)

    def test_batches_are_p_by_k_disjoint_and_equal_per_rank(self):
        samplers = [DistributedPKSampler(self.labels, 10, 5, num_replicas=4, rank=r, seed=42) for r in range(4)]
        per_rank = [s.rank_batches() for s in samplers]
        self.assertEqual(len({len(b) for b in per_rank}), 1)
        flat = [i for batches in per_rank for batch in batches for i in batch]
        self.assertEqual(len(flat), len(set(flat)))
        for batches in per_rank:
            for batch in batches:
                counts = collections.Counter(self.labels[batch])
                self.assertEqual(len(counts), 10)
                self.assertEqual(set(counts.values()), {5})
        self.assertEqual(list(samplers[0]), [i for batch in per_rank[0] for i in batch])
        self.assertEqual(len(samplers[0]), len(per_rank[0]) * 50)

    def test_set_epoch_reshuffles_and_is_deterministic(self):
        a, b = (DistributedPKSampler(self.labels, 10, 5, 4, 0, 42) for _ in range(2))
        self.assertEqual(list(a), list(b))
        b.set_epoch(1)
        self.assertNotEqual(list(a), list(b))
        self.assertEqual(pk_batches(self.labels, 10, 5, 43), pk_batches(self.labels, 10, 5, 43))

    def test_lightning_keeps_the_sampler(self):
        self.assertTrue(isinstance(DistributedPKSampler(self.labels, 10, 5), torch.utils.data.DistributedSampler))

    @unittest.skipUnless(REAL_MANIFEST.is_file(), "set CAARMA_LOCAL_VOX1_MANIFEST to the real vox1_train.csv")
    def test_real_vox1_manifest(self):
        import pandas as pd
        labels = pd.read_csv(REAL_MANIFEST)["utt_spk_int_labels"].values
        per_rank = [len(DistributedPKSampler(labels, 10, 5, 4, r, 42).rank_batches()) for r in range(4)]
        self.assertEqual(per_rank, [731] * 4)


def write_fixture(tmp, policy):
    root = Path(tmp) / "wav"
    rows, rng = [], np.random.default_rng(3)
    for s in range(10):
        for u in range(10):
            name = f"id{s:02d}/v/{u:05d}.wav"
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            sf.write(root / name, rng.standard_normal(52000).astype(np.float32) * .1, 16000)
            rows.append((str(root / name), s))
    manifest = Path(tmp) / "train.csv"
    manifest.write_text("utt_paths,utt_spk_int_labels\n" + "".join(f"{p},{s}\n" for p, s in rows))
    names = [f"id{s:02d}/v/{u:05d}.wav" for s in range(3) for u in range(2)]
    trials = [("1", names[0], names[1]), ("0", names[0], names[2]), ("1", names[2], names[3]),
              ("0", names[1], names[4]), ("1", names[4], names[5]), ("0", names[3], names[5])]
    trial_path = Path(tmp) / "trials.txt"
    trial_path.write_text("".join(" ".join(t) + "\n" for t in trials))
    tag = "all" if policy == "all" else "first"
    config = yaml.safe_load((ROOT / f"config_psc_vox1_3p11_pk10x5_{tag}.yaml").read_text())
    config.update(num_spk=10, dataset=str(manifest), trial_path=str(trial_path), root=str(root),
                  hubert_cache_dir=str(tmp), save_dir=str(Path(tmp) / "run" / "ckpt"), devices=1,
                  num_workers=0)
    return config


class ConfigTests(unittest.TestCase):
    def test_only_identity_sampler_and_policy_differ_from_3p11_control(self):
        reference = yaml.safe_load((ROOT / "config_psc_vox1_paper_aligned.yaml").read_text())
        for tag, policy in (("all", "all"), ("first", "first_per_speaker")):
            config = yaml.safe_load((ROOT / f"config_psc_vox1_3p11_pk10x5_{tag}.yaml").read_text())
            arm.validate_config(config, reference)
            self.assertEqual(config["synthetic_anchor_policy"], policy)
            for key, value in (("init_lr", .001), ("batch_size", 200), ("pk_speakers_per_batch", 5),
                               ("pk_utterances_per_speaker", 10), ("synthetic_anchor_policy", "x"),
                               ("lambda_adv_cap", .02), ("sampler", "random")):
                with self.assertRaises(ValueError):
                    arm.validate_config(dict(config, **{key: value}), reference)

    def test_launchers(self):
        for tag in ("all", "first"):
            path = ROOT / f"scripts/psc/train_vox1_3p11_pk10x5_{tag}.slurm"
            launcher = path.read_text()
            for item in ("--gpus=v100-32:4", "--ntasks-per-node=4", "--time=14:00:00", "--prepare-only",
                         "verify_nccl_allreduce.py", "train_caarma_vox1_3p11_pk.py",
                         f"config_psc_vox1_3p11_pk10x5_{tag}.yaml", f"vox1-3p11-pk10x5-{tag}"):
                self.assertIn(item, launcher)
            self.assertNotIn("--exclude", launcher)
            subprocess.run(["bash", "-n", str(path)], check=True)


def soundfile_load(path):
    """Local shim: this Mac's torchaudio needs torchcodec; PSC torchaudio 2.1.2 decodes WAV itself."""
    data, rate = sf.read(path, dtype="float32")
    return torch.from_numpy(data).unsqueeze(0), rate


@patch.object(control, "MixupDiscriminator", TinyHubert)
@patch("functions.dataset.torchaudio.load", soundfile_load)
class LifecycleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # The control validation loader always uses 10 workers; on macOS they are spawned and
        # would not inherit the decode shim, so fork them (test-only; PSC Linux forks by default).
        torch.multiprocessing.set_start_method("fork", force=True)

    def test_initialization_rng_matches_control(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = write_fixture(tmp, "all")
            seed_everything(42)
            control.Task(build_feature(config), build_model(config, "cpu"), build_criterion(config), config,
                         trial_path=config["trial_path"])
            after_control = torch.get_rng_state()
            seed_everything(42)
            arm.build_task(config)
            self.assertTrue(torch.equal(torch.get_rng_state(), after_control))

    def _fit(self, policy):
        records = []
        with tempfile.TemporaryDirectory() as tmp:
            config = write_fixture(tmp, policy)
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
                label = a[2]
                records.append((calls, int(self.loss.last_synthetic_rows), int(self.loss.last_synthetic_classes),
                                sorted(collections.Counter(label.tolist()).values())))
                return out

            out = Path(config["save_dir"]).parent
            out.mkdir(parents=True)
            with patch.object(arm.VariableSyntheticGStepMixin, "_g_step", g_step):
                trainer = Trainer(accelerator="cpu", devices=1, max_epochs=2,
                                  logger=arm.CSVLogger(str(out), name="metrics", version=0),
                                  num_sanity_val_steps=0, enable_progress_bar=False, enable_checkpointing=False,
                                  default_root_dir=config["save_dir"], reload_dataloaders_every_n_epochs=1,
                                  log_every_n_steps=1)
                trainer.fit(task, datamodule=arm.PKDataModule(config))
            self.assertTrue(isinstance(trainer.train_dataloader.sampler, DistributedPKSampler))
            self.assertTrue(np.isfinite(float(trainer.callback_metrics["cosine_eer"])))
            path = Path(tmp) / "last.ckpt"
            trainer.save_checkpoint(str(path))
            saved = torch.load(str(path), map_location="cpu", weights_only=False)
            self.assertEqual(saved["method"], arm.method_for(policy))
            metrics = (out / "metrics" / "version_0" / "metrics.csv").read_text().splitlines()[0]
            self.assertIn("lambda_adv", metrics)
            self.assertIn("model_learning_rate", metrics)
        return records

    def test_all_arm_fit(self):
        records = self._fit("all")
        self.assertEqual(len(records), 4)  # 10 speakers x 10 utterances -> 2 batches/epoch
        for calls, rows, classes, counts in records:
            self.assertEqual(counts, [5] * 10)
            self.assertEqual((rows, rows // classes), (50, 5))
            self.assertEqual(calls, [50, 50])

    def test_first_arm_fit(self):
        records = self._fit("first_per_speaker")
        self.assertEqual(len(records), 4)
        for calls, rows, classes, counts in records:
            self.assertEqual(counts, [5] * 10)
            self.assertEqual((rows, rows // classes), (10, 1))
            self.assertEqual(calls, [10, 50])  # split at the synthetic count


class IdentityTests(unittest.TestCase):
    def test_staged_archive_call_path(self):
        commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp) / "stage"
            stage.mkdir()
            archive = subprocess.run(["git", "-C", str(ROOT), "archive", "HEAD"], check=True, capture_output=True)
            subprocess.run(["tar", "-x", "-C", str(stage)], input=archive.stdout, check=True)
            if not (stage / "train_caarma_vox1_3p11_pk.py").exists():
                self.skipTest("entry not committed yet")
            (stage / ".caarma_commit").write_text(commit + "\n")
            env = {**os.environ, "GIT_CEILING_DIRECTORIES": tmp, "PYTHONPATH": str(stage)}
            probe = f"import train_caarma_vox1_3p11_pk as e; print(e.source_identity({commit!r}))"
            result = subprocess.run([sys.executable, "-c", probe], cwd=stage, env=env,
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr[-2000:])
            self.assertEqual(result.stdout.strip().splitlines()[-1], commit)


if __name__ == "__main__":
    unittest.main()
