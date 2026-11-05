"""CPU evidence for the from-scratch live-placement arms (none / midpoint / placed, option A); not CUDA/DDP proof."""

import collections
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
import yaml
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import ModelCheckpoint

import criterion.live_identity_placement as placement
import train_caarma_vox1_3p11_live_identity as live
import train_paper_aligned as control
from criterion.amsoftmax_mix_gan import amsoftmax_gan
from feature.build_feature import build_feature
from functions.pk_sampler import DistributedPKSampler
from model.model_build import build_model
from tests.test_vox1_3p11_placed_ft import soundfile_load

ROOT = Path(__file__).resolve().parents[1]


def fixture_targets(speakers=10, ranks=4, seed=0):
    rng = np.random.default_rng(seed)
    parents = torch.tensor(np.stack([np.arange(speakers), (np.arange(speakers) + 1) % speakers], 1))
    targets = torch.tensor(np.sort(rng.uniform(0.1, 0.5, (speakers, ranks)), 1)[:, ::-1].copy(), dtype=torch.float32)
    return {"parents": parents, "targets": targets, "off_goal": torch.full((speakers,), 0.3),
            "sep_max": 0.5, "share": 0.95, "reference_loo": torch.linspace(0.4, 0.2, ranks)}


def write_fixture(tmp, arm):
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
    config = yaml.safe_load((ROOT / f"config_psc_vox1_3p11_live_{arm}.yaml").read_text())
    config.update(num_spk=10, dataset=str(manifest), trial_path=str(trial_path), root=str(root),
                  hubert_cache_dir=str(tmp), save_dir=str(Path(tmp) / "run" / "ckpt"), devices=1, num_workers=2,
                  placement_start_epoch=1, warmup_step=3, lr_decay_after_epoch=2)
    return config


def fixture_task(config):
    targets = None if config["live_arm"] == "none" else fixture_targets()
    return live.Task(build_feature(config), build_model(config, "cpu"),
                     amsoftmax_gan(config["embedding_dim"], config["num_spk"]), config, targets)


class ConfigTests(unittest.TestCase):
    def setUp(self):
        self.reference = yaml.safe_load((ROOT / live.REFERENCE_CONFIG).read_text())
        self.configs = {arm: yaml.safe_load((ROOT / f"config_psc_vox1_3p11_live_{arm}.yaml").read_text())
                        for arm in live.ARMS}

    def test_arms_validate_and_keep_the_recipe(self):
        for arm, config in self.configs.items():
            live.validate_config(config, self.reference)
            self.assertEqual((config["epochs"], config["init_lr"], config["warmup_step"], config["lr_decay_after_epoch"],
                              config["seed"], config["batch_size"], config["devices"]), (30, .002, 2000, 16, 42, 50, 4))
            for key, value in (("seed", 7), ("epochs", 10), ("init_lr", .001), ("synthetic_loss_weight", .25),
                               ("placement_start_epoch", 0), ("live_arm", "x"), ("sync_batchnorm", True)):
                with self.assertRaises(ValueError):
                    live.validate_config(dict(config, **{key: value}), self.reference)
        differ = {k for k in self.configs["midpoint"] if self.configs["midpoint"][k] != self.configs["placed"][k]}
        self.assertEqual(differ, {"live_arm", "method", "title"})

    def test_launchers(self):
        for arm in live.ARMS:
            path = ROOT / f"scripts/psc/train_vox1_3p11_live_{arm}.slurm"
            launcher = path.read_text()
            for item in ("--gpus=v100-32:4", "--ntasks-per-node=4", "--time=06:00:00", "--prepare-only",
                         "verify_nccl_allreduce.py", "train_caarma_vox1_3p11_live_identity.py",
                         f"config_psc_vox1_3p11_live_{arm}.yaml", f"vox1-3p11-live-{arm}",
                         f"vox1_3p11_live_{arm}_${{SLURM_JOB_ID:?}}", "--account=cis220031p"):
                self.assertIn(item, launcher)
            self.assertNotIn("--exclude", launcher)
            self.assertNotIn("placed_ft", launcher)
            subprocess.run(["bash", "-n", str(path)], check=True)

    def test_targets_file(self):
        t = live.load_targets()
        self.assertEqual(tuple(t["targets"].shape), (1211, 32))
        self.assertTrue(torch.equal(t["parents"][:, 0], torch.arange(1211)))
        self.assertTrue(bool((t["targets"][:, :-1] >= t["targets"][:, 1:]).all()))
        with np.load(ROOT / "data/placed_identities_20261105/identities_placed.npz") as data:
            self.assertTrue(np.array_equal(data["parents"], t["parents"].numpy()))


class PlacementTests(unittest.TestCase):
    def test_bank_means_reset_and_missing_speaker(self):
        bank = placement.SpeakerCentreBank(3, 4)
        x = torch.tensor([[1., 0, 0, 0], [0, 2, 0, 0], [3, 0, 0, 0], [0, 0, 0, 5]])
        bank.add(x, torch.tensor([0, 0, 1, 2]))
        centres, counts = bank.collect()
        self.assertTrue(torch.allclose(centres[0], F.normalize(torch.tensor([.5, .5, 0, 0]), dim=0)))
        self.assertEqual(counts.tolist(), [2, 1, 1])
        self.assertEqual(float(bank.counts.sum()), 0.0)
        bank.add(x[:1], torch.tensor([0]))
        with self.assertRaises(RuntimeError):
            bank.collect()

    @patch.object(placement, "RANKS", 4)
    def test_midpoint_rule_and_placement_moves_towards_targets(self):
        torch.manual_seed(0)
        centres = F.normalize(torch.randn(10, 192), dim=1)
        t = fixture_targets()
        mid = placement.midpoints(centres, t["parents"])
        self.assertTrue(torch.allclose(mid[3], F.normalize(centres[3] + centres[4], dim=0)))
        placed = placement.place_identities(centres, t["parents"], t["targets"], t["off_goal"], t["sep_max"],
                                            t["share"], steps=300)
        error = lambda z: float(((torch.topk(z @ centres.T, 4, dim=1).values - t["targets"]) ** 2).mean())
        self.assertLess(error(placed), error(mid) / 4)
        self.assertTrue(torch.allclose(placed.norm(dim=1), torch.ones(10), atol=1e-5))
        record = placement.placement_record(placed, centres, t["parents"], t["reference_loo"])
        self.assertEqual(sorted(record["identity_profile"]), [1, 2, 4])


@patch.object(placement, "RANKS", 4)
@patch("functions.dataset.torchaudio.load", soundfile_load)
class LifecycleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.multiprocessing.set_start_method("fork", force=True)

    def _run(self, arm):
        with tempfile.TemporaryDirectory() as tmp:
            config = write_fixture(tmp, arm)
            seed_everything(42)
            task = fixture_task(config)
            counts, lrs, syn_epochs, centres_seen = [], [], set(), []
            if task.identity_loss is not None:
                original = task.identity_loss.forward

                def record(x, label):
                    counts.append(sorted(collections.Counter(label.tolist()).values()))
                    syn_epochs.add(task.current_epoch)
                    centres_seen.append(task.identity_loss.centres.clone())
                    return original(x, label)

                task.identity_loss.forward = record
            original_step = task.training_step

            def step(batch, batch_idx):
                lrs.append((task.global_step, task.current_epoch, task.trainer.optimizers[0].param_groups[0]["lr"]))
                return original_step(batch, batch_idx)

            task.training_step = step
            out = Path(config["save_dir"]).parent
            out.mkdir(parents=True)
            callback = ModelCheckpoint(monitor="cosine_eer", save_top_k=3, mode="min",
                                       filename="{epoch}_{cosine_eer:.2f}", dirpath=config["save_dir"], save_last=True)
            trainer = Trainer(accelerator="cpu", devices=1, max_epochs=3,
                              logger=live.ft.CSVLogger(str(out), name="metrics", version=0), num_sanity_val_steps=0,
                              enable_progress_bar=False, callbacks=[callback], default_root_dir=config["save_dir"],
                              reload_dataloaders_every_n_epochs=1, log_every_n_steps=1)
            trainer.fit(task, datamodule=live.pk.PKDataModule(config))
            self.assertIsInstance(trainer.train_dataloader.sampler, DistributedPKSampler)
            for global_step, epoch, lr in lrs:
                expected = control.optimizer_learning_rate(.002, global_step, 3, epoch, 2, .5)
                self.assertAlmostEqual(lr, expected, places=10)
            self.assertEqual(len(lrs), 6)
            best = live.ft.check_saved(callback.best_model_path)
            self.assertEqual(best["method"], live.method_for(arm))
            saved = torch.load(str(Path(config["save_dir"]) / "last.ckpt"), map_location="cpu", weights_only=False)
            self.assertIn("live_centres", saved["state_dict"])
            header = (out / "metrics" / "version_0" / "metrics.csv").read_text().splitlines()[0]
            for column in ("am_loss", "cosine_eer", "cosine_eer_fp32", "model_learning_rate"):
                self.assertIn(column, header)
            files = sorted(p.name for p in (out / "placement").glob("*.npz")) if (out / "placement").exists() else []
            if arm != "none":
                self.assertEqual(int(saved["state_dict"]["placed_epoch"]), 2)
                self.assertTrue(torch.allclose(saved["state_dict"]["identity_loss.centres"].norm(dim=1),
                                               torch.ones(10), atol=1e-5))
        return counts, syn_epochs, files, centres_seen

    def test_placed_arm(self):
        counts, epochs, files, centres = self._run("placed")
        self.assertEqual(counts, [[5] * 10] * 4)
        self.assertEqual(epochs, {1, 2})  # not in epoch 0
        self.assertEqual(files, ["epoch_01.npz", "epoch_02.npz"])
        self.assertFalse(torch.equal(centres[0], centres[-1]))  # rebuilt each epoch

    def test_midpoint_arm(self):
        counts, epochs, files, _ = self._run("midpoint")
        self.assertEqual((counts, epochs, files), ([[5] * 10] * 4, {1, 2}, ["epoch_01.npz", "epoch_02.npz"]))

    def test_none_arm(self):
        self.assertEqual(self._run("none")[:3], ([], set(), []))


def _ddp_rank(rank, world, port, result):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    bank = placement.SpeakerCentreBank(4, 3)
    bank.add(torch.eye(3)[:2] * (rank + 1), torch.tensor([rank, 2]))
    bank.add(torch.ones(1, 3), torch.tensor([3]))
    centres, counts = bank.collect()
    identities = F.normalize(torch.randn(4, 3), dim=1) if rank == 0 else torch.empty(4, 3)
    dist.broadcast(identities, 0)
    gathered = [torch.zeros(4, 3) for _ in range(world)]
    dist.all_gather(gathered, identities)
    if rank == 0:
        result.put((counts.tolist(), centres[2].tolist(), all(torch.equal(gathered[0], g) for g in gathered)))
    dist.destroy_process_group()


class DistributedTests(unittest.TestCase):
    def test_two_rank_bank_all_reduce_and_identity_broadcast(self):
        context = mp.get_context("spawn")
        result = context.Queue()
        port = 29500 + os.getpid() % 1000
        procs = [context.Process(target=_ddp_rank, args=(r, 2, port, result)) for r in range(2)]
        for p in procs:
            p.start()
        for p in procs:
            p.join(120)
        self.assertTrue(all(p.exitcode == 0 for p in procs))
        counts, centre2, same = result.get(timeout=5)
        self.assertEqual(counts, [1.0, 1.0, 2.0, 2.0])
        self.assertTrue(np.allclose(centre2, [0, 1, 0]))  # speaker 2 got e_1 from both ranks
        self.assertTrue(same)


class SourceIdentityTests(unittest.TestCase):
    def test_staged_archive_call_path(self):
        commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp) / "stage"
            stage.mkdir()
            archive = subprocess.run(["git", "-C", str(ROOT), "archive", "HEAD"], check=True, capture_output=True)
            subprocess.run(["tar", "-x", "-C", str(stage)], input=archive.stdout, check=True)
            if not (stage / "train_caarma_vox1_3p11_live_identity.py").exists():
                self.skipTest("entry not committed yet")
            (stage / ".caarma_commit").write_text(commit + "\n")
            env = {**os.environ, "GIT_CEILING_DIRECTORIES": tmp, "PYTHONPATH": str(stage)}
            probe = (f"import train_caarma_vox1_3p11_live_identity as e; print(e.pk.source_identity({commit!r})); "
                     "print(tuple(e.load_targets()['targets'].shape))")
            result = subprocess.run([sys.executable, "-c", probe], cwd=stage, env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr[-2000:])
            self.assertEqual(result.stdout.strip().splitlines()[-2], commit)


if __name__ == "__main__":
    unittest.main()
