"""CPU evidence for continued training from the 3.11 checkpoint (arms none / midpoint / placed / placed_shaped); not CUDA/DDP proof."""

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
from torch import nn
import yaml
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import ModelCheckpoint

import train_caarma_vox1_3p11_placed_ft as ft
import train_paper_aligned as control
from criterion.amsoftmax_mix_gan import amsoftmax_gan
from criterion.build_criterion import build_criterion
from criterion.fixed_identity_loss import FixedIdentityLoss
from criterion.shaped_identity_loss import ShapedIdentityLoss
from feature.build_feature import build_feature
from functions.dataset import Train_Dataset
from functions.pk_sampler import DistributedPKSampler
from model.model_build import build_model

ROOT = Path(__file__).resolve().parents[1]
LOCAL_CHECKPOINT = Path(os.environ.get(
    "CAARMA_LOCAL_3P05_CHECKPOINT",
    "/Users/shawn/CAARMA/artifacts/position_abc/source_49111585/epoch=19_cosine_eer=3.05.ckpt"))
LOCAL_WAVS = Path(os.environ.get("CAARMA_LOCAL_VOX1_WAVS",
                                 "/Users/shawn/CAARMA/artifacts/position_abc/source_49111585/audio_probe"))


class TinyHubert(nn.Module):
    """Stand-in for MixupDiscriminator (no HuBERT download)."""

    def __init__(self, **kwargs):
        super().__init__()
        self.freeze_hubert = False
        self.proj = nn.Linear(192, 1)

    def forward(self, x):
        return self.proj(x)


def soundfile_load(path):
    """Local shim: this Mac's torchaudio needs torchcodec; PSC torchaudio 2.1.2 decodes WAV itself."""
    data, rate = sf.read(path, dtype="float32")
    return torch.from_numpy(data).unsqueeze(0), rate


def small_identities(speakers=10, dim=192, seed=0):
    rng = np.random.default_rng(seed)
    unit = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)
    centres = unit(rng.standard_normal((speakers, dim)))
    identities = unit(rng.standard_normal((speakers, dim)))
    return identities.astype(np.float32), (identities - centres).astype(np.float32), centres.astype(np.float32)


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
    config = yaml.safe_load((ROOT / f"config_psc_vox1_3p11_ft_{arm}.yaml").read_text())
    config.update(num_spk=10, dataset=str(manifest), trial_path=str(trial_path), root=str(root),
                  hubert_cache_dir=str(tmp), save_dir=str(Path(tmp) / "run" / "ckpt"), devices=1, num_workers=2)
    return config


def fixture_task(config):
    identity = None
    if config["ft_arm"] == "placed_shaped":
        centres, _, speaker = small_identities(int(config["num_spk"]))
        identity = ShapedIdentityLoss(centres, speaker, np.zeros(192, np.float32), **ft.SHAPED)
    elif config["ft_arm"] != "none":
        centres, offsets, _ = small_identities(int(config["num_spk"]))
        identity = FixedIdentityLoss(centres, offsets)
    return ft.Task(build_feature(config), build_model(config, "cpu"),
                   amsoftmax_gan(config["embedding_dim"], config["num_spk"]), identity, config)


@patch.object(control, "MixupDiscriminator", TinyHubert)
def write_source_checkpoint(config, path):
    """A 3.11-shaped Lightning checkpoint: control Task weights plus both AdamW states after one step."""
    seed_everything(7)
    source = control.Task(build_feature(config), build_model(config, "cpu"), build_criterion(config), config,
                          trial_path=config["trial_path"])
    main, d = source.configure_optimizers()
    labels = torch.arange(10).repeat_interleave(2)
    loss, _, _ = source.loss(source(torch.randn(20, 48000) * .1), labels)
    loss.backward()
    main.step()
    torch.save({"state_dict": source.state_dict(), "optimizer_states": [main.state_dict(), d.state_dict()],
                "epoch": ft.INIT_EPOCH, "global_step": ft.INIT_STEP}, str(path))
    return source


class LossTests(unittest.TestCase):
    def test_parent_centre_maps_to_its_identity(self):
        centres, offsets, speaker = small_identities()
        loss = FixedIdentityLoss(centres, offsets)
        samples = loss.samples(torch.tensor(speaker) * 3.0, torch.arange(10))
        self.assertTrue(torch.allclose(samples, torch.tensor(centres), atol=1e-5))

    def test_margin_softmax_over_all_identities_with_gradient(self):
        centres, offsets, _ = small_identities()
        loss = FixedIdentityLoss(centres, offsets, margin=0.2, scale=30)
        x = torch.randn(50, 192, requires_grad=True)
        label = torch.arange(10).repeat_interleave(5)
        value, samples = loss(x, label)
        costh = samples @ torch.tensor(centres).T
        logits = 30 * (costh - 0.2 * nn.functional.one_hot(label, 10))
        self.assertAlmostEqual(float(value), float(nn.functional.cross_entropy(logits, label)), places=5)
        value.backward()
        self.assertTrue(torch.isfinite(x.grad).all() and float(x.grad.abs().sum()) > 0)
        self.assertEqual(collections.Counter(label.tolist()), {s: 5 for s in range(10)})

    def test_bf16_autocast_stays_float32(self):
        centres, offsets, _ = small_identities()
        loss = FixedIdentityLoss(centres, offsets)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            value, samples = loss(torch.randn(10, 192).bfloat16(), torch.arange(10))
        self.assertEqual((value.dtype, samples.dtype), (torch.float32, torch.float32))

    def test_rejects_bad_identities(self):
        centres, offsets, _ = small_identities()
        with self.assertRaises(ValueError):
            FixedIdentityLoss(centres * 2, offsets)
        with self.assertRaises(ValueError):
            FixedIdentityLoss(centres, offsets[:5])


class IdentityFileTests(unittest.TestCase):
    def test_files_hashes_and_geometry(self):
        loaded = {}
        for arm in ("midpoint", "placed"):  # placed_shaped: tests/test_shaped_identity_loss.py
            path, digest = ft.IDENTITY_FILES[arm]
            self.assertEqual(ft.pk.sha256(ROOT / path), digest)
            with np.load(ROOT / path) as data:
                loaded[arm] = {k: data[k] for k in data.files}
            loss = FixedIdentityLoss.from_file(ROOT / path)
            self.assertEqual(tuple(loss.centres.shape), (1211, 192))
        mid, placed = loaded["midpoint"], loaded["placed"]
        self.assertTrue(np.array_equal(mid["parents"], placed["parents"]))
        self.assertTrue(np.array_equal(mid["raw_speaker_centres"], placed["raw_speaker_centres"]))
        c = mid["raw_speaker_centres"]
        a, b = mid["parents"].T
        nearer = lambda z: np.median(np.maximum((z * c[a]).sum(1), (z * c[b]).sum(1)))
        self.assertGreater(nearer(mid["centres"]), 0.78)
        self.assertLess(nearer(placed["centres"]), 0.52)
        for data in (mid, placed):
            self.assertTrue(np.allclose(data["centres"], c + data["offsets"], atol=1e-6))


class ConfigTests(unittest.TestCase):
    def setUp(self):
        self.reference = yaml.safe_load((ROOT / ft.REFERENCE_CONFIG).read_text())

    def test_arms_validate_and_differ_only_where_allowed(self):
        configs = {arm: yaml.safe_load((ROOT / f"config_psc_vox1_3p11_ft_{arm}.yaml").read_text()) for arm in ft.ARMS}
        for arm, config in configs.items():
            ft.validate_config(config, self.reference)
            for key, value in (("seed", 7), ("batch_size", 100), ("devices", 2), ("am_margin", .3),
                               ("synthetic_loss_weight", .25), ("epochs", 30), ("init_lr", .002),
                               ("identity_file", "x.npz"), ("ft_arm", "other"), ("sync_batchnorm", True)):
                with self.assertRaises(ValueError):
                    ft.validate_config(dict(config, **{key: value}), self.reference)
        differ = {k for k in configs["midpoint"] if configs["midpoint"][k] != configs["placed"][k]}
        self.assertEqual(differ, {"ft_arm", "identity_file", "method", "title"})
        shaped, placed = configs["placed_shaped"], configs["placed"]
        differ = {k for k in set(shaped) | set(placed) if shaped.get(k) != placed.get(k)}
        self.assertEqual(differ, {"ft_arm", "identity_file", "method", "title", "cluster_generator"})
        for value in ({"gamma": 1.0, "sigma": 0.05, "beta": 0.25}, None):
            with self.assertRaises(ValueError):
                ft.validate_config(dict(shaped, cluster_generator=value), self.reference)
        with self.assertRaises(ValueError):
            ft.validate_config(dict(placed, cluster_generator=dict(ft.SHAPED)), self.reference)

    def test_launchers(self):
        for arm in ft.ARMS:
            path = ROOT / f"scripts/psc/train_vox1_3p11_ft_{arm}.slurm"
            launcher = path.read_text()
            for item in ("--gpus=v100-32:4", "--ntasks-per-node=4", "--time=03:00:00", "--prepare-only",
                         "verify_nccl_allreduce.py", "train_caarma_vox1_3p11_placed_ft.py",
                         f"config_psc_vox1_3p11_ft_{arm}.yaml", f"vox1-3p11-ft-{arm}",
                         f"vox1_3p11_ft_{arm}_${{SLURM_JOB_ID:?}}", "--account=cis220031p", "GPU-shared"):
                self.assertIn(item, launcher)
            self.assertNotIn("--exclude", launcher)
            self.assertNotIn("HubertModel", launcher)
            subprocess.run(["bash", "-n", str(path)], check=True)

    def test_fp32_check_counts_fp16_overflow_and_scores_in_float64(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = write_fixture(tmp, "none")
            task = fixture_task(config)
        root = config["root"]
        paths = sorted({p for t in task.trials for p in t[1:]})
        mapping = {os.path.normpath(os.path.join(root, p)): i for i, p in enumerate(paths)}
        rng = np.random.default_rng(0)
        base = rng.standard_normal((len(paths), 192))
        small = task.fp32_check(base.astype(np.float16), mapping)
        large = task.fp32_check((base * 400).astype(np.float16), mapping)
        self.assertEqual((small["fp16_norm_overflow"], large["fp16_norm_overflow"]), (0, len(paths)))
        self.assertAlmostEqual(small["cosine_eer_fp32"], large["cosine_eer_fp32"], places=6)
        self.assertTrue(np.isfinite(large["cosine_eer_fp32"]))

    def test_initial_validation_gate(self):
        self.assertEqual(ft.check_initial_eer([{"cosine_eer": 3.10}])["status"], "PASS")
        with self.assertRaises(RuntimeError):
            ft.check_initial_eer([{"cosine_eer": 3.30}])


@patch("functions.dataset.torchaudio.load", soundfile_load)
class LifecycleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Workers must inherit the decode shim on macOS (test-only; PSC Linux forks by default).
        torch.multiprocessing.set_start_method("fork", force=True)

    def _run(self, arm):
        with tempfile.TemporaryDirectory() as tmp:
            config = write_fixture(tmp, arm)
            source = write_source_checkpoint(config, Path(tmp) / "source.ckpt")
            seed_everything(42)
            task = fixture_task(config)
            init = ft.slim_init(Path(tmp) / "source.ckpt", task)
            torch.save(init, str(Path(tmp) / ft.INIT_NAME))
            ft.apply_init(task, torch.load(str(Path(tmp) / ft.INIT_NAME), map_location="cpu", weights_only=False))
            for key, value in source.state_dict().items():
                if key.startswith(("features.", "model.", "loss.W")):
                    self.assertTrue(torch.equal(task.state_dict()[key], value), key)
            counts, starts = [], []
            if task.identity_loss is not None:
                original = task.identity_loss.forward

                def record(x, label):
                    counts.append(sorted(collections.Counter(label.tolist()).values()))
                    return original(x, label)

                task.identity_loss.forward = record
            original_load = task.load_optimizer_state
            task.load_optimizer_state = lambda opt: starts.append(original_load(opt)) or starts[-1]
            out = Path(config["save_dir"]).parent
            out.mkdir(parents=True)
            callback = ModelCheckpoint(monitor="cosine_eer", save_top_k=3, mode="min",
                                       filename="{epoch}_{cosine_eer:.2f}", dirpath=config["save_dir"], save_last=True)
            trainer = Trainer(accelerator="cpu", devices=1, max_epochs=2,
                              logger=ft.CSVLogger(str(out), name="metrics", version=0), num_sanity_val_steps=0,
                              enable_progress_bar=False, callbacks=[callback], default_root_dir=config["save_dir"],
                              reload_dataloaders_every_n_epochs=1, log_every_n_steps=1)
            module = ft.pk.PKDataModule(config)
            initial = trainer.validate(task, datamodule=module)
            self.assertTrue(np.isfinite(initial[0]["cosine_eer"]))
            trainer.fit(task, datamodule=module)
            self.assertIsInstance(trainer.train_dataloader.sampler, DistributedPKSampler)
            optimizer = trainer.optimizers[0]
            self.assertEqual(optimizer.param_groups[0]["lr"], ft.LEARNING_RATE)
            self.assertEqual(starts[0]["step"], 1.0)  # restored from the source AdamW state
            self.assertEqual(float(next(iter(optimizer.state.values()))["step"]), 1.0 + 4)  # 2 epochs x 2 batches
            best, last = ft.check_saved(callback.best_model_path), ft.check_saved(Path(config["save_dir"]) / "last.ckpt")
            self.assertEqual(best["method"], ft.method_for(arm))
            self.assertEqual(last["epoch"], 1)
            header = (out / "metrics" / "version_0" / "metrics.csv").read_text().splitlines()[0]
            for column in ("am_loss", "cosine_eer", "cosine_eer_fp32", "fp16_norm_overflow"):
                self.assertIn(column, header)
            self.assertEqual(initial[0]["fp16_norm_overflow"], 0.0)
            self.assertEqual("syn_loss" in header, arm != "none")
        return counts

    def test_placed_arm(self):
        counts = self._run("placed")
        self.assertEqual(counts, [[5] * 10] * 4)

    def test_placed_shaped_arm(self):
        self.assertEqual(self._run("placed_shaped"), [[5] * 10] * 4)

    def test_midpoint_arm(self):
        self.assertEqual(self._run("midpoint"), [[5] * 10] * 4)

    def test_none_arm(self):
        self.assertEqual(self._run("none"), [])

    def test_optimizer_layout_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = write_fixture(tmp, "none")
            write_source_checkpoint(config, Path(tmp) / "source.ckpt")
            task = fixture_task(config)
            init = ft.slim_init(Path(tmp) / "source.ckpt", task)
            init["optimizer"]["param_groups"][0]["params"] = init["optimizer"]["param_groups"][0]["params"][:-1]
            ft.apply_init(task, init)
            with self.assertRaises(RuntimeError):
                task.load_optimizer_state(task.configure_optimizers())

    def test_wrong_epoch_checkpoint_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = write_fixture(tmp, "none")
            write_source_checkpoint(config, Path(tmp) / "source.ckpt")
            state = torch.load(str(Path(tmp) / "source.ckpt"), weights_only=False)
            state["epoch"] = 29
            torch.save(state, str(Path(tmp) / "source.ckpt"))
            with self.assertRaises(RuntimeError):
                ft.slim_init(Path(tmp) / "source.ckpt", fixture_task(config))

    @unittest.skipUnless(LOCAL_CHECKPOINT.is_file(), "local 3.05 checkpoint not present")
    def test_real_checkpoint_encoder_matches_architecture(self):
        with tempfile.TemporaryDirectory() as tmp:
            task = fixture_task(write_fixture(tmp, "none"))
        state = torch.load(str(LOCAL_CHECKPOINT), map_location="cpu", weights_only=False)["state_dict"]
        weights = {k[len("model."):]: v for k, v in state.items() if k.startswith("model.")}
        task.model.load_state_dict(weights, strict=True)

    @unittest.skipUnless(LOCAL_WAVS.is_dir(), "local Vox1 WAVs not present")
    def test_real_vox1_wavs_through_training_loader_with_workers(self):
        wavs = sorted(LOCAL_WAVS.rglob("*.wav"))
        self.assertGreaterEqual(len(wavs), 2)
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "m.csv"
            manifest.write_text("utt_paths,utt_spk_int_labels\n" + "".join(f"{p},{i}\n" for i, p in enumerate(wavs)))
            loader = torch.utils.data.DataLoader(Train_Dataset(str(manifest), 3, do_augmentation=False),
                                                 batch_size=len(wavs), num_workers=2)
            batch = next(iter(loader))
        self.assertEqual(tuple(batch["waveform"].shape), (len(wavs), 48000))
        self.assertTrue(torch.isfinite(batch["waveform"]).all() and float(batch["waveform"].abs().max()) > 0)
        # Train_Dataset shuffles rows; each path must keep its own label.
        self.assertEqual(dict(zip(batch["path"], batch["mapped_id"].tolist())),
                         {str(p): i for i, p in enumerate(wavs)})


def _ddp_rank(rank, world, port, result):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    torch.manual_seed(0)
    centres, offsets, _ = small_identities()

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(16, 192)
            self.real = amsoftmax_gan(192, 10)
            self.identity = FixedIdentityLoss(centres, offsets)

        def forward(self, x, label):
            emb = self.proj(x)
            return self.real(emb, label)[0] + ft.SYNTHETIC_WEIGHT * self.identity(emb, label)[0]

    model = nn.parallel.DistributedDataParallel(Head(), find_unused_parameters=True)
    torch.manual_seed(rank + 1)
    model(torch.randn(20, 16), torch.arange(10).repeat_interleave(2)).backward()
    grads = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
    gathered = [torch.zeros_like(grads) for _ in range(world)]
    dist.all_gather(gathered, grads)
    centres_t = model.module.identity.centres
    all_centres = [torch.zeros_like(centres_t) for _ in range(world)]
    dist.all_gather(all_centres, centres_t)
    if rank == 0:
        result.put((all(torch.allclose(gathered[0], g) for g in gathered),
                    all(torch.equal(all_centres[0], c) for c in all_centres)))
    dist.destroy_process_group()


class DistributedTests(unittest.TestCase):
    def test_two_rank_gloo_gradients_and_identity_buffers_agree(self):
        context = mp.get_context("spawn")
        result = context.Queue()
        port = 29000 + os.getpid() % 1000
        procs = [context.Process(target=_ddp_rank, args=(r, 2, port, result)) for r in range(2)]
        for p in procs:
            p.start()
        for p in procs:
            p.join(120)
        self.assertTrue(all(p.exitcode == 0 for p in procs))
        self.assertEqual(result.get(timeout=5), (True, True))


class SourceIdentityTests(unittest.TestCase):
    def test_staged_archive_call_path(self):
        commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp) / "stage"
            stage.mkdir()
            archive = subprocess.run(["git", "-C", str(ROOT), "archive", "HEAD"], check=True, capture_output=True)
            subprocess.run(["tar", "-x", "-C", str(stage)], input=archive.stdout, check=True)
            if not (stage / "train_caarma_vox1_3p11_placed_ft.py").exists():
                self.skipTest("entry not committed yet")
            (stage / ".caarma_commit").write_text(commit + "\n")
            env = {**os.environ, "GIT_CEILING_DIRECTORIES": tmp, "PYTHONPATH": str(stage)}
            probe = (f"import train_caarma_vox1_3p11_placed_ft as e; print(e.pk.source_identity({commit!r})); "
                     "print(type(e.identity_loss_for({'ft_arm': 'placed_shaped', 'num_spk': 1211})).__name__); "
                     "print(e.identity_loss_for({'ft_arm': 'placed', 'num_spk': 1211}).centres.shape)")
            result = subprocess.run([sys.executable, "-c", probe], cwd=stage, env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr[-2000:])
            self.assertEqual(result.stdout.strip().splitlines()[-3:-1], [commit, "ShapedIdentityLoss"])


if __name__ == "__main__":
    unittest.main()
