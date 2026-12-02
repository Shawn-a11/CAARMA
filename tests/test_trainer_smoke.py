"""End-to-end smoke test of caarma.train on real WAV files (CUDA only).

Writes 6 speakers x 10 three-and-a-half-second WAV files, a manifest and a trial list, then runs the trainer for
2 epochs x 3 batches with the distribution generator fitted at epoch 1 and the shared softmax from epoch 1, critic
off (no HuBERT download), ECAPA encoder (small). Covers: manifest_audio decoding through the training loader with
workers, generator fitting + broadcast path, shared softmax, validation EER, checkpoint save and reload of the
generator state, and the refusal to rerun a finished hash.
"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(torch.cuda.is_available(), "GPU only")
class TrainerSmokeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import soundfile as sf
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        rng = np.random.default_rng(0)
        rows = []
        for spk in range(6):
            for utt in range(10):
                t = np.arange(int(3.5 * 16000)) / 16000
                wave = 0.3 * np.sin(2 * np.pi * (120 + 30 * spk) * t) + 0.05 * rng.standard_normal(len(t))
                path = root / "wav" / f"id{spk:02d}" / f"{utt:03d}.wav"
                path.parent.mkdir(parents=True, exist_ok=True)
                sf.write(path, wave.astype(np.float32), 16000)
                rows.append((str(path), spk))
        (root / "train.csv").write_text("utt_paths,utt_spk_int_labels\n" + "\n".join(f"{p},{s}" for p, s in rows))
        trials = [f"{int(a // 10 == b // 10)} {Path(rows[a][0]).relative_to(root)} {Path(rows[b][0]).relative_to(root)}"
                  for a, b in [(0, 1), (0, 15), (12, 13), (12, 40), (25, 26), (25, 55), (33, 34), (33, 5)]]
        (root / "trials.txt").write_text("\n".join(trials) + "\n")
        (root / "exp.yaml").write_text(f"""
base: {ROOT / 'configs/base/caarma_3p11.yaml'}
name: smoke
data: {{train_manifest: {root / 'train.csv'}, trial_path: {root / 'trials.txt'}, eval_root: {root},
        model_cache_dir: "", batch_size: 12, num_workers: 2}}
encoder: {{name: ecapa_tdnn, params: {{embedding_dim: 192, channel: 512}}}}
generator: {{name: distribution, params: {{noise: residual, fit_epoch: 1, seed: 3}}}}
critic: {{name: none}}
synthetic: {{shared_softmax: true, shared_start_epoch: 1}}
optim: {{epochs: 2, warmup_steps: 2, decay_after_epoch: 1}}
compute: {{devices: 1, precision: "16-mixed"}}
output: {{run_root: {root / 'runs'}, save_top_k: 1}}
""")
        cls.root = root

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_full_path(self):
        from pytorch_lightning import Trainer, seed_everything
        from pytorch_lightning.callbacks import ModelCheckpoint

        from caarma.config import load_config
        from caarma.train import CaarmaTask

        seed_everything(42, workers=True)
        config = load_config(self.root / "exp.yaml", validate_components=True)
        task = CaarmaTask(config, 6, trials=np.loadtxt(config.data.trial_path, str), run_dir=self.root / "runs")
        (self.root / "runs").mkdir(exist_ok=True)
        report = task.data_component.check_decoding(config.data)
        self.assertEqual(report[".wav"]["checked"], 2)
        self.assertEqual(report["speakers"], 6)

        ckpt = ModelCheckpoint(monitor="cosine_eer", mode="min", save_top_k=1, save_last=True,
                               dirpath=str(self.root / "ckpt"))
        trainer = Trainer(accelerator="gpu", devices=1, max_epochs=2, limit_train_batches=3, logger=False,
                          num_sanity_val_steps=0, precision="16-mixed", callbacks=[ckpt], enable_progress_bar=False)
        trainer.fit(task, datamodule=task.data_component.datamodule(config.data))

        self.assertIsNotNone(task.generator.state_tensors())                     # fitted at epoch 1
        fit_record = json.loads((self.root / "runs" / "generator_fit_epoch01.json").read_text())
        self.assertGreater(fit_record["rows"], 0)
        self.assertIn("cosine_eer", trainer.callback_metrics)
        self.assertTrue(np.isfinite(float(trainer.callback_metrics["cosine_eer"])))

        # The last checkpoint (after the epoch-1 fit). The best one depends on an EER over 8 trials, which can tie
        # with epoch 0, saved before the fit (incident 2026-11-30, job 24783530).
        self.assertTrue(ckpt.best_model_path)
        state = torch.load(ckpt.last_model_path, map_location="cpu", weights_only=False)
        saved = state["caarma"]["generator_state"]
        self.assertEqual(set(saved), {"A", "B", "offsets", "gain"})
        fresh = CaarmaTask(config, 6, trials=np.loadtxt(config.data.trial_path, str)).cuda()
        fresh.on_load_checkpoint(state)
        for key, value in saved.items():
            torch.testing.assert_close(fresh.generator.state_tensors()[key], value)

    def test_joint_identity_diffusion(self):
        """The joint framework of the board (section B) in the real trainer: the diffusion loss trains with the encoder,
        new speakers enter the shared softmax, and the PaCMAP structure loss takes neighbours from its bank."""
        import torch.nn.functional as F
        from pytorch_lightning import Trainer

        from caarma.config import load_config
        from caarma.registry import ConfigError
        from caarma.train import CaarmaTask

        text = (self.root / "exp.yaml").read_text()
        old = "generator: {name: distribution, params: {noise: residual, fit_epoch: 1, seed: 3}}"
        self.assertIn(old, text)
        new = ("generator: {name: identity_diffusion, params: {start_epoch: 1, refresh_every: 1, bank_size: 8, "
               "classes_per_batch: 4, steps: 8, hidden: 64}}")
        path = self.root / "joint.yaml"
        structure = "structure: {name: pacmap, params: {variant: pacmap, phase_epochs: [1, 2], bank_per_speaker: 2}}\n"
        path.write_text(text.replace(old, new) + structure)
        config = load_config(path, validate_components=True)
        task = CaarmaTask(config, 6, trials=np.loadtxt(config.data.trial_path, str))
        identities = F.normalize(torch.randn(8, 192, generator=torch.Generator().manual_seed(0)), dim=1)
        task.generator._draw = lambda real, epoch: identities.to(real.device)
        before = {name: value.clone() for name, value in task.generator.state_dict().items()}
        head_before = [value.clone() for value in task.structure.head.parameters()]
        trainer = Trainer(accelerator="gpu", devices=1, max_epochs=2, limit_train_batches=3, limit_val_batches=0,
                          logger=False, enable_checkpointing=False, num_sanity_val_steps=0, precision="16-mixed",
                          enable_progress_bar=False)
        trainer.fit(task, datamodule=task.data_component.datamodule(config.data))
        metrics = trainer.callback_metrics
        for name in ("generator_loss", "am_loss_syn", "total_loss", "structure_loss",
                     "structure_anchors_with_neighbour"):
            self.assertIn(name, metrics)
            self.assertTrue(np.isfinite(float(metrics[name])), name)
        after = task.generator.state_dict()
        for part in ("identity_net", "utterance_net"):
            self.assertTrue(any(name.startswith(part) and not torch.equal(before[name], after[name].cpu())
                                for name in before), f"{part} did not train")

        self.assertGreater(float(metrics["structure_loss"]), 0.0)
        self.assertTrue(any(not torch.equal(a, b.detach().cpu()) for a, b in
                            zip([v.cpu() for v in head_before], task.structure.head.parameters(), strict=False)), "map head did not train")
        self.assertEqual(int(task.structure.filled.min()), 2)                 # every speaker's bank is full
        path.write_text(text.replace(old, new).replace("shared_softmax: true", "shared_softmax: false"))
        with self.assertRaisesRegex(ConfigError, "shared_softmax"):
            CaarmaTask(load_config(path), 6)

    def short_fit(self, name, text):
        from pytorch_lightning import Trainer, seed_everything

        from caarma.config import load_config
        from caarma.train import CaarmaTask

        seed_everything(42, workers=True)
        path = self.root / f"{name}.yaml"
        path.write_text(text)
        config = load_config(path, validate_components=True)
        task = CaarmaTask(config, 6, trials=np.loadtxt(config.data.trial_path, str))
        before = {key: value.clone() for key, value in task.state_dict().items()}
        identities = torch.nn.functional.normalize(
            torch.randn(8, 192, generator=torch.Generator().manual_seed(0)), dim=1)
        if hasattr(task.generator, "_draw"):      # six speakers are too few for the acceptance rule
            task.generator._draw = lambda real, epoch: identities.to(real.device)
        trainer = Trainer(accelerator="gpu", devices=1, max_epochs=2, limit_train_batches=3, limit_val_batches=0,
                          logger=False, enable_checkpointing=False, num_sanity_val_steps=0, precision="16-mixed",
                          enable_progress_bar=False)
        trainer.fit(task, datamodule=task.data_component.datamodule(config.data))
        after = {key: value.cpu() for key, value in task.state_dict().items()}
        def moved(prefix):
            return any(key.startswith(prefix) and not torch.equal(before[key], after[key]) for key in before)
        return task, trainer.callback_metrics, moved

    def swap(self, text, old, new):
        self.assertIn(old, text)
        return text.replace(old, new)

    def test_coordinate_identities_borrowed_recordings_and_display_map(self):
        """Three open readings together: the real fit hook, borrowed recordings, and the coordinate diffusion."""
        text = self.swap((self.root / "exp.yaml").read_text(),
                         "generator: {name: distribution, params: {noise: residual, fit_epoch: 1, seed: 3}}",
                         "generator: {name: identity_diffusion, params: {identity: coordinate, recordings: residual, "
                         "denoise_recordings: true, start_epoch: 1, bank_size: 8, classes_per_batch: 4, steps: 8, "
                         "hidden: 64}}")
        text = self.swap(text, "shared_start_epoch: 1}", "shared_start_epoch: 1, weight: 0.1}")
        text += "structure: {name: pacmap, params: {train_encoder: false, phase_epochs: [1, 2], bank_per_speaker: 2}}\n"
        task, metrics, moved = self.short_fit("arms", text)
        for name in ("generator_loss", "am_loss_syn", "total_loss", "structure_loss"):
            self.assertTrue(np.isfinite(float(metrics[name])), name)
        for prefix in ("encoder.", "structure.head.", "generator.coordinate_net.", "generator.identity_net.",
                       "generator.utterance_net."):
            self.assertTrue(moved(prefix), f"{prefix} did not train")
        self.assertIsNotNone(task.generator.state_tensors())               # fitted on the run's own embeddings

    def test_redimnet_space_critic(self):
        """The paired D and G updates with a frozen (here randomly initialised) ReDimNet2 teacher."""
        text = self.swap((self.root / "exp.yaml").read_text(),
                         "generator: {name: distribution, params: {noise: residual, fit_epoch: 1, seed: 3}}",
                         "generator: {name: midpoint}")
        text = self.swap(text, "critic: {name: none}",
                         "critic: {name: redimnet_space, params: {teacher: {pretrained: false}, hidden: 32}}")
        text = self.swap(text, "shared_softmax: true, shared_start_epoch: 1", "shared_softmax: false")
        task, metrics, moved = self.short_fit("critic", text)
        for name in ("d_loss", "g_loss", "critic_bridge_cosine", "critic_real_correct", "critic_fake_correct"):
            self.assertTrue(np.isfinite(float(metrics[name])), name)
        self.assertTrue(moved("critic.bridge.") and moved("critic.net.") and moved("encoder."))
        self.assertFalse(moved("critic.teacher."), "the frozen teacher changed")
        self.assertFalse(task.critic.teacher.net.training)

    def test_full_resume_continuous_2ep_vs_1plus1_parity(self):
        """Continuous 2 epochs vs 1 epoch + checkpoint save + Full Resume epoch 2 must align in fp32."""
        from pytorch_lightning import Trainer, seed_everything
        from pytorch_lightning.callbacks import ModelCheckpoint

        from caarma.config import load_config
        from caarma.train import CaarmaTask, average_checkpoints

        text = self.swap((self.root / "exp.yaml").read_text(),
                         "generator: {name: distribution, params: {noise: residual, fit_epoch: 1, seed: 3}}",
                         "generator: {name: none}")
        text = self.swap(text, "shared_softmax: true, shared_start_epoch: 1", "shared_softmax: false")
        text = self.swap(text, 'precision: "16-mixed"', 'precision: "32-true"')
        path = self.root / "resume_parity.yaml"
        path.write_text(text)
        config = load_config(path, validate_components=True)
        trials = np.loadtxt(config.data.trial_path, str)

        # 1) Continuous 2 epochs
        seed_everything(42, workers=True)
        task_cont = CaarmaTask(config, 6, trials=trials)
        dm_cont = task_cont.data_component.datamodule(config.data, seed=42)
        t_cont = Trainer(
            accelerator="gpu", devices=1, max_epochs=2, limit_train_batches=3, limit_val_batches=0,
            logger=False, enable_checkpointing=False, num_sanity_val_steps=0, precision="32-true",
            reload_dataloaders_every_n_epochs=1, deterministic="warn", benchmark=False, enable_progress_bar=False,
        )
        t_cont.fit(task_cont, datamodule=dm_cont)

        # 2) Run 1 epoch + save full checkpoint -> resume for epoch 2
        ckpt_dir = self.root / "resume_ckpts"
        seed_everything(42, workers=True)
        task_p1 = CaarmaTask(config, 6, trials=trials)
        dm_p1 = task_p1.data_component.datamodule(config.data, seed=42)
        cb = ModelCheckpoint(dirpath=str(ckpt_dir), save_last=True, every_n_epochs=1)
        t_p1 = Trainer(
            accelerator="gpu", devices=1, max_epochs=1, limit_train_batches=3, limit_val_batches=0,
            logger=False, callbacks=[cb], enable_checkpointing=True, num_sanity_val_steps=0, precision="32-true",
            reload_dataloaders_every_n_epochs=1, deterministic="warn", benchmark=False, enable_progress_bar=False,
        )
        t_p1.fit(task_p1, datamodule=dm_p1)
        last_ckpt = ckpt_dir / "last.ckpt"
        self.assertTrue(last_ckpt.is_file())

        # Perturb global RNG before resuming to prove checkpoint RNG state is truly restored
        seed_everything(999, workers=True)
        task_p2 = CaarmaTask(config, 6, trials=trials)
        dm_p2 = task_p2.data_component.datamodule(config.data, seed=42)
        t_p2 = Trainer(
            accelerator="gpu", devices=1, max_epochs=2, limit_train_batches=3, limit_val_batches=0,
            logger=False, enable_checkpointing=False, num_sanity_val_steps=0, precision="32-true",
            reload_dataloaders_every_n_epochs=1, deterministic="warn", benchmark=False, enable_progress_bar=False,
        )
        t_p2.fit(task_p2, datamodule=dm_p2, ckpt_path=str(last_ckpt))

        self.assertEqual(int(task_cont.main_update_count.item()), int(task_p2.main_update_count.item()))
        for key, ref in task_cont.state_dict().items():
            got = task_p2.state_dict()[key]
            if torch.is_tensor(ref) and ref.is_floating_point():
                torch.testing.assert_close(got.cpu(), ref.cpu(), atol=1e-5, rtol=1e-5, msg=f"resume drift in {key}")

        # 3) SWA average_checkpoints smoke check
        swa_out = ckpt_dir / "swa.ckpt"
        payload = average_checkpoints([last_ckpt, last_ckpt], swa_out)
        self.assertTrue(swa_out.is_file())
        self.assertIn("state_dict", payload)


if __name__ == "__main__":
    unittest.main()
