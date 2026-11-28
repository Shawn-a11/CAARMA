"""One trainer for every experiment: python -m caarma.train --config configs/experiments/<x>.yaml

The training step only calls slot interfaces (caarma/components/base.py), in the order of the 3.11 trainer
(train_paper_aligned.py), so with the baseline config it performs the same computation:

  for each update the critic schedules ("d", "g" under the paired schedule):
    d: no-grad encode -> generator -> critic.d_loss(real, fake) -> critic optimiser (lr: no warm-up, epoch decay)
    g: encode -> loss.real + w_syn * loss.synthetic(generator(...)) + lambda_adv * critic.g_loss + structure
       -> main optimiser over encoder + loss + generator + structure (lr: warm-up by update count, epoch decay)

Run identity: run_id = <name>-<hash8>; the run directory holds the resolved config, commit and result.
A run whose directory already has result.json is refused unless output.rerun_tag is set.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from pytorch_lightning import LightningModule, Trainer, seed_everything
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.strategies import DDPStrategy

import caarma.components  # noqa: F401  (registers implementations)
from caarma.config import ExperimentConfig, load_config, run_hash, run_id, to_dict
from caarma.registry import ConfigError, build

ROOT = Path(__file__).resolve().parents[1]


def optimizer_learning_rate(base_lr, update_step, warmup_steps, current_epoch, decay_after_epoch, decay_gamma):
    """Pre-update LR: linear warm-up by update count, then one step decay after an epoch (3.11 trainer)."""
    warmup = min(1.0, float(update_step + 1) / float(max(1, warmup_steps))) if warmup_steps else 1.0
    decay = float(decay_gamma) if decay_after_epoch is not None and int(current_epoch) >= int(decay_after_epoch) \
        else 1.0
    return float(base_lr) * warmup * decay


def count_speakers(manifest: str) -> int:
    from helper.config_utils import _speaker_count
    return _speaker_count(manifest)


def legacy_data_config(config: ExperimentConfig) -> dict:
    """Keys read by functions/loader.py (data loading is not refactored yet)."""
    d = config.data
    return {"dataset": d.train_manifest, "trial_path": d.trial_path, "root": d.eval_root,
            "batch_size": d.batch_size, "num_workers": d.num_workers, "second": d.crop_seconds,
            "do_augmentation": any(d.augment.values()), "augmentations": dict(d.augment)}


class CaarmaTask(LightningModule):
    def __init__(self, config: ExperimentConfig, num_speakers: int, trials=None):
        super().__init__()
        self.config, self.num_speakers = config, int(num_speakers)
        if config.synthetic.shared_softmax:
            raise ConfigError("synthetic.shared_softmax is not implemented yet")
        ctx = {"num_speakers": self.num_speakers, "model_cache_dir": config.data.model_cache_dir}
        self.features = build("features", config.features.name, config.features.params, **ctx)
        ctx["n_mels"] = getattr(self.features, "n_mels", 80)
        self.encoder = build("encoder", config.encoder.name, config.encoder.params, **ctx)
        ctx["embedding_dim"] = self.encoder.embedding_dim
        self.loss = build("loss", config.loss.name, config.loss.params, **ctx)
        self.generator = build("generator", config.generator.name, config.generator.params, **ctx)
        self.critic = build("critic", config.critic.name, config.critic.params, **ctx)
        self.structure = build("structure", config.structure.name, config.structure.params, **ctx)
        w = config.synthetic.weight
        self.synthetic_weight = 1.0 / self.num_speakers if w == "inverse_num_speakers" else float(w)
        self.automatic_optimization = False
        self.trials = trials
        self.register_buffer("main_update_count", torch.zeros((), dtype=torch.long))
        self.register_buffer("discriminator_update_count", torch.zeros((), dtype=torch.long))
        if self.critic.active and hasattr(self.critic, "ddp_ignore"):
            self._ddp_params_and_buffers_to_ignore = self.critic.ddp_ignore("critic")

    # ------------------------------------------------------------------ training
    def _lr(self, base, count, warmup):
        o = self.config.optim
        return optimizer_learning_rate(base, int(count.item()), warmup, self.current_epoch,
                                       o.decay_after_epoch, o.decay_gamma)

    def _d_step(self, opt_d, waveform, label):
        self.toggle_optimizer(opt_d)
        with torch.no_grad():
            embedding = self.encoder(self.features(waveform))
            synthetic = self.generator.generate(embedding, label, self.loss.W)
        if synthetic is None:
            self.untoggle_optimizer(opt_d)
            return None
        opt_d.zero_grad()
        d_loss = self.critic.d_loss(embedding, synthetic.embeddings)
        self.manual_backward(d_loss)
        lr = self._lr(self.critic.p.lr, self.discriminator_update_count, 0)
        for group in opt_d.param_groups:
            group["lr"] = lr
        opt_d.step()
        self.discriminator_update_count.add_(1)
        self.untoggle_optimizer(opt_d)
        self.log("d_loss", d_loss, prog_bar=True, sync_dist=False)
        self.log("discriminator_learning_rate", lr, sync_dist=False)
        return d_loss

    def _g_step(self, opt_main, waveform, label):
        self.toggle_optimizer(opt_main)
        embedding = self.encoder(self.features(waveform))
        opt_main.zero_grad()
        real_loss, acc = self.loss.real(embedding, label)
        total = real_loss
        synthetic = self.generator.generate(embedding, label, self.loss.W)
        if synthetic is not None:
            syn_loss, _ = self.loss.synthetic(synthetic)
            total = total + self.synthetic_weight * syn_loss
            self.log("am_loss_syn", syn_loss, prog_bar=True, sync_dist=False)
            if self.critic.active:
                g_loss = self.critic.g_loss(embedding, synthetic.embeddings)
                lambda_adv = self.critic.adversarial_weight(self.current_epoch, real_loss, g_loss)
                total = total + lambda_adv * g_loss
                self.log("g_loss", g_loss, prog_bar=True, sync_dist=False)
                self.log("lambda_adv", float(lambda_adv), sync_dist=False)
        structure = self.structure(embedding, label)
        total = total + structure
        self.manual_backward(total)
        lr = self._lr(self.config.optim.lr, self.main_update_count, self.config.optim.warmup_steps)
        for group in opt_main.param_groups:
            group["lr"] = lr
        opt_main.step()
        self.main_update_count.add_(1)
        self.untoggle_optimizer(opt_main)
        self.log("am_loss", real_loss, prog_bar=True, sync_dist=False)
        self.log("acc", acc, prog_bar=True, sync_dist=False)
        self.log("structure_loss", structure, sync_dist=False)
        self.log("model_learning_rate", lr, sync_dist=False)
        self.log("total_loss", total, prog_bar=True, sync_dist=False)
        return total

    def training_step(self, batch, batch_idx):
        optimizers = self.optimizers()
        opt_main, opt_d = (optimizers if isinstance(optimizers, (list, tuple)) else (optimizers, None))
        waveform, label = batch["waveform"], batch["mapped_id"]
        updates = self.critic.updates(self.current_epoch, batch_idx) if self.critic.active else ("g",)
        result = None
        for update in updates:
            result = self._d_step(opt_d, waveform, label) if update == "d" else \
                self._g_step(opt_main, waveform, label)
        return result

    def configure_optimizers(self):
        o = self.config.optim
        params = [p for m in (self.encoder, self.loss, self.generator, self.structure) for p in m.parameters()]
        main = torch.optim.AdamW(params, lr=o.lr, weight_decay=o.weight_decay, betas=(0.9, 0.999))
        if not self.critic.active:
            return main
        return [main, self.critic.optimizer(o.weight_decay)]

    # ------------------------------------------------------------------ validation (unchanged from 3.11)
    def on_validation_epoch_start(self):
        self.index_mapping, self.eval_vectors = {}, []

    def validation_step(self, batch, batch_idx):
        with torch.no_grad():
            x = self.features(batch["waveform"])
            self.encoder.eval()
            x = self.encoder(x)
        self.eval_vectors.append(x.detach().cpu().numpy()[0])
        self.index_mapping[batch["path"][0]] = batch_idx

    def _scores(self, index_mapping, eval_vectors):
        root = self.config.data.eval_root
        labels, scores = [], []
        for item in self.trials:
            a = eval_vectors[index_mapping[os.path.normpath(os.path.join(root, str(item[1]).lstrip("/\\")))]]
            b = eval_vectors[index_mapping[os.path.normpath(os.path.join(root, str(item[2]).lstrip("/\\")))]]
            score = a.dot(b.T) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8)
            labels.append(int(item[0]))
            scores.append(0.0 if np.isnan(score) else score)
        return labels, scores

    def on_validation_epoch_end(self):
        from caarma.metrics import eer, min_dcf
        if dist.is_available() and dist.is_initialized():
            n = dist.get_world_size()
            vectors, mappings = [None] * n, [None] * n
            dist.all_gather_object(vectors, self.eval_vectors)
            dist.all_gather_object(mappings, self.index_mapping)
            index_mapping, offset = {}, 0
            for v, m in zip(vectors, mappings):
                index_mapping.update({path: offset + i for path, i in m.items()})
                offset += len(v)
            eval_vectors = np.vstack(vectors)
        else:
            index_mapping, eval_vectors = self.index_mapping, np.vstack(self.eval_vectors)
        eval_vectors = eval_vectors - np.mean(eval_vectors, axis=0)
        labels, scores = self._scores(index_mapping, eval_vectors)
        value = eer(labels, scores)
        dcf2, dcf3 = min_dcf(labels, scores, 0.01), min_dcf(labels, scores, 0.001)
        if self.trainer.is_global_zero:
            print(f"\nEPOCH_RESULT {json.dumps({'epoch': self.current_epoch, 'eer': value * 100, 'min_dcf_1e2': dcf2, 'min_dcf_1e3': dcf3})}")
        self.log("cosine_eer", value * 100, sync_dist=True)
        self.log("cosine_minDCF(10-2)", dcf2, sync_dist=True)
        self.log("cosine_minDCF(10-3)", dcf3, sync_dist=True)


OLD_TO_NEW_PREFIX = (("model.", "encoder.net."), ("discriminator.", "critic.net."), ("features.", "features.net."))


def map_legacy_state_dict(state: dict) -> dict:
    """Checkpoint of the old trainers -> this trainer (loss_syn duplicates loss and is dropped)."""
    out = {}
    for key, value in state.items():
        if key.startswith("loss_syn."):
            continue
        for old, new in OLD_TO_NEW_PREFIX:
            if key.startswith(old):
                key = new + key[len(old):]
                break
        out[key] = value
    return out


def git_commit() -> str:
    try:
        commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout
        dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"], capture_output=True, text=True).stdout
        return commit.strip() + ("-dirty" if dirty.strip() else "")
    except OSError:
        return "unknown"


def main():
    parser = ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--smoke-steps", type=int, default=0, help="N training steps, no validation/checkpoints")
    args = parser.parse_args()

    config = load_config(args.config, validate_components=True)
    identity = run_id(config)
    run_dir = Path(config.output.run_root) / (identity + (f"-{config.output.rerun_tag}" if config.output.rerun_tag else ""))
    if (run_dir / "result.json").exists() and not args.smoke_steps:
        raise SystemExit(f"{run_dir} already has result.json; set output.rerun_tag to run this config again")
    run_dir.mkdir(parents=True, exist_ok=True)
    num_speakers = count_speakers(config.data.train_manifest) if config.data.num_speakers == "auto" \
        else int(config.data.num_speakers)
    meta = {"run_id": identity, "run_hash": run_hash(config), "commit": git_commit(), "num_speakers": num_speakers,
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "smoke_steps": args.smoke_steps,
            "torch": torch.__version__, "cuda": torch.version.cuda}
    (run_dir / "resolved_config.json").write_text(json.dumps(to_dict(config), indent=1, sort_keys=True))
    (run_dir / "run.json").write_text(json.dumps(meta, indent=1))
    print("RUN " + json.dumps(meta))

    seed_everything(config.compute.seed, workers=True)
    from functions.loader import super_dataset
    datamodule = super_dataset(legacy_data_config(config))
    task = CaarmaTask(config, num_speakers, trials=np.loadtxt(config.data.trial_path, str))
    if config.init_checkpoint:
        state = torch.load(config.init_checkpoint, map_location="cpu")["state_dict"]
        missing, unexpected = task.load_state_dict(map_legacy_state_dict(state), strict=False)
        print(f"INIT_CHECKPOINT {config.init_checkpoint} missing={len(missing)} unexpected={len(unexpected)}")

    smoke = args.smoke_steps > 0
    checkpoint = ModelCheckpoint(monitor="cosine_eer", save_top_k=config.output.save_top_k, mode="min",
                                 filename="{epoch}_{cosine_eer:.2f}", dirpath=str(run_dir / "checkpoints"),
                                 save_last=True)
    c = config.compute
    trainer = Trainer(
        strategy=DDPStrategy(find_unused_parameters=True, gradient_as_bucket_view=True, static_graph=False)
        if c.devices * c.num_nodes > 1 else "auto",
        accelerator="gpu", devices=c.devices, num_nodes=c.num_nodes, max_epochs=config.optim.epochs,
        logger=False, num_sanity_val_steps=0, sync_batchnorm=c.sync_batchnorm, precision=c.precision,
        callbacks=[] if smoke else [checkpoint], enable_checkpointing=not smoke, default_root_dir=str(run_dir),
        reload_dataloaders_every_n_epochs=1, log_every_n_steps=25, benchmark=True, deterministic=False,
        max_steps=args.smoke_steps if smoke else -1, limit_val_batches=0 if smoke else 1.0)
    trainer.fit(task, datamodule=datamodule)

    if trainer.is_global_zero and not smoke:
        best = checkpoint.best_model_score
        result = {**meta, "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                  "best_eer": None if best is None else float(best), "best_checkpoint": checkpoint.best_model_path}
        (run_dir / "result.json").write_text(json.dumps(result, indent=1))
        print("RESULT " + json.dumps(result))


if __name__ == "__main__":
    main()
