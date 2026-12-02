"""One trainer for every experiment: python -m caarma.train --config configs/experiments/<x>.yaml

The training step only calls slot interfaces (caarma/components/base.py), in the order of the 3.11 trainer
(train_paper_aligned.py), so with the baseline config it performs the same computation:

  for each update the critic schedules ("d", "g" under the paired schedule):
    d: no-grad encode -> generator -> critic.d_loss(real, fake) -> critic optimiser (lr: no warm-up, epoch decay)
    g: encode -> loss.real + w_syn * loss.synthetic(generator(...)) + lambda_adv * critic.g_loss + structure
       -> main optimiser over encoder + loss + generator + structure (lr: warm-up by update count, epoch decay)
    shared softmax (synthetic.shared_softmax, from shared_start_epoch): loss.shared replaces real + synthetic,
       one softmax over real and synthetic classes.
  generators with fit_epoch are fitted at the start of that epoch on the run's own training embeddings.

Run identity: run_id = <name>-<hash8>; the run directory holds the resolved config, commit and result.
A run whose directory already has result.json is refused unless output.rerun_tag is set.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import time
from argparse import ArgumentParser
from collections.abc import Sequence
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


def _find_repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").is_file() or (parent / "configs").is_dir():
            return parent
    return here.parents[2]


ROOT = _find_repo_root()


def optimizer_learning_rate(base_lr, update_step, warmup_steps, current_epoch, decay_after_epoch, decay_gamma):
    """Pre-update LR: linear warm-up by update count, then one step decay after an epoch (3.11 trainer)."""
    warmup = min(1.0, float(update_step + 1) / float(max(1, warmup_steps))) if warmup_steps else 1.0
    decay = float(decay_gamma) if decay_after_epoch is not None and int(current_epoch) >= int(decay_after_epoch) \
        else 1.0
    return float(base_lr) * warmup * decay


def count_speakers(manifest: str) -> int:
    from helper.config_utils import _speaker_count
    return _speaker_count(manifest)


class CaarmaTask(LightningModule):
    def __init__(self, config: ExperimentConfig, num_speakers: int, trials=None, run_dir=None):
        super().__init__()
        self.config, self.num_speakers, self.run_dir = config, int(num_speakers), run_dir
        ctx = {"num_speakers": self.num_speakers, "model_cache_dir": config.data.model_cache_dir}
        self.data_component = build("dataset", config.dataset.name, config.dataset.params, **ctx)
        self.features = build("features", config.features.name, config.features.params, **ctx)
        ctx["n_mels"] = getattr(self.features, "n_mels", 80)
        self.encoder = build("encoder", config.encoder.name, config.encoder.params, **ctx)
        ctx["embedding_dim"] = self.encoder.embedding_dim
        self.loss = build("loss", config.loss.name, config.loss.params, **ctx)
        self.generator = build("generator", config.generator.name, config.generator.params, **ctx)
        self.critic = build("critic", config.critic.name, config.critic.params, **ctx)
        self.structure = build("structure", config.structure.name, config.structure.params, **ctx)
        self.generator.connect(self.structure)
        w = config.synthetic.weight
        self.synthetic_weight = 1.0 / self.num_speakers if w == "inverse_num_speakers" else float(w)
        self.automatic_optimization = False
        self.trials = trials
        self.register_buffer("main_update_count", torch.zeros((), dtype=torch.long))
        self.register_buffer("discriminator_update_count", torch.zeros((), dtype=torch.long))
        if self.critic.active and hasattr(self.critic, "ddp_ignore"):
            self._ddp_params_and_buffers_to_ignore = self.critic.ddp_ignore("critic")
        allowed = tuple(f"encoder.{prefix}" for prefix in getattr(self.encoder, "eval_prefixes", ())) + \
            tuple(f"critic.{prefix}" for prefix in self.critic.eval_prefixes)
        if self.generator.needs_shared_softmax and not config.synthetic.shared_softmax:
            raise ConfigError(f"generator/{config.generator.name} produces detached samples and class weights, so in "
                              "a separate softmax they train nothing: set synthetic.shared_softmax: true")
        stray = [name for name, module in self.named_modules()
                 if not module.training and not (allowed and name.startswith(allowed))]
        if stray:
            raise RuntimeError(f"{len(stray)} module(s) built in eval mode (e.g. {stray[:3]}); training needs "
                               "train mode everywhere, as in the 3.11 trainer")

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
        for key, value in (self.critic.stats() or {}).items():
            self.log(f"critic_{key}", float(value), sync_dist=False)
        return d_loss

    def _g_step(self, opt_main, waveform, label):
        self.toggle_optimizer(opt_main)
        embedding = self.encoder(self.features(waveform))
        opt_main.zero_grad()
        # Same graph order as the 3.11 trainer: its real-loss call ran the generator first (those samples feed the
        # critic), then the synthetic-loss call ran it again. Summing gradients in the same order keeps parity to the
        # last bit (golden trace, job 24747178). Every generator returns the same samples for the same batch.
        critic_view = self.generator.generate(embedding, label, self.loss.W)
        real_loss, acc = self.loss.real(embedding, label)
        total = real_loss
        synthetic = self.generator.generate(embedding, label, self.loss.W)
        shared = (synthetic is not None and self.config.synthetic.shared_softmax
                  and self.current_epoch >= self.config.synthetic.shared_start_epoch)
        syn_loss = None
        if shared:
            real_loss, syn_loss, acc = self.loss.shared(embedding, label, synthetic)
            total = real_loss + self.synthetic_weight * syn_loss
        elif synthetic is not None:
            syn_loss, _ = self.loss.synthetic(synthetic)
            total = total + self.synthetic_weight * syn_loss
        if synthetic is not None:
            assert syn_loss is not None
            self.log("am_loss_syn", syn_loss, prog_bar=True, sync_dist=False)
            if self.critic.active:
                g_loss = self.critic.g_loss(embedding, critic_view.embeddings)
                lambda_adv = self.critic.adversarial_weight(self.current_epoch, real_loss, g_loss)
                total = total + lambda_adv * g_loss
                self.log("g_loss", g_loss, prog_bar=True, sync_dist=False)
                self.log("lambda_adv", float(lambda_adv), sync_dist=False)
        structure = self.structure(embedding, label)
        total = total + structure
        for key, value in (self.structure.stats() or {}).items():
            self.log(f"structure_{key}", float(value), sync_dist=False)
        auxiliary = self.generator.auxiliary_loss(embedding, label, self.loss.W)
        if auxiliary is not None:
            total = total + auxiliary
            self.log("generator_loss", auxiliary, sync_dist=False)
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
        self.generator.begin_batch(self.current_epoch, batch_idx, self.global_rank, batch)
        self.critic.begin_batch(waveform)
        updates = self.critic.updates(self.current_epoch, batch_idx) if self.critic.active else ("g",)
        result = None
        for update in updates:
            result = self._d_step(opt_d, waveform, label) if update == "d" else \
                self._g_step(opt_main, waveform, label)
        stats = self.generator.end_batch(main_update="g" in updates)
        if stats is not None and self.run_dir is not None and self.trainer.is_global_zero:
            with (Path(self.run_dir) / "generator_trace.jsonl").open("a") as handle:
                handle.write(json.dumps({"epoch": self.current_epoch, "step": self.global_step, **stats},
                                        default=float) + "\n")
        return result

    # ------------------------------------------------------------------ generator fitting (fit_epoch)
    def on_train_epoch_start(self):
        self._maybe_fit_generator()
        self.generator.on_epoch_start(self.current_epoch, self.loss.W)
        if hasattr(self.structure, "set_epoch"):
            self.structure.set_epoch(self.current_epoch)

    def _maybe_fit_generator(self):
        fit_epoch = self.generator.fit_epoch
        if fit_epoch is None:
            return
        if self.current_epoch == fit_epoch:
            states = (random.getstate(), np.random.get_state(), torch.get_rng_state(),
                      torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
            try:                                   # the fit must not shift the training run's random streams
                self._fit_generator()
            finally:
                random.setstate(states[0])
                np.random.set_state(states[1])
                torch.set_rng_state(states[2])
                if states[3] is not None:
                    torch.cuda.set_rng_state_all(states[3])
        elif self.current_epoch > fit_epoch and self.generator.state_tensors() is None:
            raise RuntimeError("generator not fitted after its fit_epoch (resumed without generator_state?)")

    def _embed_training_set(self):
        loader = self.data_component.embedding_loader(self.config.data, self.trainer.world_size, self.global_rank)
        modes = (self.features.training, self.encoder.training)
        self.features.eval()
        self.encoder.eval()
        vectors, labels = [], []
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
            for batch in loader:
                vectors.append(self.encoder(self.features(batch["waveform"].to(self.device, non_blocking=True))).float())
                labels.append(torch.as_tensor(batch["mapped_id"]).to(self.device))
        self.features.train(modes[0])
        self.encoder.train(modes[1])
        vectors, labels = torch.cat(vectors), torch.cat(labels).long()
        if not torch.isfinite(vectors).all():
            raise RuntimeError("non-finite training embeddings")
        return torch.nn.functional.normalize(vectors, dim=1), labels

    def _fit_generator(self):
        start = time.time()
        units, labels = self._embed_training_set()
        directions = torch.nn.functional.normalize(self.loss.W.detach().float().t(), dim=1)
        distributed = dist.is_available() and dist.is_initialized()
        if distributed:
            for name in ("units", "labels"):
                local = (units if name == "units" else labels).contiguous()
                parts = [torch.empty_like(local) for _ in range(dist.get_world_size())]
                dist.all_gather(parts, local)
                if name == "units":
                    units = torch.cat(parts)
                else:
                    labels = torch.cat(parts)
        if self.trainer.is_global_zero:
            state, record = self.generator.fit(units, labels, directions)
            record.update({"epoch": self.current_epoch, "rows": int(len(units)),
                           "seconds": round(time.time() - start, 1)})
            print("GENERATOR_FIT " + json.dumps(record), flush=True)
            if self.run_dir is not None:
                (Path(self.run_dir) / f"generator_fit_epoch{self.current_epoch:02d}.json").write_text(json.dumps(record))
        else:
            state = self.generator.empty_state(directions.shape[1], directions.shape[0], self.device)
        if distributed:
            for key in sorted(state):
                state[key] = state[key].to(self.device).contiguous()
                dist.broadcast(state[key], 0)
        self.generator.load_state(state)

    def on_train_epoch_end(self):
        summary = self.generator.epoch_summary()
        if summary is not None and self.trainer.is_global_zero:
            print("GENERATOR_STATS " + json.dumps({"epoch": self.current_epoch, **summary}), flush=True)

    def on_save_checkpoint(self, checkpoint):
        checkpoint["caarma"] = {"run_hash": run_hash(self.config), "generator_state": self.generator.checkpoint_state()}

    def on_load_checkpoint(self, checkpoint):
        state = (checkpoint.get("caarma") or {}).get("generator_state")
        if state is not None:
            self.generator.restore_checkpoint_state(state, self.device)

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
        assert self.trials is not None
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
            for v, m in zip(vectors, mappings, strict=False):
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


def run_training(config_path: str | Path, *, overrides: Sequence[str] = (), smoke_steps: int = 0) -> None:
    config = load_config(config_path, overrides=overrides, validate_components=True)
    identity = run_id(config)
    run_dir = Path(config.output.run_root) / (identity + (f"-{config.output.rerun_tag}" if config.output.rerun_tag else ""))
    if (run_dir / "result.json").exists() and not smoke_steps:
        raise SystemExit(f"{run_dir} already has result.json; set output.rerun_tag to run this config again")
    run_dir.mkdir(parents=True, exist_ok=True)
    num_speakers = count_speakers(config.data.train_manifest) if config.data.num_speakers == "auto" \
        else int(config.data.num_speakers)
    meta = {"run_id": identity, "run_hash": run_hash(config), "commit": git_commit(), "num_speakers": num_speakers,
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "smoke_steps": smoke_steps,
            "torch": torch.__version__, "cuda": torch.version.cuda}
    (run_dir / "resolved_config.json").write_text(json.dumps(to_dict(config), indent=1, sort_keys=True))
    (run_dir / "run.json").write_text(json.dumps(meta, indent=1))
    print("RUN " + json.dumps(meta))

    seed_everything(config.compute.seed, workers=True)
    task = CaarmaTask(config, num_speakers, trials=np.loadtxt(config.data.trial_path, str), run_dir=run_dir)
    datamodule = task.data_component.datamodule(config.data)
    if config.init_checkpoint:
        state = torch.load(config.init_checkpoint, map_location="cpu")["state_dict"]
        missing, unexpected = task.load_state_dict(map_legacy_state_dict(state), strict=False)
        print(f"INIT_CHECKPOINT {config.init_checkpoint} missing={len(missing)} unexpected={len(unexpected)}")

    smoke = smoke_steps > 0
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
        max_steps=smoke_steps if smoke else -1, limit_val_batches=0 if smoke else 1.0)
    trainer.fit(task, datamodule=datamodule)

    if trainer.is_global_zero and not smoke:
        best = checkpoint.best_model_score
        result = {**meta, "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                  "best_eer": None if best is None else float(best), "best_checkpoint": checkpoint.best_model_path}
        (run_dir / "result.json").write_text(json.dumps(result, indent=1))
        print("RESULT " + json.dumps(result))


def main():
    parser = ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--smoke-steps", type=int, default=0, help="N training steps, no validation/checkpoints")
    parser.add_argument("overrides", nargs="*", help="Optional OmegaConf dotlist overrides (e.g. optim.lr=1e-3)")
    args = parser.parse_args()
    run_training(args.config, overrides=args.overrides, smoke_steps=args.smoke_steps)


if __name__ == "__main__":
    main()
