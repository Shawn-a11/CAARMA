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
from caarma.config import ExperimentConfig, load_config, optimizer_learning_rate, run_hash, run_id, to_dict
from caarma.distributed import DeferredBucketAllReduce
from caarma.registry import ConfigError, build
from caarma.slurm import is_single_task_slurm_ddp


def _find_repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").is_file() or (parent / "configs").is_dir():
            return parent
    return here.parents[2]


ROOT = _find_repo_root()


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
        ctx["mid_dim"] = getattr(self.encoder, "mid_dim", self.encoder.embedding_dim)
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
        self._pending_rng_state: dict | None = None
        self._epoch_eer_history: list[dict] = []
        self._last_eval_summary: dict | None = None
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
        return optimizer_learning_rate(
            base,
            int(count.item()),
            warmup,
            self.current_epoch,
            o.decay_after_epoch,
            o.decay_gamma,
            o.step_size_epochs,
            cosine_start_epoch=o.cosine_start_epoch,
            min_lr=o.min_lr,
            total_epochs=o.epochs,
        )

    def _prepool_critic_tensors(self, shifted_embedding: torch.Tensor, label: torch.Tensor, virt_batch=None):
        """Extract 192-D fake embeddings and conditions from pre-pooling outputs for critic D/G steps."""
        if getattr(self.generator, "virtual_speakers", False):
            if virt_batch is None:
                virt_batch, _ = self.generator.build_virtual_batch(
                    shifted_embedding, self.loss.W, log_metrics=False
                )
            if isinstance(virt_batch, (list, tuple)):
                fake_emb = torch.cat([vb.embeddings for vb in virt_batch], dim=0)
                fake_cond = torch.cat(
                    [vb.class_weights[:, vb.labels].detach().t() for vb in virt_batch], dim=0
                )
                return fake_emb, fake_cond
            return virt_batch.embeddings, virt_batch.class_weights[:, virt_batch.labels].detach().t()
        return shifted_embedding, self.loss.W[:, label].detach().t()

    def _d_step(self, opt_d, waveform, label):
        self.toggle_optimizer(opt_d)
        pre_pooling = getattr(self.generator, "pre_pooling", False)
        fake_emb = None
        fake_cond = None
        with torch.no_grad():
            if pre_pooling:
                modes = (self.features.training, self.encoder.training)
                self.features.eval()
                self.encoder.eval()
                try:
                    feat = self.features(waveform)
                    embedding, shifted_embedding = self.encoder.forward_with_mid_shift(
                        feat, self.generator.layer_idx, self.generator.make_mid_shift
                    )
                    if shifted_embedding is not None:
                        fake_emb, fake_cond = self._prepool_critic_tensors(shifted_embedding, label)
                finally:
                    self.features.train(modes[0])
                    self.encoder.train(modes[1])
            else:
                embedding = self.encoder(self.features(waveform))
                synthetic = self.generator.generate(embedding, label, self.loss.W)
                if synthetic is not None:
                    fake_emb = synthetic.embeddings
                    fake_cond = synthetic.class_weights[:, synthetic.labels].detach().t()
        if fake_emb is None or fake_cond is None:
            self.untoggle_optimizer(opt_d)
            return None
        opt_d.zero_grad()
        if getattr(self.critic, "requires_condition", False):
            self.critic.set_conditions(self.loss.W[:, label].detach().t(), fake_cond)
        d_loss = self.critic.d_loss(embedding, fake_emb)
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
        feat = self.features(waveform)
        pre_pooling = getattr(self.generator, "pre_pooling", False)
        shifted_embedding = None
        if pre_pooling:
            embedding, shifted_embedding = self.encoder.forward_with_mid_shift(
                feat, self.generator.layer_idx, self.generator.make_mid_shift
            )
        else:
            embedding = self.encoder(feat)
        opt_main.zero_grad()
        # Same graph order as the 3.11 trainer: its real-loss call ran the generator first (those samples feed the
        # critic), then the synthetic-loss call ran it again. Summing gradients in the same order keeps parity to the
        # last bit (golden trace, job 24747178). Every generator returns the same samples for the same batch.
        critic_view = None if pre_pooling else self.generator.generate(embedding, label, self.loss.W)
        real_loss, acc = self.loss.real(embedding, label)
        total = real_loss
        synthetic = None if pre_pooling else self.generator.generate(embedding, label, self.loss.W)
        shared = (synthetic is not None and self.config.synthetic.shared_softmax
                  and self.current_epoch >= self.config.synthetic.shared_start_epoch)
        syn_loss = None
        critic_emb = None
        critic_cond = None
        if pre_pooling and shifted_embedding is not None:
            if getattr(self.generator, "virtual_speakers", False):
                virt_batch, inv_loss = self.generator.build_virtual_batch(shifted_embedding, self.loss.W)
                decouple = bool(self.config.synthetic.decoupled_real_softmax)
                if isinstance(virt_batch, (list, tuple)):
                    real_loss, syn_0, acc = self.loss.shared(embedding, label, virt_batch[0], decouple_real=decouple)
                    syn_losses = [syn_0]
                    for vb in virt_batch[1:]:
                        _, syn_r, _ = self.loss.shared(embedding, label, vb, decouple_real=decouple)
                        syn_losses.append(syn_r)
                    syn_loss = sum(syn_losses) / float(len(syn_losses))
                else:
                    real_loss, syn_loss, acc = self.loss.shared(embedding, label, virt_batch, decouple_real=decouple)
                total = real_loss + self.synthetic_weight * syn_loss + inv_loss
                critic_emb, critic_cond = self._prepool_critic_tensors(
                    shifted_embedding, label, virt_batch=virt_batch
                )
            else:
                syn_loss, _ = self.loss.real(shifted_embedding, label)
                inv_loss = self.generator.invariance_loss(embedding, shifted_embedding)
                total = total + self.synthetic_weight * syn_loss + inv_loss
                critic_emb, critic_cond = self._prepool_critic_tensors(shifted_embedding, label)
            self.log("am_loss_syn", syn_loss, prog_bar=True, sync_dist=False)
            self.log("invariance_loss", inv_loss, prog_bar=False, sync_dist=False)
            gen_metrics = self.generator.batch_metrics() if hasattr(self.generator, "batch_metrics") else None
            if gen_metrics:
                for key, value in gen_metrics.items():
                    self.log(f"generator_{key}", float(value), sync_dist=False)
                if getattr(self.generator, "_epoch_metrics_count", 0) == 1 and self.trainer.is_global_zero:
                    print(
                        "PREPOOL_DIAG "
                        + json.dumps({
                            "epoch": int(self.current_epoch),
                            "step": int(self.global_step),
                            "am_loss_real": round(float(real_loss.detach().item()), 5),
                            "am_loss_syn": round(float(syn_loss.detach().item()), 5),
                            "inv_loss": round(float(inv_loss.detach().item()), 5),
                            **gen_metrics,
                        }),
                        flush=True,
                    )
        elif shared:
            if self.config.synthetic.decoupled_real_softmax:
                real_loss, syn_loss, acc = self.loss.shared(embedding, label, synthetic, decouple_real=True)
            else:
                real_loss, syn_loss, acc = self.loss.shared(embedding, label, synthetic)
            total = real_loss + self.synthetic_weight * syn_loss
        elif synthetic is not None:
            syn_loss, _ = self.loss.synthetic(synthetic)
            total = total + self.synthetic_weight * syn_loss
        if synthetic is not None:
            assert syn_loss is not None
            self.log("am_loss_syn", syn_loss, prog_bar=True, sync_dist=False)
            gen_metrics = self.generator.batch_metrics() if hasattr(self.generator, "batch_metrics") else None
            if gen_metrics:
                for key, value in gen_metrics.items():
                    self.log(f"generator_{key}", float(value), sync_dist=False)
            if critic_view is not None:
                critic_emb = critic_view.embeddings
                critic_cond = critic_view.class_weights[:, critic_view.labels].detach().t()
        if self.critic.active and critic_emb is not None and critic_cond is not None:
            if getattr(self.critic, "requires_condition", False):
                self.critic.set_conditions(self.loss.W[:, label].detach().t(), critic_cond)
            g_loss = self.critic.g_loss(embedding, critic_emb)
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

    # ------------------------------------------------------------------ component fitting (fit_epoch)
    def _restore_pending_rng_state(self) -> None:
        rng = self._pending_rng_state
        if rng is None:
            return
        self._pending_rng_state = None
        if rng.get("python") is not None:
            random.setstate(rng["python"])
        if rng.get("numpy") is not None:
            np.random.set_state(rng["numpy"])
        if rng.get("torch_cpu") is not None:
            cpu_state = rng["torch_cpu"]
            if torch.is_tensor(cpu_state):
                torch.set_rng_state(cpu_state.cpu().to(torch.uint8))
        if rng.get("torch_cuda") is not None and torch.cuda.is_available():
            cuda_states = [s.cpu().to(torch.uint8) for s in rng["torch_cuda"]]
            if len(cuda_states) == torch.cuda.device_count():
                torch.cuda.set_rng_state_all(cuda_states)

    def _configure_epoch_validation(self) -> None:
        o = self.config.optim
        every = int(o.val_every_n_epochs)
        dense_from = o.val_dense_from_epoch
        if (every <= 1 and dense_from is None) or self.trainer is None:
            return
        ep = int(self.current_epoch)
        should_val = (
            (dense_from is not None and ep >= int(dense_from))
            or ep == 15
            or (o.stop_after_epoch is not None and ep == int(o.stop_after_epoch))
            or ep == int(o.epochs) - 1
            or (ep + 1) % max(1, every) == 0
        )
        self.trainer.check_val_every_n_epoch = 1 if should_val else 10_000

    def on_train_epoch_start(self):
        self._restore_pending_rng_state()
        self._configure_epoch_validation()
        self._maybe_fit_components()
        self.generator.on_epoch_start(self.current_epoch, self.loss.W)
        if hasattr(self.structure, "set_epoch"):
            self.structure.set_epoch(self.current_epoch)

    def _maybe_fit_components(self):
        gen_fit = self.generator.fit_epoch
        struct_fit = getattr(self.structure, "fit_epoch", None)
        should_fit_fn = getattr(self.generator, "should_fit_at_epoch", None)
        need_gen = (
            bool(should_fit_fn(self.current_epoch))
            if callable(should_fit_fn)
            else (gen_fit is not None and self.current_epoch == gen_fit)
        )
        need_struct = struct_fit is not None and self.current_epoch == struct_fit
        if need_gen or need_struct:
            states = (random.getstate(), np.random.get_state(), torch.get_rng_state(),
                      torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
            try:                                   # fitting must not shift the training run's random streams
                if need_gen and getattr(self.generator, "pre_pooling", False):
                    summaries, labels, video_ids = self._gather_training_mid_summaries(self.generator.layer_idx)
                    self._fit_prepool_generator(summaries, labels, video_ids)
                if (need_gen and not getattr(self.generator, "pre_pooling", False)) or need_struct:
                    need_vids = bool(need_gen and getattr(self.generator, "needs_video_ids", False))
                    units, labels, directions, video_ids = self._gather_training_embeddings(
                        include_video_ids=need_vids
                    )
                    if need_gen and not getattr(self.generator, "pre_pooling", False):
                        if need_vids:
                            self._fit_video_cluster_generator(units, labels, video_ids, directions)
                        else:
                            self._fit_one_component("generator", self.generator, units, labels, directions)
                    if need_struct:
                        self._fit_one_component("structure", self.structure, units, labels, directions)
            finally:
                random.setstate(states[0])
                np.random.set_state(states[1])
                torch.set_rng_state(states[2])
                if states[3] is not None:
                    torch.cuda.set_rng_state_all(states[3])
        if gen_fit is not None and self.current_epoch > gen_fit and self.generator.state_tensors() is None:
            raise RuntimeError("generator not fitted after its fit_epoch (resumed without generator_state?)")
        if struct_fit is not None and self.current_epoch > struct_fit and self.structure.state_tensors() is None:
            raise RuntimeError("structure not fitted after its fit_epoch (resumed without structure_state?)")

    def _gather_training_mid_summaries(self, layer_idx: int):
        from caarma.components.session_shift_diffusion import extract_video_hash

        loader = self.data_component.embedding_loader(self.config.data, self.trainer.world_size, self.global_rank)
        modes = (self.features.training, self.encoder.training)
        self.features.eval()
        self.encoder.eval()
        summaries, labels, video_ids = [], [], []
        use_cuda_amp = self.device.type == "cuda"
        include_log_std = bool(getattr(self.generator, "affine_film", False))
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_cuda_amp):
            for batch in loader:
                feat = self.features(batch["waveform"].to(self.device, non_blocking=True))
                if include_log_std:
                    summaries.append(self.encoder.extract_mid_summary(feat, layer_idx, include_log_std=True).float())
                else:
                    summaries.append(self.encoder.extract_mid_summary(feat, layer_idx).float())
                labels.append(torch.as_tensor(batch["mapped_id"]).to(self.device))
                v_hashes = [extract_video_hash(p) for p in batch["path"]]
                video_ids.append(torch.tensor(v_hashes, dtype=torch.long, device=self.device))
        self.features.train(modes[0])
        self.encoder.train(modes[1])
        s_cat = torch.cat(summaries)
        y_cat = torch.cat(labels).long()
        v_cat = torch.cat(video_ids).long()
        if not torch.isfinite(s_cat).all():
            raise RuntimeError("non-finite mid-layer summaries")
        if dist.is_available() and dist.is_initialized():
            gathered = []
            for local in (s_cat.contiguous(), y_cat.contiguous(), v_cat.contiguous()):
                parts = [torch.empty_like(local) for _ in range(dist.get_world_size())]
                dist.all_gather(parts, local)
                gathered.append(torch.cat(parts))
            s_cat, y_cat, v_cat = gathered
        return s_cat, y_cat, v_cat

    def _fit_prepool_generator(self, summaries, labels, video_ids):
        start = time.time()
        distributed = dist.is_available() and dist.is_initialized()
        if self.trainer.is_global_zero:
            state, record = self.generator.fit_sessions(summaries, labels, video_ids)
            record.update({"epoch": self.current_epoch, "rows": int(len(summaries)),
                           "seconds": round(time.time() - start, 1)})
            print("GENERATOR_FIT " + json.dumps(record), flush=True)
            if self.run_dir is not None:
                (Path(self.run_dir) / f"generator_fit_epoch{self.current_epoch:02d}.json").write_text(
                    json.dumps(record)
                )
        else:
            state = self.generator.empty_state(self.encoder.embedding_dim, self.num_speakers, self.device)
        if distributed:
            for key in sorted(state):
                state[key] = state[key].to(self.device).contiguous()
                dist.broadcast(state[key], 0)
        self.generator.load_state(state)

    def _embed_training_set(self, include_video_ids: bool = False):
        from caarma.components.session_shift_diffusion import extract_video_hash

        loader = self.data_component.embedding_loader(self.config.data, self.trainer.world_size, self.global_rank)
        modes = (self.features.training, self.encoder.training)
        self.features.eval()
        self.encoder.eval()
        vectors, labels, video_ids = [], [], []
        use_cuda_amp = self.device.type == "cuda"
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_cuda_amp):
            for batch in loader:
                vectors.append(self.encoder(self.features(batch["waveform"].to(self.device, non_blocking=True))).float())
                labels.append(torch.as_tensor(batch["mapped_id"]).to(self.device))
                if include_video_ids:
                    v_hashes = [extract_video_hash(p) for p in batch["path"]]
                    video_ids.append(torch.tensor(v_hashes, dtype=torch.long, device=self.device))
        self.features.train(modes[0])
        self.encoder.train(modes[1])
        vectors, labels = torch.cat(vectors), torch.cat(labels).long()
        v_cat = torch.cat(video_ids).long() if include_video_ids else None
        if not torch.isfinite(vectors).all():
            raise RuntimeError("non-finite training embeddings")
        return torch.nn.functional.normalize(vectors, dim=1), labels, v_cat

    def _gather_training_embeddings(self, include_video_ids: bool = False):
        units, labels, video_ids = self._embed_training_set(include_video_ids=include_video_ids)
        directions = torch.nn.functional.normalize(self.loss.W.detach().float().t(), dim=1)
        distributed = dist.is_available() and dist.is_initialized()
        if distributed:
            tensors = [units, labels] + ([video_ids] if include_video_ids and video_ids is not None else [])
            gathered = []
            for local in tensors:
                local_c = local.contiguous()
                parts = [torch.empty_like(local_c) for _ in range(dist.get_world_size())]
                dist.all_gather(parts, local_c)
                gathered.append(torch.cat(parts))
            units, labels = gathered[0], gathered[1]
            if include_video_ids and len(gathered) == 3:
                video_ids = gathered[2]
        return units, labels, directions, video_ids

    def _fit_video_cluster_generator(self, units, labels, video_ids, directions):
        start = time.time()
        distributed = dist.is_available() and dist.is_initialized()
        if self.trainer.is_global_zero:
            state, record = self.generator.fit_clusters(units, labels, video_ids, directions)
            record.update({"epoch": self.current_epoch, "rows": int(len(units)),
                           "seconds": round(time.time() - start, 1)})
            print("GENERATOR_FIT " + json.dumps(record), flush=True)
            if self.run_dir is not None:
                (Path(self.run_dir) / f"generator_fit_epoch{self.current_epoch:02d}.json").write_text(
                    json.dumps(record)
                )
        else:
            state = self.generator.empty_state(directions.shape[1], directions.shape[0], self.device)
        if distributed:
            for key in sorted(state):
                state[key] = state[key].to(self.device).contiguous()
                dist.broadcast(state[key], 0)
        self.generator.load_state(state)

    def _fit_one_component(self, slot_name: str, component, units, labels, directions):
        start = time.time()
        distributed = dist.is_available() and dist.is_initialized()
        if self.trainer.is_global_zero:
            state, record = component.fit(units, labels, directions)
            record.update({"epoch": self.current_epoch, "rows": int(len(units)),
                           "seconds": round(time.time() - start, 1)})
            print(f"{slot_name.upper()}_FIT " + json.dumps(record), flush=True)
            if self.run_dir is not None:
                (Path(self.run_dir) / f"{slot_name}_fit_epoch{self.current_epoch:02d}.json").write_text(
                    json.dumps(record)
                )
        else:
            state = component.empty_state(directions.shape[1], directions.shape[0], self.device)
        if distributed:
            for key in sorted(state):
                state[key] = state[key].to(self.device).contiguous()
                dist.broadcast(state[key], 0)
        component.load_state(state)

    def on_train_epoch_end(self):
        summary = self.generator.epoch_summary()
        if summary is not None and self.trainer.is_global_zero:
            print("GENERATOR_STATS " + json.dumps({"epoch": self.current_epoch, **summary}), flush=True)
        # Automatically save an exact pre-epoch-16 branch checkpoint for clean multi-arm branching from B0.
        if (
            self.run_dir is not None
            and self.current_epoch == 15
            and bool(getattr(self.trainer, "checkpoint_callbacks", ()))
        ):
            ckpt_dir = Path(self.run_dir) / "checkpoints"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            self.trainer.save_checkpoint(str(ckpt_dir / "before_ep16.ckpt"))

    def on_save_checkpoint(self, checkpoint):
        struct_state = (
            self.structure.checkpoint_state() if hasattr(self.structure, "checkpoint_state") else None
        )
        checkpoint["caarma"] = {
            "run_hash": run_hash(self.config),
            "generator_name": self.config.generator.name,
            "structure_name": self.config.structure.name,
            "generator_state": self.generator.checkpoint_state(),
            "structure_state": struct_state,
            "rng_state": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch_cpu": torch.get_rng_state(),
                "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            },
            "epoch_eer_history": list(self._epoch_eer_history),
        }

    def on_load_checkpoint(self, checkpoint):
        meta = checkpoint.get("caarma") or {}
        gen_state = meta.get("generator_state")
        if gen_state is not None and meta.get("generator_name", self.config.generator.name) == self.config.generator.name:
            self.generator.restore_checkpoint_state(gen_state, self.device)
        struct_state = meta.get("structure_state")
        if (
            struct_state is not None
            and hasattr(self.structure, "restore_checkpoint_state")
            and meta.get("structure_name", self.config.structure.name) == self.config.structure.name
        ):
            self.structure.restore_checkpoint_state(struct_state, self.device)
        if meta.get("epoch_eer_history"):
            self._epoch_eer_history = list(meta["epoch_eer_history"])
        if meta.get("rng_state") is not None:
            self._pending_rng_state = meta["rng_state"]

    def configure_optimizers(self):
        o = self.config.optim
        params = [p for m in (self.encoder, self.loss, self.generator, self.structure) for p in m.parameters()]
        main = torch.optim.AdamW(params, lr=o.lr, weight_decay=o.weight_decay, betas=(0.9, 0.999))
        if not self.critic.active:
            return main
        return [main, self.critic.optimizer(o.weight_decay)]

    # ------------------------------------------------------------------ validation (3.11 + dual-track breakdown)
    def on_validation_epoch_start(self):
        self.index_mapping, self.eval_vectors, self.eval_durations = {}, [], {}

    def validation_step(self, batch, batch_idx):
        waveform = batch["waveform"]
        with torch.no_grad():
            x = self.features(waveform)
            self.encoder.eval()
            x = self.encoder(x)
        path = batch["path"][0]
        self.eval_vectors.append(x.detach().cpu().numpy()[0])
        self.index_mapping[path] = batch_idx
        sr = float(self.config.dataset.params.get("sample_rate", 16000))
        self.eval_durations[path] = float(waveform.shape[-1]) / sr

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
        from caarma.metrics import (
            breakdown_frr_at_threshold,
            eer_with_threshold,
            effective_rank,
            min_dcf,
            score_tail_stats,
        )
        if dist.is_available() and dist.is_initialized():
            n = dist.get_world_size()
            vectors, mappings, durations_parts = [None] * n, [None] * n, [None] * n
            dist.all_gather_object(vectors, self.eval_vectors)
            dist.all_gather_object(mappings, self.index_mapping)
            dist.all_gather_object(durations_parts, self.eval_durations)
            index_mapping, offset, eval_durations = {}, 0, {}
            for v, m, d in zip(vectors, mappings, durations_parts, strict=False):
                index_mapping.update({path: offset + i for path, i in m.items()})
                eval_durations.update(d)
                offset += len(v)
            eval_vectors = np.vstack(vectors)
        else:
            index_mapping, eval_vectors = self.index_mapping, np.vstack(self.eval_vectors)
            eval_durations = dict(self.eval_durations)
        eval_vectors = eval_vectors - np.mean(eval_vectors, axis=0)
        labels, scores = self._scores(index_mapping, eval_vectors)
        value, tau_eer = eer_with_threshold(labels, scores)
        dcf2, dcf3 = min_dcf(labels, scores, 0.01), min_dcf(labels, scores, 0.001)
        assert self.trials is not None
        breakdown = breakdown_frr_at_threshold(
            self.trials,
            scores,
            tau_eer,
            eval_root=self.config.data.eval_root,
            durations_sec=eval_durations,
        )
        erank_val = effective_rank(eval_vectors)
        tail_stats = score_tail_stats(labels, scores)
        summary = {
            "epoch": int(self.current_epoch),
            "eer": value * 100.0,
            "min_dcf_1e2": dcf2,
            "min_dcf_1e3": dcf3,
            "test_erank": erank_val,
            **tail_stats,
            **breakdown,
        }
        self._last_eval_summary = summary
        if not getattr(self.trainer, "sanity_checking", False):
            self._epoch_eer_history.append(summary)
        if self.trainer.is_global_zero:
            print(f"\nEPOCH_RESULT {json.dumps(summary)}")
        self.log("cosine_eer", value * 100, sync_dist=True)
        self.log("cosine_minDCF(10-2)", dcf2, sync_dist=True)
        self.log("cosine_minDCF(10-3)", dcf3, sync_dist=True)
        self.log("test_erank", erank_val, sync_dist=True)
        self.log("val_epoch", float(self.current_epoch), sync_dist=True)


def average_checkpoints(ckpt_paths: Sequence[str | Path], out_path: str | Path) -> dict:
    """Equal-weight SWA average over the floating-point tensors of the given checkpoints."""
    paths = [Path(p) for p in ckpt_paths]
    if not paths:
        raise ValueError("average_checkpoints requires at least one checkpoint path")
    loaded = [torch.load(p, map_location="cpu", weights_only=False) for p in paths]
    base_state = loaded[-1]["state_dict"]
    avg_state: dict = {}
    for key, ref in base_state.items():
        if torch.is_tensor(ref) and ref.is_floating_point():
            acc = torch.zeros_like(ref, dtype=torch.float64)
            for item in loaded:
                acc.add_(item["state_dict"][key].to(torch.float64))
            avg_state[key] = (acc / float(len(loaded))).to(ref.dtype)
        else:
            avg_state[key] = ref.clone() if torch.is_tensor(ref) else ref
    payload = {
        "state_dict": avg_state,
        "swa_sources": [str(p) for p in paths],
        "caarma": loaded[-1].get("caarma"),
    }
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out)
    return payload


def _prepare_branch_checkpoint(src_ckpt: str | Path, task: CaarmaTask, out_path: Path) -> tuple[str, str | None]:
    """Build a Lightning-resumable branch checkpoint from a parent arm (e.g. B0 epoch-15 -> GeoVirt/CenterLoss)."""
    ckpt = torch.load(src_ckpt, map_location="cpu", weights_only=False)
    parent_hash = (ckpt.get("caarma") or {}).get("run_hash")
    src_state = map_legacy_state_dict(ckpt["state_dict"])
    target_state = task.state_dict()
    merged_state = {}
    for key, tensor in target_state.items():
        if key in src_state and tuple(src_state[key].shape) == tuple(tensor.shape):
            merged_state[key] = src_state[key]
        else:
            merged_state[key] = tensor
    ckpt["state_dict"] = merged_state
    # Drop generator/structure-specific state when branching into a new arm so epoch-16 fit() runs cleanly,
    # while keeping optimizer states (if parameter count matches), epoch, global_step, and RNG states.
    caarma_meta = dict(ckpt.get("caarma") or {})
    caarma_meta["generator_state"] = None
    caarma_meta["structure_state"] = None
    caarma_meta["generator_name"] = task.config.generator.name
    caarma_meta["structure_name"] = task.config.structure.name
    ckpt["caarma"] = caarma_meta
    # If the branched arm adds new trainable parameters (e.g. critic or structure head), drop incompatible optimizer
    # states safely while preserving main weights, epoch, step, and RNG.
    new_opts = task.configure_optimizers()
    new_opt_list = list(new_opts) if isinstance(new_opts, (list, tuple)) else [new_opts]
    old_opt_states = ckpt.get("optimizer_states") or []
    compatible = len(old_opt_states) == len(new_opt_list)
    if compatible:
        for opt, old_st in zip(new_opt_list, old_opt_states, strict=False):
            new_groups = opt.param_groups
            old_groups = old_st.get("param_groups", [])
            if len(new_groups) != len(old_groups) or any(
                len(ng["params"]) != len(og["params"]) for ng, og in zip(new_groups, old_groups, strict=False)
            ):
                compatible = False
                break
    if not compatible:
        ckpt["optimizer_states"] = []
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, out_path)
    return str(out_path), parent_hash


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
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "resume_checkpoint": config.resume_checkpoint, "resume_mode": config.resume_mode}

    seed_everything(config.compute.seed, workers=True)
    task = CaarmaTask(config, num_speakers, trials=np.loadtxt(config.data.trial_path, str), run_dir=run_dir)
    datamodule = task.data_component.datamodule(config.data, seed=config.compute.seed)

    ckpt_path: str | None = None
    if config.resume_checkpoint:
        if config.resume_mode == "branch":
            ckpt_path, parent_hash = _prepare_branch_checkpoint(
                config.resume_checkpoint, task, run_dir / "checkpoints" / "_branch_init.ckpt"
            )
            meta["parent_run_hash"] = parent_hash
        else:
            ckpt_path = str(config.resume_checkpoint)
            raw_meta = torch.load(ckpt_path, map_location="cpu", weights_only=False).get("caarma") or {}
            meta["parent_run_hash"] = raw_meta.get("run_hash")
    elif config.init_checkpoint:
        state = torch.load(config.init_checkpoint, map_location="cpu", weights_only=False)["state_dict"]
        missing, unexpected = task.load_state_dict(map_legacy_state_dict(state), strict=False)
        print(f"INIT_CHECKPOINT {config.init_checkpoint} missing={len(missing)} unexpected={len(unexpected)}")

    if int(os.environ.get("LOCAL_RANK", "0")) == 0:
        (run_dir / "resolved_config.json").write_text(json.dumps(to_dict(config), indent=1, sort_keys=True))
        (run_dir / "run.json").write_text(json.dumps(meta, indent=1))
        print("RUN " + json.dumps(meta))

    smoke = smoke_steps > 0
    ckpt_dir = str(run_dir / "checkpoints")
    checkpoint = ModelCheckpoint(monitor="cosine_eer", save_top_k=config.output.save_top_k, mode="min",
                                 filename="{epoch}_{cosine_eer:.2f}", dirpath=ckpt_dir, save_last=True)
    last5_checkpoint = ModelCheckpoint(monitor="val_epoch", save_top_k=5, mode="max",
                                       filename="last5_e{epoch:02d}", dirpath=ckpt_dir, save_last=False)
    c = config.compute
    plugins = None
    if is_single_task_slurm_ddp(c.devices, c.num_nodes):
        from lightning_fabric.plugins.environments import LightningEnvironment

        plugins = [LightningEnvironment()]
    strategy = "auto"
    if c.devices * c.num_nodes > 1:
        sync_bn_reducer = DeferredBucketAllReduce() if c.sync_batchnorm else None
        strategy = DDPStrategy(
            find_unused_parameters=True, gradient_as_bucket_view=True, static_graph=False,
            ddp_comm_state=sync_bn_reducer,
            ddp_comm_hook=DeferredBucketAllReduce.reduce if sync_bn_reducer is not None else None,
        )
    max_epochs = (
        min(int(config.optim.epochs), int(config.optim.stop_after_epoch) + 1)
        if config.optim.stop_after_epoch is not None
        else int(config.optim.epochs)
    )
    trainer = Trainer(
        strategy=strategy,
        plugins=plugins,
        accelerator="gpu", devices=c.devices, num_nodes=c.num_nodes, max_epochs=max_epochs,
        logger=False, num_sanity_val_steps=0, sync_batchnorm=c.sync_batchnorm, precision=c.precision,
        callbacks=[] if smoke else [checkpoint, last5_checkpoint], enable_checkpointing=not smoke,
        default_root_dir=str(run_dir), reload_dataloaders_every_n_epochs=1, log_every_n_steps=25,
        check_val_every_n_epoch=int(config.optim.val_every_n_epochs),
        benchmark=True, deterministic=False, max_steps=smoke_steps if smoke else -1,
        limit_val_batches=0 if smoke else 1.0)
    trainer.fit(task, datamodule=datamodule, ckpt_path=ckpt_path)

    swa_path_str: str | None = None
    swa_summary: dict | None = None
    if not smoke:
        last5_paths = sorted(Path(ckpt_dir).glob("last5_e*.ckpt"))[-5:]
        if last5_paths:
            swa_path = Path(ckpt_dir) / "swa_last_5.ckpt"
            if trainer.is_global_zero:
                average_checkpoints(last5_paths, swa_path)
            if dist.is_available() and dist.is_initialized():
                dist.barrier()
            swa_payload = torch.load(swa_path, map_location="cpu", weights_only=False)
            task.load_state_dict(swa_payload["state_dict"], strict=True)
            task._last_eval_summary = None
            trainer.validate(task, datamodule=datamodule, verbose=False)
            swa_summary = task._last_eval_summary
            swa_path_str = str(swa_path)

    if trainer.is_global_zero and not smoke:
        best = checkpoint.best_model_score
        history = list(task._epoch_eer_history)
        # Drop the extra SWA validation append from epoch_history if present
        if swa_summary is not None and history and history[-1] is swa_summary:
            history = history[:-1]
        last5_eers = [row["eer"] for row in history[-5:]]
        avg_last_5 = float(sum(last5_eers) / len(last5_eers)) if last5_eers else None
        result = {
            **meta,
            "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "best_eer": None if best is None else float(best),
            "best_checkpoint": checkpoint.best_model_path,
            "avg_last_5_eer": avg_last_5,
            "swa_last_5_eer": None if swa_summary is None else float(swa_summary["eer"]),
            "swa_last_5_min_dcf_1e2": None if swa_summary is None else float(swa_summary["min_dcf_1e2"]),
            "swa_last_5_checkpoint": swa_path_str,
            "swa_last_5_breakdown": swa_summary,
            "epoch_history": history,
        }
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
