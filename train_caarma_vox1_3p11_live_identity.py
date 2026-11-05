"""From-scratch Vox1 3.11 recipe with synthetic identities placed against the live speaker centres (option A).

The from-scratch counterpart of train_caarma_vox1_3p11_placed_ft.py. Three arms share this entry:
  * none: real AM-Softmax only;
  * midpoint: + 0.5 x FixedIdentityLoss from epoch 16, identities unit(c_j + c_b) of the live centres;
  * placed: + 0.5 x FixedIdentityLoss from epoch 16, identities placed in 192-d against the live centres
    (criterion/live_identity_placement.py: the profile of an unseen speaker, the subspace share, separation).
The embedding space moves during training, so identities are rebuilt at the start of every epoch from 16 on, from
each speaker's mean unit embedding over the previous epoch (SpeakerCentreBank, all-reduced). Rank 0 places them and
broadcasts. Targets were measured at epoch 17 of the 3.11 control, the same recipe. Epochs 1-15 train the real loss
only, as the recipe's GAN pretraining phase does. Each epoch's centres and identities are saved for offline maps.
The ParamRepulsor map is not used in training (option B adds it).

Recipe: A1's (P x K 10 x 5, 4 GPUs, 16-mixed, AdamW lr 2e-3, 2000-step warmup, x0.5 from epoch index 16, 30
epochs, seed 42); no HuBERT-D. Validation, scoring and the fp32 check are the continued-training entry's.
"""

from argparse import ArgumentParser
import csv
import importlib.metadata
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from pytorch_lightning import seed_everything
from pytorch_lightning.callbacks import ModelCheckpoint

from criterion.amsoftmax_mix_gan import amsoftmax_gan
from criterion.fixed_identity_loss import FixedIdentityLoss
from criterion.live_identity_placement import (SpeakerCentreBank, midpoints, place_identities,
                                                placement_record)
from feature.build_feature import build_feature
from functions.dataset import load_audio
from functions.pk_sampler import DistributedPKSampler
from helper.config_utils import load_experiment_config
from model.model_build import build_model
from tools.audit_voxceleb_protocol import audit_protocol
import train_caarma_vox1_3p11_pk as pk
import train_caarma_vox1_3p11_placed_ft as ft
import train_paper_aligned as control

BRANCH = "exp/psc/vox1/live-identity-scratch-20261105"
SYNTHETIC_WEIGHT = 0.5
START_EPOCH = 15  # zero-based: identities from the 16th epoch on
TARGETS = ("data/placed_identities_20261105/live_placement_targets.npz",
           "44d122fc8d7792430efaade471ce59e55c43dc91c887e274560796272fd35719")
ARMS = ("none", "midpoint", "placed")
REFERENCE_CONFIG = "config_psc_vox1_3p11_pk10x5_all.yaml"
ALLOWED_DIFFERENCES = {"title", "experiment_branch", "method", "live_arm", "synthetic_loss_weight",
                       "placement_start_epoch", "placement_targets"}


def method_for(arm):
    return {
        "initialisation": "from scratch (seed 42), 3.11 recipe",
        "synthetic_identities": {"none": None, "midpoint": "unit(c_j + c_b) of the live centres",
                                 "placed": "placed in 192-d against the live centres (option A, no map)"}[arm],
        "synthetic_loss_weight": 0.0 if arm == "none" else SYNTHETIC_WEIGHT,
        "placement": None if arm == "none" else f"rebuilt at the start of every epoch from index {START_EPOCH}",
        "unchanged": "P x K 10 x 5 sampler, AdamW schedule, real AM-Softmax 0.2/30, 4 GPUs, 16-mixed, scoring",
        "removed": "HuBERT-D and the mixup synthetic loss",
    }


def expected_config(arm):
    return {"live_arm": arm, "experiment_branch": BRANCH, "method": method_for(arm),
            "synthetic_loss_weight": 0.0 if arm == "none" else SYNTHETIC_WEIGHT,
            "placement_start_epoch": START_EPOCH, "placement_targets": None if arm == "none" else TARGETS[0]}


def validate_config(config, reference):
    arm = config.get("live_arm")
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm!r}")
    wrong = {key: config.get(key) for key, value in expected_config(arm).items() if config.get(key) != value}
    if wrong:
        raise ValueError(f"Arm identity drift: {wrong}")
    drift = sorted(key for key in set(config) | set(reference)
                   if key not in ALLOWED_DIFFERENCES and config.get(key) != reference.get(key))
    if drift:
        raise ValueError(f"Drift from the A1 config: {drift}")


def load_targets(root=None):
    path = (Path(root) if root is not None else Path(__file__).resolve().parent) / TARGETS[0]
    if pk.sha256(path) != TARGETS[1]:
        raise RuntimeError(f"Placement targets changed: {path}")
    with np.load(str(path)) as data:
        return {"parents": torch.tensor(data["parents"], dtype=torch.long),
                "targets": torch.tensor(data["targets"]), "off_goal": torch.tensor(data["off_goal"]),
                "sep_max": float(data["sep_max"]), "share": float(data["subspace"]),
                "reference_loo": torch.tensor(data["reference_train_loo_profile"])}


class Task(ft.Task):
    """Real AM-Softmax with the control's schedule, plus identities rebuilt each epoch from the live centres."""

    def __init__(self, features, model, loss, config, targets=None):
        arm = config["live_arm"]
        speakers, dim = int(config["num_spk"]), int(config["embedding_dim"])
        identity = None
        if arm != "none":
            placeholder = F.normalize(torch.randn(speakers, dim, generator=torch.Generator().manual_seed(0)), dim=1)
            identity = FixedIdentityLoss(placeholder, torch.zeros(speakers, dim),
                                         config.get("am_margin", 0.2), config.get("am_scale", 30))
        super().__init__(features, model, loss, identity, dict(config, ft_arm=arm))
        self.arm = arm
        self.targets = targets
        self.start_epoch = int(config["placement_start_epoch"])
        self.bank = SpeakerCentreBank(speakers, dim)
        self.register_buffer("live_centres", torch.zeros(speakers, dim))
        self.register_buffer("placed_epoch", torch.tensor(-1))
        self.placement_dir = Path(config["save_dir"]).parent / "placement"
        if arm != "none" and (targets is None or len(targets["parents"]) != speakers):
            raise RuntimeError("Placement targets missing or of the wrong size")

    def configure_optimizers(self):
        return torch.optim.AdamW(list(self.model.parameters()) + list(self.loss.parameters()),
                                 lr=self.learning_rate, weight_decay=self.weight_decay, betas=(0.9, 0.999))

    def on_train_start(self):
        loader = self.trainer.train_dataloader
        if isinstance(loader, (list, tuple)):
            loader = loader[0]
        expected_world = int(self.config["devices"])
        if (self.trainer.world_size != expected_world or loader.batch_size != self.config["batch_size"]
                or not isinstance(loader.sampler, DistributedPKSampler) or self.global_step != 0
                or self.current_epoch != 0 or len(self.trainer.optimizers) != 1):
            raise RuntimeError("Unexpected from-scratch runtime")
        if expected_world == 4 and (self.device.type != "cuda" or len(loader.dataset) != pk.ROWS):
            raise RuntimeError("Unexpected four-GPU data shape")
        self.bank.to(self.device)
        print("LIVE_RUNTIME_START " + json.dumps({
            "rank": loader.sampler.rank, "world_size": self.trainer.world_size, "arm": self.arm,
            "batches": self.trainer.num_training_batches, "start_epoch": self.start_epoch}), flush=True)

    def on_train_batch_start(self, batch, batch_idx):
        # The control's pre-update learning rate: 2000-step warmup, x gamma from epoch index lr_decay_after_epoch.
        lr = control.optimizer_learning_rate(
            base_lr=self.learning_rate, update_step=int(self.global_step),
            warmup_steps=int(self.config.get("warmup_step", 2000)), current_epoch=self.current_epoch,
            decay_after_epoch=self.config.get("lr_decay_after_epoch"),
            decay_gamma=float(self.config.get("lr_decay_gamma", 1.0)))
        for group in self.trainer.optimizers[0].param_groups:
            group["lr"] = lr

    def on_train_epoch_start(self):
        if self.identity_loss is None or self.current_epoch < self.start_epoch:
            return
        centres = self.live_centres.float()
        identities = torch.empty_like(centres)
        if self.trainer.is_global_zero:
            t = {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in self.targets.items()}
            if self.arm == "placed":
                identities = place_identities(centres, t["parents"], t["targets"], t["off_goal"], t["sep_max"],
                                              t["share"], seed=self.current_epoch)
            else:
                identities = midpoints(centres, t["parents"])
            record = placement_record(identities, centres, t["parents"], t["reference_loo"])
            print("LIVE_PLACEMENT " + json.dumps({"epoch": self.current_epoch, "arm": self.arm, **record}), flush=True)
            self.placement_dir.mkdir(parents=True, exist_ok=True)
            np.savez(self.placement_dir / f"epoch_{self.current_epoch:02d}.npz",
                     centres=centres.cpu().numpy(), identities=identities.cpu().numpy())
        if dist.is_available() and dist.is_initialized():
            dist.broadcast(identities, 0)
        if not torch.isfinite(identities).all():
            raise RuntimeError("Non-finite identities")
        self.identity_loss.centres.copy_(identities)
        self.identity_loss.offsets.copy_(identities - centres)
        self.placed_epoch.fill_(self.current_epoch)

    def training_step(self, batch, batch_idx):
        label = batch["mapped_id"]
        embedding = self(batch["waveform"])
        self.bank.add(embedding, label)
        am_loss, acc, _ = self.loss(embedding, label)
        total = am_loss
        if self.identity_loss is not None and self.current_epoch >= self.start_epoch:
            if int(self.placed_epoch) != self.current_epoch:
                raise RuntimeError("Identities were not rebuilt for this epoch")
            syn_loss, _ = self.identity_loss(embedding, label)
            total = am_loss + self.synthetic_weight * syn_loss
            self.log("syn_loss", syn_loss, prog_bar=True, sync_dist=False)
        self.log("am_loss", am_loss, prog_bar=True, sync_dist=False)
        self.log("acc", acc, prog_bar=True, sync_dist=False)
        self.log("total_loss", total, prog_bar=True, sync_dist=False)
        self.log("model_learning_rate", self.trainer.optimizers[0].param_groups[0]["lr"], sync_dist=False)
        return total

    def on_train_epoch_end(self):
        centres, counts = self.bank.collect()
        self.live_centres.copy_(centres)
        if self.trainer.is_global_zero:
            print("LIVE_CENTRES " + json.dumps({"epoch": self.current_epoch, "min_count": int(counts.min()),
                                                "median_count": float(counts.median())}), flush=True)

    def on_save_checkpoint(self, checkpoint):
        checkpoint["method"] = method_for(self.arm)


def build_task(config, root=None):
    # Same construction order as the control: features, model, criterion.
    features = build_feature(config)
    model = build_model(config, "cuda" if torch.cuda.is_available() else "cpu")
    if (config.get("am_margin", 0.2), config.get("am_scale", 30)) != (0.2, 30):
        raise ValueError("AM-Softmax margin/scale must stay 0.2/30")
    criterion = amsoftmax_gan(config["embedding_dim"], config["num_spk"])
    targets = None if config["live_arm"] == "none" else load_targets(root)
    return Task(features, model, criterion, config, targets)


def runtime_probe(config, device="cuda"):
    """Placement on random unit centres, the bank, and a 16-mixed loss forward/backward on one P x K batch."""
    target = torch.device(device)
    seed_everything(42, workers=True)
    speakers = int(config["num_spk"])
    labels = torch.arange(pk.SPEAKERS_PER_BATCH, device=target).repeat_interleave(pk.UTTERANCES_PER_SPEAKER) * 100
    x = torch.randn(labels.numel(), 192, device=target, requires_grad=True)
    bank = SpeakerCentreBank(speakers, 192, target)
    bank.add(x, labels)
    if int(bank.counts.sum()) != labels.numel():
        raise RuntimeError("Centre bank miscounted")
    result = {"status": "PASS", "device": str(target), "arm": config["live_arm"]}
    real = amsoftmax_gan(192, speakers).to(target)
    with torch.autocast(device_type=target.type, dtype=torch.float16, enabled=target.type == "cuda"):
        total, _, _ = real(x, labels)
    if config["live_arm"] != "none":
        t = {k: v.to(target) if torch.is_tensor(v) else v for k, v in load_targets().items()}
        centres = F.normalize(torch.randn(speakers, 192, device=target), dim=1)
        z = (place_identities(centres, t["parents"], t["targets"], t["off_goal"], t["sep_max"], t["share"], steps=50)
             if config["live_arm"] == "placed" else midpoints(centres, t["parents"]))
        identity = FixedIdentityLoss(z, z - centres).to(target)
        with torch.autocast(device_type=target.type, dtype=torch.float16, enabled=target.type == "cuda"):
            syn, samples = identity(x, labels)
        total = total + SYNTHETIC_WEIGHT * syn
        result["samples_per_identity"] = samples.shape[0] / len(torch.unique(labels))
        if result["samples_per_identity"] != pk.UTTERANCES_PER_SPEAKER or not torch.isfinite(z).all():
            raise RuntimeError("Identity probe failed")
    total.float().backward()
    if not torch.isfinite(total) or x.grad is None or not torch.isfinite(x.grad).all():
        raise RuntimeError("Runtime probe failed")
    result["loss"] = float(total)
    print("LIVE_RUNTIME_PROBE " + json.dumps(result), flush=True)
    return result


def prepare(config, config_path, commit):
    out = Path(config["save_dir"]).parent
    if (out / "manifest.json").exists() or any(Path(config["save_dir"]).glob("*.ckpt")):
        raise FileExistsError(f"Refusing to overwrite {out}")
    report, errors = audit_protocol(Path(config["dataset"]), Path(config["trial_path"]),
                                    Path(config["root"]), check_all_train_files=False)
    if (errors or report["train_utterances"] != pk.ROWS or report["train_speakers"] != 1211
            or report["trials"] != 37720 or report["evaluation_utterances"] != 4715):
        raise ValueError(f"Unexpected Vox1 protocol: {report}; {errors}")
    with open(config["dataset"], newline="") as handle:
        rows = list(csv.DictReader(handle))
    waveform = load_audio(rows[0]["utt_paths"], 3)
    if tuple(waveform.shape) != (48000,) or not torch.isfinite(waveform).all():
        raise RuntimeError("Vox1 WAV decode/crop failed")
    input_hashes = {key: pk.sha256(config[key]) for key in pk.EXPECTED_INPUT_HASHES}
    if input_hashes != pk.EXPECTED_INPUT_HASHES:
        raise RuntimeError(f"Dataset/trial identity changed: {input_hashes}")
    run = {
        "status": "prepared", "job_id": os.environ.get("SLURM_JOB_ID"), "commit": commit, "branch": BRANCH,
        "config": config, "config_sha256": pk.sha256(config_path), "protocol": report,
        "input_hashes": input_hashes, "runtime_probe": runtime_probe(config, "cuda"),
        "initialization": {"policy": "from_scratch", "speaker_checkpoint": None},
        "placement_targets": None if config["live_arm"] == "none" else dict(zip(("path", "sha256"), TARGETS)),
        "method": method_for(config["live_arm"]), "full_control_job": ft.CONTROL_JOB,
        "versions": {name: importlib.metadata.version(name) for name in
                     ("torch", "torchaudio", "pytorch-lightning", "numpy")},
        "limitations": ["Single seed (42)", "No HuBERT-D (3.11 recipe otherwise)",
                        "Placement targets measured in the 3.11 epoch-17 space, applied from epoch 16",
                        "Live centres lag one epoch behind the encoder"],
    }
    pk.write_json(out / "manifest.json", run)
    print("PREPARED " + json.dumps(run, sort_keys=True, default=str), flush=True)


def cli_main():
    parser = ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    commit = pk.source_identity(args.expected_commit)
    config = load_experiment_config(args.config)
    validate_config(config, load_experiment_config(REFERENCE_CONFIG))
    if args.prepare_only:
        prepare(config, args.config, commit)
        return
    out = Path(config["save_dir"]).parent
    run = json.loads((out / "manifest.json").read_text())
    if run.get("status") != "prepared" or run.get("commit") != commit or run.get("config") != config:
        raise RuntimeError("Prepared identity changed")
    if any(Path(config["save_dir"]).glob("*.ckpt")):
        raise RuntimeError("Refusing to resume or overwrite an existing run")
    seed_everything(int(config.get("seed", 42)), workers=True)
    dataloader = pk.PKDataModule(config)
    task = build_task(config)
    callback = ModelCheckpoint(monitor="cosine_eer", save_top_k=3, mode="min", filename="{epoch}_{cosine_eer:.2f}",
                               dirpath=config["save_dir"], save_last=True)
    trainer = ft.trainer_for(config, out, callback)
    try:
        trainer.fit(task, datamodule=dataloader)
        if trainer.is_global_zero:
            best, last = ft.check_saved(callback.best_model_path), ft.check_saved(Path(config["save_dir"]) / "last.ckpt")
    except Exception as error:
        if trainer.is_global_zero:
            pk.write_json(out / "failure.json", {"status": "failed", "error": repr(error)})
        raise
    if trainer.is_global_zero:
        pk.write_json(out / "result_summary.json", {
            "status": "completed", "arm": config["live_arm"], "method": method_for(config["live_arm"]),
            "best_checkpoint": best, "last_checkpoint": last,
            "best_cosine_eer": float(callback.best_model_score) if callback.best_model_score is not None else None,
            "comparison_policy": "Best-epoch EER: placed vs midpoint (same weight), both vs none; Vox1-O only"})


if __name__ == "__main__":
    cli_main()
