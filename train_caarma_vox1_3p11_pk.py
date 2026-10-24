"""Vox1 3.11 Full CAARMA from scratch with a P x K batch sampler (10 speakers x 5 utterances).

Option A from the 2026-10-22 meeting follow-up. The control is Job 44709891
(train_paper_aligned.py, commit f602804, best EER 3.11). Two arms share this entry:
  * "all" (A1): original mixup on P x K batches. All K anchors of a speaker mix
    with the same partner, so each synthetic class has K=5 fresh samples with
    gradients (vs. 1 sample in 98% of classes under the random sampler).
  * "first_per_speaker" (A0, control): same sampler, but only each speaker's
    first anchor is synthesised, so each synthetic class has 1 sample.
A1 vs A0 isolates samples per synthetic class under the same batch composition.
HuBERT-D, criterion, schedule, losses and source-dtype AMP scoring are the
control's. The G step splits discriminator outputs at the synthetic count
(A0 has 10 synthetic rows per 50 real rows).
"""

from argparse import ArgumentParser
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import torch
import torch.distributed as dist
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.strategies import DDPStrategy

from criterion.amsoftmax_mix_gan import amsoftmax_gan
from feature.build_feature import build_feature
from functions.dataset import Train_Dataset, load_audio
from functions.loader import super_dataset
from functions.pk_sampler import DistributedPKSampler
from helper.config_utils import load_experiment_config
from model.model_build import build_model
from tools.audit_voxceleb_protocol import audit_protocol
from tools.paper_aligned_variable_synth import VariableSyntheticGStepMixin
import train_paper_aligned as control

BRANCH = "exp/psc/vox1/3p11-pk10x5-20261024"
CONTROL_JOB = 44709891
BASELINE_JOB = 44671054
ROWS = 148642
EPOCHS = 30
SPEAKERS_PER_BATCH = 10
UTTERANCES_PER_SPEAKER = 5
ARMS = {"all": 5, "first_per_speaker": 1}  # anchor policy -> samples per synthetic class
REFERENCE_CONFIG = "config_psc_vox1_paper_aligned.yaml"
ALLOWED_DIFFERENCES = {"save_dir", "title", "experiment_branch", "full_control_job",
                       "mfa_baseline_job", "method", "sampler", "pk_speakers_per_batch",
                       "pk_utterances_per_speaker", "synthetic_anchor_policy"}
EXPECTED_INPUT_HASHES = {
    "dataset": "82c52e15add8c46edb975df16f19152522013a096b011ea31d4e3fbdb9d99d6f",
    "trial_path": "303b2b657042a27bf465d4c8aa84e12765373cdc01046665241ccd5783bd5976",
}


def method_for(policy):
    return {
        "sampler": f"pk {SPEAKERS_PER_BATCH} speakers x {UTTERANCES_PER_SPEAKER} utterances per local batch",
        "synthetic_anchor_policy": policy,
        "samples_per_synthetic_class": ARMS[policy],
        "g_step_split": "real/synthetic discriminator split at the synthetic count",
        "unchanged": "mixup partner rule, HuBERT-D, schedule, losses, scoring",
    }


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, payload):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n")
    temporary.replace(path)


def source_identity(expected_commit, root=None):
    # PSC stage writes an archive with .caarma_commit and no .git; accept either form.
    root = Path(root) if root is not None else Path(__file__).resolve().parent
    marker = root / ".caarma_commit"
    if marker.is_file():
        actual = marker.read_text(encoding="utf-8").strip()
        if actual != expected_commit:
            raise RuntimeError(f"Source commit mismatch: expected {expected_commit}, got {actual}")
        return actual
    try:
        actual = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True).strip()
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError("Missing .caarma_commit and Git metadata") from error
    if actual != expected_commit or dirty:
        raise RuntimeError("Expected the clean immutable source commit")
    return actual


def validate_config(config, reference):
    policy = config.get("synthetic_anchor_policy")
    if (config.get("experiment_branch") != BRANCH or policy not in ARMS
            or config.get("method") != method_for(policy) or config.get("sampler") != "pk"
            or config.get("pk_speakers_per_batch") != SPEAKERS_PER_BATCH
            or config.get("pk_utterances_per_speaker") != UTTERANCES_PER_SPEAKER):
        raise ValueError("P x K arm identity drift")
    if config.get("full_control_job") != CONTROL_JOB or config.get("mfa_baseline_job") != BASELINE_JOB:
        raise ValueError("Control references must be Jobs 44709891 and 44671054")
    drift = sorted(key for key in set(config) | set(reference)
                   if key not in ALLOWED_DIFFERENCES and config.get(key) != reference.get(key))
    if drift:
        raise ValueError(f"Scientific drift from the 3.11 control config: {drift}")
    for key, value in {"devices": 4, "batch_size": 50, "sync_batchnorm": False, "init_lr": 0.002,
                       "warmup_step": 2000, "lr_decay_after_epoch": 16, "epochs": EPOCHS,
                       "gan_schedule": "paired", "seed": 42, "precision": "16-mixed"}.items():
        if config.get(key) != value:
            raise ValueError(f"3.11 recipe drift: {key}={config.get(key)!r}")
    if config["batch_size"] != SPEAKERS_PER_BATCH * UTTERANCES_PER_SPEAKER:
        raise ValueError("Local batch must equal P x K")


class PKDataModule(super_dataset):
    """Control data module with only the training sampler replaced."""

    def train_dataloader(self):
        dataset = Train_Dataset(self.config["dataset"], self.config["second"],
                                do_augmentation=self.config["do_augmentation"], augmentation=None)
        distributed = dist.is_available() and dist.is_initialized()
        sampler = DistributedPKSampler(
            dataset.labels, self.config["pk_speakers_per_batch"], self.config["pk_utterances_per_speaker"],
            num_replicas=dist.get_world_size() if distributed else 1,
            rank=dist.get_rank() if distributed else 0, seed=int(self.config["seed"]))
        epoch = self.trainer.current_epoch if self.trainer is not None else 0
        sampler.set_epoch(epoch)
        return torch.utils.data.DataLoader(dataset, sampler=sampler, shuffle=False,
                                           num_workers=self.config["num_workers"],
                                           batch_size=self.config["batch_size"],
                                           pin_memory=True, drop_last=True)


class Task(VariableSyntheticGStepMixin, control.Task):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        policy = self.config["synthetic_anchor_policy"]
        if (not isinstance(self.loss, amsoftmax_gan) or self.loss_syn is not self.loss
                or self.loss.samples_per_class != 1 or self.loss.synthetic_anchor_policy != policy):
            raise RuntimeError("Expected the shared K=1 criterion with the arm anchor policy")
        if self.gan_schedule != "paired":
            raise RuntimeError("Expected the paired D/G schedule")
        self.pk_stats = self._empty_stats()

    @staticmethod
    def _empty_stats():
        return {"steps": 0, "real": 0, "synthetic": 0, "classes": 0, "speakers": 0, "bad_batches": 0}

    def on_train_start(self):
        loader = self.trainer.train_dataloader
        if isinstance(loader, (list, tuple)):
            loader = loader[0]
        expected_world = int(self.config["devices"])
        if (self.trainer.world_size != expected_world or loader.batch_size != self.config["batch_size"]
                or not isinstance(loader.sampler, DistributedPKSampler)
                or loader.sampler.num_replicas != expected_world
                or self.global_step != 0 or self.current_epoch != 0
                or len(self.trainer.optimizers) != 2 or self.automatic_optimization):
            raise RuntimeError("Unexpected P x K runtime")
        if expected_world == 4 and (self.device.type != "cuda" or len(loader.dataset) != ROWS):
            raise RuntimeError("Unexpected 3.11 four-GPU data shape")
        print("PK_RUNTIME_START " + json.dumps({
            "rank": loader.sampler.rank, "world_size": self.trainer.world_size,
            "local_batch": loader.batch_size, "batches": self.trainer.num_training_batches,
            "policy": self.config["synthetic_anchor_policy"]}), flush=True)

    def _g_step(self, opt_main, waveform, label, *args, **kwargs):
        result = super()._g_step(opt_main, waveform, label, *args, **kwargs)
        speakers, counts = np.unique(label.detach().cpu().numpy(), return_counts=True)
        stats = self.pk_stats
        stats["steps"] += 1
        stats["real"] += int(label.numel())
        stats["synthetic"] += int(self.loss.last_synthetic_rows)
        stats["classes"] += int(self.loss.last_synthetic_classes)
        stats["speakers"] += len(speakers)
        stats["bad_batches"] += int(len(speakers) != SPEAKERS_PER_BATCH
                                    or not np.all(counts == UTTERANCES_PER_SPEAKER))
        return result

    def on_train_epoch_end(self):
        stats, self.pk_stats = self.pk_stats, self._empty_stats()
        if self.trainer.is_global_zero:
            steps = max(1, stats["steps"])
            print("PK_EPOCH " + json.dumps({
                "epoch_one_based": self.current_epoch + 1, "steps": stats["steps"],
                "speakers_per_batch": stats["speakers"] / steps,
                "synthetic_rows_per_real": stats["synthetic"] / max(1, stats["real"]),
                "samples_per_synthetic_class": stats["synthetic"] / max(1, stats["classes"]),
                "non_pk_batches": stats["bad_batches"]}), flush=True)

    def on_save_checkpoint(self, checkpoint):
        checkpoint["method"] = method_for(self.config["synthetic_anchor_policy"])


def runtime_probe(policy, device="cuda"):
    """Mixed-precision synthesis on one P x K batch: rows, samples per class, gradients."""
    target = torch.device(device)
    seed_everything(42, workers=True)
    loss = amsoftmax_gan(8, 30, synthetic_anchor_policy=policy).to(target)
    labels = torch.arange(SPEAKERS_PER_BATCH, device=target).repeat_interleave(UTTERANCES_PER_SPEAKER)
    x = torch.randn(labels.numel(), 8, device=target, requires_grad=True)
    with torch.autocast(device_type=target.type, dtype=torch.float16, enabled=target.type == "cuda"):
        syn_loss, _, synthetic = loss(x, labels, flagSyn=True)
    syn_loss.float().backward()
    per_class = synthetic.shape[0] / loss.last_synthetic_classes
    if (per_class != ARMS[policy] or x.grad is None or not torch.isfinite(x.grad).all()
            or float(x.grad.abs().sum()) == 0.0):
        raise RuntimeError("P x K synthesis probe failed")
    result = {"status": "PASS", "device": str(target), "policy": policy,
              "synthetic_rows": int(synthetic.shape[0]), "samples_per_class": per_class}
    print("PK_RUNTIME_PROBE " + json.dumps(result), flush=True)
    return result


def prepare(config, config_path, commit):
    out = Path(config["save_dir"]).parent
    if (out / "manifest.json").exists() or any(Path(config["save_dir"]).glob("*.ckpt")):
        raise FileExistsError(f"Refusing to overwrite {out}")
    report, errors = audit_protocol(Path(config["dataset"]), Path(config["trial_path"]),
                                    Path(config["root"]), check_all_train_files=False)
    if (errors or report["train_utterances"] != ROWS or report["train_speakers"] != 1211
            or report["trials"] != 37720 or report["evaluation_utterances"] != 4715):
        raise ValueError(f"Unexpected Vox1 protocol: {report}; {errors}")
    with open(config["dataset"], newline="") as handle:
        rows = list(csv.DictReader(handle))
    waveform = load_audio(rows[0]["utt_paths"], 3)
    if tuple(waveform.shape) != (48000,) or not torch.isfinite(waveform).all():
        raise RuntimeError("Vox1 WAV decode/crop failed")
    input_hashes = {key: sha256(config[key]) for key in EXPECTED_INPUT_HASHES}
    if input_hashes != EXPECTED_INPUT_HASHES:
        raise RuntimeError(f"Dataset/trial identity changed: {input_hashes}")
    labels = np.array([int(row["utt_spk_int_labels"]) for row in rows])
    per_rank = [len(DistributedPKSampler(labels, SPEAKERS_PER_BATCH, UTTERANCES_PER_SPEAKER,
                                         num_replicas=4, rank=r, seed=int(config["seed"])).rank_batches())
                for r in range(4)]
    if len(set(per_rank)) != 1 or per_rank[0] < 700:
        raise RuntimeError(f"Unexpected P x K batches per rank: {per_rank}")
    policy = config["synthetic_anchor_policy"]
    run = {
        "status": "prepared", "job_id": os.environ.get("SLURM_JOB_ID"), "commit": commit,
        "branch": BRANCH, "config": config, "config_sha256": sha256(config_path),
        "protocol": report, "input_hashes": input_hashes, "runtime_probe": runtime_probe(policy, "cuda"),
        "pk_batches_per_rank_epoch0": per_rank[0],
        "initialization": {"policy": "from_scratch", "speaker_checkpoint": None},
        "method": method_for(policy), "full_control_job": CONTROL_JOB, "mfa_baseline_job": BASELINE_JOB,
        "scientific_delta": ("Batch sampler 10 speakers x 5 utterances per local batch; "
                             f"synthetic anchor policy {policy} ({ARMS[policy]} sample(s) per synthetic class)"),
        "versions": {name: importlib.metadata.version(name) for name in
                     ("torch", "torchaudio", "pytorch-lightning", "numpy", "transformers")},
        "limitations": ["Single seed (42), as for the historical control",
                        "Per epoch each speaker's last (n mod 5) utterances are left out; they rotate between epochs",
                        "About 1.7% fewer steps per epoch than the random sampler (731 vs 744 per rank)"],
    }
    write_json(out / "manifest.json", run)
    print("PREPARED " + json.dumps(run, sort_keys=True, default=str), flush=True)


def build_task(config):
    # Same construction order as the control cli_main: features, model, criterion.
    features = build_feature(config)
    model = build_model(config, "cuda" if torch.cuda.is_available() else "cpu")
    # Defaults margin 0.2 / scale 30 equal the config (am_margin / am_scale); same call as the K=5 arm.
    if (config.get("am_margin", 0.2), config.get("am_scale", 30)) != (0.2, 30):
        raise ValueError("AM-Softmax margin/scale must stay 0.2/30")
    criterion = amsoftmax_gan(config["embedding_dim"], config["num_spk"],
                              synthetic_anchor_policy=config["synthetic_anchor_policy"])
    return Task(features, model, criterion, config, learning_rate=config["init_lr"],
                weight_decay=config["weight_decay"], batch_size=config["batch_size"],
                num_workers=config["num_workers"], max_epochs=config["epochs"],
                trial_path=config["trial_path"], warmup_step=config["warmup_step"])


def cli_main():
    parser = ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    commit = source_identity(args.expected_commit)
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
    # Same construction order and Trainer as the 3.11 control cli_main; only the
    # training sampler (data module) and the CSV logger differ.
    seed_everything(int(config.get("seed", 42)), workers=True)
    dataloader = PKDataModule(config)
    task = build_task(config)
    callback = ModelCheckpoint(monitor="cosine_eer", save_top_k=3, mode="min",
                               filename="{epoch}_{cosine_eer:.2f}", dirpath=config["save_dir"],
                               save_last=True)
    trainer = Trainer(
        strategy=DDPStrategy(find_unused_parameters=True, gradient_as_bucket_view=True, static_graph=False),
        accelerator="gpu", devices=int(config["devices"]), max_epochs=config["epochs"],
        logger=CSVLogger(str(out), name="metrics", version=0),
        num_sanity_val_steps=0, sync_batchnorm=bool(config.get("sync_batchnorm", False)),
        precision="16-mixed", callbacks=[callback], enable_checkpointing=True,
        default_root_dir=config["save_dir"], reload_dataloaders_every_n_epochs=1,
        accumulate_grad_batches=1, log_every_n_steps=25, benchmark=True, deterministic=False,
        limit_val_batches=1.0)
    try:
        trainer.fit(task, datamodule=dataloader)
    except Exception as error:
        if trainer.is_global_zero:
            write_json(out / "failure.json", {"status": "failed", "error": repr(error)})
        raise
    if trainer.is_global_zero:
        write_json(out / "result_summary.json", {
            "status": "completed", "method": method_for(config["synthetic_anchor_policy"]),
            "full_control_job": CONTROL_JOB, "mfa_baseline_job": BASELINE_JOB,
            "best_checkpoint": callback.best_model_path,
            "best_cosine_eer": float(callback.best_model_score) if callback.best_model_score is not None else None,
            "last_checkpoint": str(Path(config["save_dir"]) / "last.ckpt"),
            "comparison_policy": "Decide by best-epoch EER: A1 (all) vs A0 (first_per_speaker), both vs 44709891"})


if __name__ == "__main__":
    cli_main()
