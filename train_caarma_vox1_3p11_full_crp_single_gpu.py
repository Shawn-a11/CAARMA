"""Single-GPU CRP arm using the exact 3.11% paper-aligned schedule."""

from argparse import ArgumentParser
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import tempfile

import torch
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.strategies import DDPStrategy

from feature.build_feature import build_feature
from functions.dataset import load_audio, Evaluation_Dataset
from functions.loader import super_dataset
from helper.config_utils import load_experiment_config
from model.model_build import build_model
from tools.audit_voxceleb_protocol import audit_protocol
from tools.fresh_crp_loss import CRP, FreshCRPLoss
import train_paper_aligned as control

BRANCH = "exp/psc/vox1/3p11-full-crp-single-gpu"
CONTROL_JOB = "44709891"
ROWS = 148642
TRAIN_BATCHES = 744
EPOCHS = 30
EXPECTED_INPUT_HASHES = {
    "dataset": "82c52e15add8c46edb975df16f19152522013a096b011ea31d4e3fbdb9d99d6f",
    "trial_path": "303b2b657042a27bf465d4c8aa84e12765373cdc01046665241ccd5783bd5976",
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


def source_identity(expected_commit):
    repo_root = Path.cwd()
    marker = repo_root / ".caarma_commit"
    if marker.is_file():
        actual = marker.read_text(encoding="utf-8").strip()
        if actual != expected_commit:
            raise RuntimeError(f"Source commit mismatch: expected {expected_commit}, got {actual}")
        return actual
    try:
        actual = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError("Missing .caarma_commit and Git metadata") from error
    if actual != expected_commit:
        raise RuntimeError(f"Source commit mismatch: expected {expected_commit}, got {actual}")
    if dirty:
        raise RuntimeError(f"Staged repository is dirty:\n{dirty}")
    return actual


def validate_config(config):
    if config.get("experiment_branch") != BRANCH or config.get("crp") != CRP:
        raise ValueError("3.11 CRP recipe drift")
    expected = {
        "protocol": "vox1", "devices": 1, "num_nodes": 1,
        "sync_batchnorm": False, "num_spk": 1211, "batch_size": 200,
        "init_lr": 0.002, "discriminator_lr": 0.0002,
        "warmup_step": 2000, "lr_decay_after_epoch": 16,
        "lr_decay_gamma": 0.5, "weight_decay": 1e-7,
        "epochs": EPOCHS, "seed": 42, "precision": "16-mixed",
        "gan_schedule": "paired", "pretrain_epochs": 15,
        "pretrain_g_steps": 5,
        "budget": {"gpus": 1, "wall_hours": 20, "max_gpu_hours": 20, "storage_gb": 12},
    }
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"3.11 CRP recipe drift: {key}={config.get(key)!r}")
    if config.get("previous_full_result_job") != int(CONTROL_JOB):
        raise ValueError("The control reference must be Job 44709891")


def runtime_probe(device="cuda"):
    """Exercise CRP gradients, fresh source selection and state serialization."""
    target = torch.device(device)
    seed_everything(42, workers=True)
    loss = FreshCRPLoss(4, 8).to(target)
    labels = torch.arange(8, device=target)
    loss.state.rebuild_pairing(loss.W)
    loss.state.lifecycle_epoch = 1
    bank_labels = torch.arange(8).repeat(10)
    loss.state.update_bank(
        torch.randn(80, 4), bank_labels,
        [f"{int(s)}/bank-{i}" for i, s in enumerate(bank_labels)],
    )
    for visit in range(2):
        loss.zero_grad()
        loss.begin_batch([f"{i}/visit-{visit}" for i in range(8)])
        x = torch.randn(
            8, 4, device=target,
            dtype=torch.float16 if target.type == "cuda" else torch.float32,
            requires_grad=True,
        )
        with torch.autocast(
            device_type=target.type, dtype=torch.float16, enabled=target.type == "cuda"
        ):
            real, _, synthetic = loss(x, labels)
            syn, _, cached = loss(x, labels, flagSyn=True)
        if cached is not synthetic:
            raise RuntimeError("CRP real/synthetic calls did not share observations")
        (real + syn).backward()
        if not all(
            parameter.grad is not None and torch.isfinite(parameter.grad).all()
            for parameter in (loss.W, loss.W_syn)
        ):
            raise RuntimeError("CRP mixed-precision gradient probe failed")
        loss.end_batch(True)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "crp.ckpt"
        torch.save({"weights": loss.state_dict(), "crp": loss.state.state_dict()}, path)
        saved = torch.load(str(path), weights_only=True, mmap=True, map_location="cpu")
        restored = FreshCRPLoss(4, 8)
        restored.load_state_dict(saved["weights"], strict=True)
        restored.state.load_state_dict(saved["crp"])
        if restored.state.pair_source_history != loss.state.pair_source_history:
            raise RuntimeError("CRP source history did not survive serialization")
    result = {
        "status": "PASS", "device": str(target),
        "torch_version": str(torch.__version__),
        "gradient_and_cache": "PASS", "fresh_source_visits": 2,
        "checkpoint_roundtrip": "PASS",
    }
    print("CRP_RUNTIME_PROBE " + json.dumps(result), flush=True)
    return result


def prepare(config, config_path, commit):
    out = Path(config["save_dir"]).parent
    if (out / "manifest.json").exists() or any(Path(config["save_dir"]).glob("*.ckpt")):
        raise FileExistsError(f"Refusing to overwrite {out}")
    report, errors = audit_protocol(
        Path(config["dataset"]), Path(config["trial_path"]), Path(config["root"]),
        check_all_train_files=False,
    )
    if (
        errors or report["train_utterances"] != ROWS
        or report["train_speakers"] != 1211 or report["trials"] != 37720
        or report["evaluation_utterances"] != 4715
    ):
        raise ValueError(f"Unexpected Vox1 protocol: {report}; {errors}")
    with open(config["dataset"], newline="") as handle:
        sample = next(csv.DictReader(handle))["utt_paths"]
    waveform = load_audio(sample, 3)
    if tuple(waveform.shape) != (48000,) or not torch.isfinite(waveform).all():
        raise RuntimeError("Vox1 WAV decode/crop failed")
    input_hashes = {key: sha256(config[key]) for key in EXPECTED_INPUT_HASHES}
    if input_hashes != EXPECTED_INPUT_HASHES:
        raise RuntimeError(f"Dataset/trial identity changed: {input_hashes}")
    probe = runtime_probe("cuda")
    run = {
        "status": "prepared", "job_id": os.environ.get("SLURM_JOB_ID"),
        "commit": commit, "branch": BRANCH, "config": config,
        "config_sha256": sha256(config_path), "protocol": report,
        "input_hashes": input_hashes, "runtime_probe": probe,
        "initialization": {
            "policy": "from_scratch",
            "speaker_checkpoint": None,
            "control_reference_job": CONTROL_JOB,
        },
        "method": "Full CAARMA + professor-corrected persistent fresh-both CRP (R1)",
        "scientific_delta": "Only the persistent fresh-both CRP package is added to the 3.11 Full recipe",
        "source_policy": "fresh_both; one observation per identity visit; last four source IDs excluded",
        "budget": config["budget"],
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("torch", "torchaudio", "pytorch-lightning", "numpy", "transformers")
        },
        "limitations": [
            "Single-GPU physical batch 200 matches the historical global batch but not four-GPU ordering or BN topology",
            "The 3.11 control is historical; a same-seed no-CRP single-GPU control is needed for a causal gain claim",
            "Fresh source paths do not imply re-encoding detached memory-bank rows with current weights",
        ],
    }
    write_json(out / "manifest.json", run)
    print("PREPARED " + json.dumps(run, sort_keys=True), flush=True)


class Vox1DataModule(super_dataset):
    def val_dataloader(self):
        import numpy as np
        trials = np.loadtxt(self.config["trial_path"], str)
        paths = np.unique(np.concatenate((trials.T[1], trials.T[2])))
        return torch.utils.data.DataLoader(
            Evaluation_Dataset(paths, root=self.config["root"]),
            batch_size=1, shuffle=False, num_workers=self.config["num_workers"],
        )


class Task(control.Task):
    def on_train_start(self):
        loader = self.trainer.train_dataloader
        if isinstance(loader, (list, tuple)):
            loader = loader[0]
        if (
            self.device.type != "cuda" or self.trainer.world_size != 1
            or len(loader.dataset) != ROWS or loader.batch_size != 200
            or self.trainer.num_training_batches != TRAIN_BATCHES
            or self.global_step != 0 or self.current_epoch != 0
            or len(self.trainer.optimizers) != 2 or self.automatic_optimization
        ):
            raise RuntimeError("Unexpected 3.11 single-GPU CRP runtime")
        if not isinstance(self.loss, FreshCRPLoss) or self.loss_syn is not self.loss:
            raise RuntimeError("CRP must share the real and synthetic criterion")
        print(
            "CRP_RUNTIME_START "
            + json.dumps({
                "batch_size": loader.batch_size,
                "batches": self.trainer.num_training_batches,
                "world_size": self.trainer.world_size,
                "global_batch": 200,
            }),
            flush=True,
        )

    def on_train_epoch_start(self):
        self.loss.state.rebuild_pairing(self.loss.W)
        if self.loss.state.lifecycle_epoch != self.current_epoch:
            raise RuntimeError("CRP epoch clock drift")

    def training_step(self, batch, batch_idx):
        self.loss.begin_batch(batch.get("path"))
        before = int(self.main_update_count.item())
        result = super().training_step(batch, batch_idx)
        stats = self.loss.end_batch(int(self.main_update_count.item()) > before)
        if stats is not None:
            row = {
                "epoch_one_based": self.current_epoch + 1,
                "physical_step": self.global_step,
                "main_steps": int(self.main_update_count.item()),
                **stats,
            }
            with (self.output_dir / "crp_trace.jsonl").open("a") as handle:
                handle.write(json.dumps(row, default=int) + "\n")
        return result

    def on_save_checkpoint(self, checkpoint):
        checkpoint["fresh_crp_state"] = self.loss.state.state_dict()
        checkpoint["fresh_crp_bootstrap_fallbacks"] = self.loss.bootstrap_fallbacks

    def on_load_checkpoint(self, checkpoint):
        self.loss.state.load_state_dict(checkpoint["fresh_crp_state"])
        self.loss.bootstrap_fallbacks = int(checkpoint["fresh_crp_bootstrap_fallbacks"])


def finish(task, callback):
    last_path = task.output_dir / "checkpoints" / "last.ckpt"
    if not last_path.is_file():
        raise RuntimeError("Missing final last.ckpt")
    saved = torch.load(str(last_path), map_location="cpu", weights_only=True, mmap=True)
    state = saved.get("fresh_crp_state", {})
    if (
        saved.get("epoch") != EPOCHS - 1
        or state.get("source_policy") != "fresh_both"
        or state.get("lifecycle_epoch") != EPOCHS - 1
        or not state.get("created_pairs")
        or state.get("total_pair_visits", 0) <= 0
    ):
        raise RuntimeError("Incomplete 30-epoch CRP checkpoint")
    result = {
        "status": "completed", "method": "3.11 Full CAARMA + fresh-both CRP R1",
        "control_job": CONTROL_JOB,
        "best_checkpoint": callback.best_model_path,
        "last_checkpoint": str(last_path),
        "total_pair_visits": state["total_pair_visits"],
        "best_metric_source": "cosine_eer logged by the same Vox1-O evaluator",
        "comparison_policy": "Compare against a matched no-CRP single-GPU control before claiming CRP gain",
    }
    write_json(task.output_dir / "result_summary.json", result)
    print("COMPLETED " + json.dumps(result, sort_keys=True), flush=True)


def cli_main():
    parser = ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    commit = source_identity(args.expected_commit)
    config = load_experiment_config(args.config)
    validate_config(config)
    if args.prepare_only:
        prepare(config, args.config, commit)
        return
    out = Path(config["save_dir"]).parent
    run = json.loads((out / "manifest.json").read_text())
    if run.get("status") != "prepared" or run.get("commit") != commit or run.get("config") != config:
        raise RuntimeError("Prepared identity changed")
    if any(Path(config["save_dir"]).glob("*.ckpt")):
        raise RuntimeError("Refusing to resume or overwrite an existing run")
    seed_everything(config["seed"], workers=True)
    features = build_feature(config)
    model = build_model(config, "cpu")
    loss = FreshCRPLoss(
        config["embedding_dim"], config["num_spk"],
        config["am_margin"], config["am_scale"],
    )
    task = Task(
        features, model, loss, config,
        learning_rate=config["init_lr"],
        weight_decay=config["weight_decay"],
        batch_size=config["batch_size"],
        num_workers=config["num_workers"],
        max_epochs=config["epochs"],
        trial_path=config["trial_path"],
        warmup_step=config["warmup_step"],
    )
    task.output_dir = out
    task.run = run
    callback = ModelCheckpoint(
        dirpath=config["save_dir"], monitor="cosine_eer", mode="min",
        save_top_k=config["save_top_k"], save_last=True,
        filename="{epoch}_{cosine_eer:.2f}",
    )
    trainer = Trainer(
        accelerator="gpu", devices=1, num_nodes=1,
        strategy=DDPStrategy(find_unused_parameters=True, gradient_as_bucket_view=True),
        precision=config["precision"], sync_batchnorm=False,
        max_epochs=config["epochs"], num_sanity_val_steps=0,
        callbacks=[callback], logger=CSVLogger(str(out), name="metrics", version=0),
        default_root_dir=str(out), reload_dataloaders_every_n_epochs=1,
        accumulate_grad_batches=1, log_every_n_steps=25,
        benchmark=True, deterministic=False,
    )
    try:
        trainer.fit(task, datamodule=Vox1DataModule(config))
        finish(task, callback)
    except Exception as error:
        write_json(out / "failure.json", {"status": "failed", "error": repr(error)})
        raise


if __name__ == "__main__":
    cli_main()
