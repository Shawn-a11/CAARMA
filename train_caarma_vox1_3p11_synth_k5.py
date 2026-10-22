"""Vox1 3.11 Full CAARMA from scratch with more samples per synthetic class (K=5).

The control is Job 44709891 (train_paper_aligned.py, commit f602804). This
entry reuses that Task, HuBERT discriminator, schedule and source-dtype AMP
scoring unchanged. The only scientific change: each anchor is also mixed with
up to K-1 stored (detached) embeddings of its partner speaker, so every
synthetic class gets at least K samples once the per-speaker bank is warm
(K=1 is bitwise the original mixup). Because synthetic rows now exceed real
rows, the G step splits discriminator outputs at the synthetic count.
"""

from argparse import ArgumentParser
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess

import torch
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.strategies import DDPStrategy

from feature.build_feature import build_feature
from functions.dataset import load_audio
from functions.loader import super_dataset
from helper.config_utils import load_experiment_config
from model.model_build import build_model
from tools.audit_voxceleb_protocol import audit_protocol
from criterion.amsoftmax_mix_gan import amsoftmax_gan
from tools.paper_aligned_variable_synth import VariableSyntheticGStepMixin
import train_paper_aligned as control

BRANCH = "exp/psc/vox1/3p11-synth-k5-20261022"
CONTROL_JOB = 44709891
BASELINE_JOB = 44671054
ROWS = 148642
TRAIN_BATCHES = 744
EPOCHS = 30
SAMPLES_PER_CLASS = 5
REFERENCE_CONFIG = "config_psc_vox1_paper_aligned.yaml"
ALLOWED_DIFFERENCES = {"save_dir", "title", "experiment_branch", "full_control_job",
                       "mfa_baseline_job", "method", "synthetic_samples_per_class"}
METHOD = {
    "synthetic_samples_per_class": SAMPLES_PER_CLASS,
    "extra_samples": "anchor mixed with up to K-1 stored detached embeddings of its partner speaker",
    "bank": "per-speaker deque of the last K-1 detached embeddings, updated once per step (flagSyn call)",
    "g_step_split": "real/synthetic discriminator split at the synthetic count",
    "unchanged": "data sampling, HuBERT-D, schedule, losses, scoring",
}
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
    if (config.get("experiment_branch") != BRANCH or config.get("method") != METHOD
            or config.get("synthetic_samples_per_class") != SAMPLES_PER_CLASS):
        raise ValueError("Samples-per-class arm identity drift")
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


class Task(VariableSyntheticGStepMixin, control.Task):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if (not isinstance(self.loss, amsoftmax_gan) or self.loss_syn is not self.loss
                or self.loss.samples_per_class != SAMPLES_PER_CLASS):
            raise RuntimeError("Expected the shared K-samples-per-class criterion")
        if self.gan_schedule != "paired":
            raise RuntimeError("The bank update assumes one D and one G step per batch")
        self.synthetic_stats = {"rows": 0, "real": 0, "steps": 0}

    def on_train_start(self):
        loader = self.trainer.train_dataloader
        if isinstance(loader, (list, tuple)):
            loader = loader[0]
        expected_world = int(self.config["devices"])
        if (self.trainer.world_size != expected_world or loader.batch_size != self.config["batch_size"]
                or self.global_step != 0 or self.current_epoch != 0
                or len(self.trainer.optimizers) != 2 or self.automatic_optimization):
            raise RuntimeError("Unexpected samples-per-class runtime")
        if expected_world == 4 and (self.device.type != "cuda" or len(loader.dataset) != ROWS
                                    or self.trainer.num_training_batches != TRAIN_BATCHES):
            raise RuntimeError("Unexpected 3.11 four-GPU data shape")
        print("SYNTH_K_RUNTIME_START " + json.dumps({
            "world_size": self.trainer.world_size, "local_batch": loader.batch_size,
            "batches": self.trainer.num_training_batches, "samples_per_class": SAMPLES_PER_CLASS}), flush=True)

    def _g_step(self, opt_main, waveform, label, *args, **kwargs):
        result = super()._g_step(opt_main, waveform, label, *args, **kwargs)
        self.synthetic_stats["rows"] += int(self.loss.last_synthetic_rows)
        self.synthetic_stats["real"] += int(label.numel())
        self.synthetic_stats["steps"] += 1
        return result

    def on_train_epoch_end(self):
        stats, self.synthetic_stats = self.synthetic_stats, {"rows": 0, "real": 0, "steps": 0}
        if self.trainer.is_global_zero:
            print("SYNTH_K_EPOCH " + json.dumps({
                "epoch_one_based": self.current_epoch + 1, "steps": stats["steps"],
                "synthetic_rows_per_real": stats["rows"] / max(1, stats["real"]),
                "bank_speakers": len(self.loss.synthetic_bank)}), flush=True)

    def on_save_checkpoint(self, checkpoint):
        checkpoint["method"] = METHOD


def runtime_probe(device="cuda"):
    """Mixed-precision K-sample synthesis: bank warm-up, row counts, gradients."""
    target = torch.device(device)
    seed_everything(42, workers=True)
    loss = amsoftmax_gan(8, 6, samples_per_class=SAMPLES_PER_CLASS).to(target)
    labels = torch.tensor([0, 1, 2, 3, 4, 5], device=target)
    for _ in range(SAMPLES_PER_CLASS):
        loss(torch.randn(6, 8, device=target), labels, flagSyn=True)
    x = torch.randn(6, 8, device=target, requires_grad=True)
    with torch.autocast(device_type=target.type, dtype=torch.float16, enabled=target.type == "cuda"):
        syn_loss, _, synthetic = loss(x, labels, flagSyn=True)
    syn_loss.float().backward()
    if (synthetic.shape[0] != 6 * SAMPLES_PER_CLASS or x.grad is None
            or not torch.isfinite(x.grad).all()):
        raise RuntimeError("K-sample synthesis probe failed")
    result = {"status": "PASS", "device": str(target), "torch_version": str(torch.__version__),
              "synthetic_rows": int(synthetic.shape[0]), "real_rows": 6}
    print("SYNTH_K_RUNTIME_PROBE " + json.dumps(result), flush=True)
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
        sample = next(csv.DictReader(handle))["utt_paths"]
    waveform = load_audio(sample, 3)
    if tuple(waveform.shape) != (48000,) or not torch.isfinite(waveform).all():
        raise RuntimeError("Vox1 WAV decode/crop failed")
    input_hashes = {key: sha256(config[key]) for key in EXPECTED_INPUT_HASHES}
    if input_hashes != EXPECTED_INPUT_HASHES:
        raise RuntimeError(f"Dataset/trial identity changed: {input_hashes}")
    run = {
        "status": "prepared", "job_id": os.environ.get("SLURM_JOB_ID"), "commit": commit,
        "branch": BRANCH, "config": config, "config_sha256": sha256(config_path),
        "protocol": report, "input_hashes": input_hashes, "runtime_probe": runtime_probe("cuda"),
        "initialization": {"policy": "from_scratch", "speaker_checkpoint": None},
        "method": METHOD, "full_control_job": CONTROL_JOB, "mfa_baseline_job": BASELINE_JOB,
        "scientific_delta": "Only the number of samples per synthetic class changes (1 -> 5)",
        "versions": {name: importlib.metadata.version(name) for name in
                     ("torch", "torchaudio", "pytorch-lightning", "numpy", "transformers")},
        "limitations": ["Single seed (42), as for the historical control",
                        "Extra samples use stored embeddings from earlier steps (slightly stale)",
                        "Bank is rank-local and empty at start; extra samples appear once a partner has been seen"],
    }
    write_json(out / "manifest.json", run)
    print("PREPARED " + json.dumps(run, sort_keys=True, default=str), flush=True)


def build_task(config):
    features = build_feature(config)
    model = build_model(config, "cuda" if torch.cuda.is_available() else "cpu")
    criterion = amsoftmax_gan(config["embedding_dim"], config["num_spk"],
                              samples_per_class=config["synthetic_samples_per_class"])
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
    # Same construction order and Trainer as the 3.11 control cli_main.
    seed_everything(int(config.get("seed", 42)), workers=True)
    dataloader = super_dataset(config)
    task = build_task(config)
    callback = ModelCheckpoint(monitor="cosine_eer", save_top_k=3, mode="min",
                               filename="{epoch}_{cosine_eer:.2f}", dirpath=config["save_dir"],
                               save_last=True)
    trainer = Trainer(
        strategy=DDPStrategy(find_unused_parameters=True, gradient_as_bucket_view=True, static_graph=False),
        accelerator="gpu", devices=int(config["devices"]), max_epochs=config["epochs"], logger=False,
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
            "status": "completed", "method": METHOD, "full_control_job": CONTROL_JOB,
            "mfa_baseline_job": BASELINE_JOB, "best_checkpoint": callback.best_model_path,
            "best_cosine_eer": float(callback.best_model_score) if callback.best_model_score is not None else None,
            "last_checkpoint": str(Path(config["save_dir"]) / "last.ckpt"),
            "comparison_policy": "Report best, final and last-5 mean EER against 44709891 and 44671054"})


if __name__ == "__main__":
    cli_main()
