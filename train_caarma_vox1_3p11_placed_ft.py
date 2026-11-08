"""Continued training from the Vox1 3.11 CAARMA checkpoint: placed vs midpoint synthetic identities.

Question: with the same raised synthetic-loss weight, do synthetic identities placed like real unseen speakers
(cosine 0.48 to the nearer parent) lower EER more than CAARMA midpoints (0.80)? Three arms share this entry:
  * none: continued training with the real AM-Softmax only (what the extra epochs alone do);
  * midpoint: + 0.5 x FixedIdentityLoss with midpoint identities unit(c_a + c_b);
  * placed: + 0.5 x FixedIdentityLoss with identities placed through the ParamRepulsor map (v2, all speakers);
  * placed_shaped: the placed arm's identities, + 0.5 x ShapedIdentityLoss: samples are rotated to the identity and
    given the spread and direction of real unseen speakers' clusters (offline calibration on Vox1-O, held-out PASS).
midpoint and placed differ only in the identity file; placed_shaped differs from placed only in how a sample is
built. The midpoint and placed files come from tools/param_map_identities.py
--all-speakers (main checkout, results_psc/param_map_20261105) on the embeddings of the same checkpoint.

Initialisation: epoch-17 checkpoint of the 3.11 control (best EER 3.11), features, encoder and real classifier
weights, plus the main AdamW state. The epoch-17 learning rate of the 3.11 schedule (2e-3 x 0.5) is kept constant
for 10 epochs. No HuBERT-D: its lambda sits at the 1e-4 floor from about epoch 10 in the 3.11 run. Sampler, batch,
precision, DDP shape, validation and scoring are A1's (P x K 10 x 5, 4 GPUs, 16-mixed, source-dtype scoring).
Before training, the loaded model is validated once; it must give 3.11 +- 0.05, or the job stops.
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
from pytorch_lightning import LightningModule, Trainer, seed_everything
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.strategies import DDPStrategy
from torch.optim import AdamW

from criterion.amsoftmax_mix_gan import amsoftmax_gan
from criterion.fixed_identity_loss import FixedIdentityLoss
from criterion.shaped_identity_loss import ShapedIdentityLoss
from feature.build_feature import build_feature
from functions.dataset import load_audio
from functions.pk_sampler import DistributedPKSampler
from helper.config_utils import load_experiment_config
from model.model_build import build_model
from tools.audit_voxceleb_protocol import audit_protocol
import train_caarma_vox1_3p11_pk as pk
import train_paper_aligned as control

BRANCH = "exp/psc/vox1/placed-shaped-ft-20261107"
CONTROL_JOB = 44709891
EPOCHS = 10
LEARNING_RATE = 0.001
SYNTHETIC_WEIGHT = 0.5
INIT_CHECKPOINT = ("/ocean/projects/cis220031p/sge2/caarma_runs/table2_id6_full309_lr2e3_decay_e16/"
                   "checkpoints/epoch=17_cosine_eer=3.11.ckpt")
INIT_SHA256 = "95f0bab583001e6b41e355306421b817060c1cd3bb7c65f4cc077ece973fd22f"
INIT_EPOCH, INIT_STEP, INIT_EER, INIT_TOLERANCE = 17, 26784, 3.11, 0.05
IDENTITY_FILES = {
    "midpoint": ("data/placed_identities_20261105/identities_midpoint.npz",
                 "c208485dd9a98911b993d268c82dd9d492109529a6cff884d2cc1b7ce9ba8dc0"),
    "placed": ("data/placed_identities_20261105/identities_placed.npz",
               "9145b673e96c966711d880d9d2d7813a7f36181f35ee8dafe2759d023d0722a2"),
    "placed_shaped": ("data/placed_identities_20261107/identities_placed_shaped.npz",
                      "c95aa32f201f27864d9fad741444297e006ff6f77a4db4c8850ceab60ac61796"),
}
# tools/shaped_cluster_generator.py (main checkout): chosen on 20 Vox1-O speakers, PASS on the other 20.
SHAPED = {"gamma": 1.12, "sigma": 0.05, "beta": 0.25}
ARMS = ("none", "midpoint", "placed", "placed_shaped")
REFERENCE_CONFIG = "config_psc_vox1_3p11_pk10x5_all.yaml"
ALLOWED_DIFFERENCES = {"title", "experiment_branch", "method", "epochs", "init_lr", "warmup_step",
                       "lr_decay_after_epoch", "ft_arm", "synthetic_loss_weight", "identity_file",
                       "init_checkpoint", "cluster_generator"}
INIT_NAME = "init_slim.pt"


def method_for(arm):
    return {
        "initialisation": f"3.11 control checkpoint, epoch {INIT_EPOCH}, encoder + classifier + main AdamW state",
        "schedule": f"{EPOCHS} epochs at constant lr {LEARNING_RATE}, no warmup",
        "synthetic_identities": {"none": None, "midpoint": "unit(c_a + c_b)",
                                 "placed": "ParamRepulsor map v2, profile of an unseen speaker",
                                 "placed_shaped": "ParamRepulsor map v2 (placed arm's identities), shaped clusters: "
                                                  "rotate, spread 1.12, unequal widths 0.05, toward neighbours 0.25"}[arm],
        "synthetic_loss_weight": 0.0 if arm == "none" else SYNTHETIC_WEIGHT,
        "unchanged": "P x K 10 x 5 sampler, real AM-Softmax 0.2/30, 4 GPUs, 16-mixed, scoring",
        "removed": "HuBERT-D and the mixup synthetic loss",
    }


def expected_config(arm):
    return {"ft_arm": arm, "experiment_branch": BRANCH, "method": method_for(arm), "epochs": EPOCHS,
            "init_lr": LEARNING_RATE, "warmup_step": 0, "lr_decay_after_epoch": None,
            "synthetic_loss_weight": 0.0 if arm == "none" else SYNTHETIC_WEIGHT,
            "identity_file": IDENTITY_FILES[arm][0] if arm in IDENTITY_FILES else None,
            "init_checkpoint": INIT_CHECKPOINT,
            "cluster_generator": SHAPED if arm == "placed_shaped" else None}


def validate_config(config, reference):
    arm = config.get("ft_arm")
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm!r}")
    wrong = {key: config.get(key) for key, value in expected_config(arm).items() if config.get(key) != value}
    if wrong:
        raise ValueError(f"Arm identity drift: {wrong}")
    drift = sorted(key for key in set(config) | set(reference)
                   if key not in ALLOWED_DIFFERENCES and config.get(key) != reference.get(key))
    if drift:
        raise ValueError(f"Drift from the A1 config: {drift}")


def identity_loss_for(config, root=None):
    arm = config["ft_arm"]
    if arm == "none":
        return None
    path, digest = IDENTITY_FILES[arm]
    path = (Path(root) if root is not None else Path(__file__).resolve().parent) / path
    if pk.sha256(path) != digest:
        raise RuntimeError(f"Identity file changed: {path}")
    if arm == "placed_shaped":
        loss = ShapedIdentityLoss.from_file(path, **SHAPED, margin=config.get("am_margin", 0.2),
                                            scale=config.get("am_scale", 30))
    else:
        loss = FixedIdentityLoss.from_file(path, config.get("am_margin", 0.2), config.get("am_scale", 30))
    if len(loss.centres) != int(config["num_spk"]):
        raise RuntimeError("One identity per training speaker expected")
    return loss


class Task(control.Task):
    """Real AM-Softmax plus an optional fixed-identity loss; validation and scoring are the control's."""

    def __init__(self, features, model, loss, identity_loss, config):
        LightningModule.__init__(self)
        self.features = features
        self.model = model
        self.loss = loss
        self.identity_loss = identity_loss
        self.config = config
        self.trials = np.loadtxt(config["trial_path"], str)
        self.learning_rate = float(config["init_lr"])
        self.weight_decay = float(config["weight_decay"])
        self.synthetic_weight = float(config["synthetic_loss_weight"])
        self.init_optimizer_state = None
        self.automatic_optimization = True
        if (identity_loss is None) != (self.synthetic_weight == 0.0):
            raise RuntimeError("Synthetic weight and identity loss disagree")

    def configure_optimizers(self):
        # Same parameter list, order and AdamW settings as the control's embedding optimizer.
        return AdamW(list(self.model.parameters()) + list(self.loss.parameters()), lr=self.learning_rate,
                     weight_decay=self.weight_decay, betas=(0.9, 0.999))

    def load_optimizer_state(self, optimizer):
        state = self.init_optimizer_state
        params = optimizer.param_groups[0]["params"]
        saved = state["param_groups"][0]["params"]
        if len(state["param_groups"]) != 1 or len(saved) != len(params):
            raise RuntimeError(f"Optimizer layout differs: {len(saved)} saved vs {len(params)} parameters")
        for index, param in zip(saved, params):
            moment = state["state"].get(index, {}).get("exp_avg")
            if moment is None or moment.shape != param.shape:
                raise RuntimeError(f"Optimizer state does not match parameter {index}")
        optimizer.load_state_dict(state)
        for group in optimizer.param_groups:
            group["lr"] = self.learning_rate
        return {"parameters": len(params), "lr": self.learning_rate,
                "step": float(next(iter(optimizer.state.values()))["step"])}

    def on_train_start(self):
        loader = self.trainer.train_dataloader
        if isinstance(loader, (list, tuple)):
            loader = loader[0]
        expected_world = int(self.config["devices"])
        if (self.trainer.world_size != expected_world or loader.batch_size != self.config["batch_size"]
                or not isinstance(loader.sampler, DistributedPKSampler) or self.global_step != 0
                or len(self.trainer.optimizers) != 1 or self.init_optimizer_state is None):
            raise RuntimeError("Unexpected continued-training runtime")
        if expected_world == 4 and (self.device.type != "cuda" or len(loader.dataset) != pk.ROWS):
            raise RuntimeError("Unexpected four-GPU data shape")
        record = self.load_optimizer_state(self.trainer.optimizers[0])
        print("FT_RUNTIME_START " + json.dumps({
            "rank": loader.sampler.rank, "world_size": self.trainer.world_size, "arm": self.config["ft_arm"],
            "batches": self.trainer.num_training_batches, "optimizer": record}), flush=True)

    def training_step(self, batch, batch_idx):
        label = batch["mapped_id"]
        embedding = self(batch["waveform"])
        am_loss, acc, _ = self.loss(embedding, label)
        total = am_loss
        if self.identity_loss is not None:
            syn_loss, _ = self.identity_loss(embedding, label)
            total = am_loss + self.synthetic_weight * syn_loss
            self.log("syn_loss", syn_loss, prog_bar=True, sync_dist=False)
        self.log("am_loss", am_loss, prog_bar=True, sync_dist=False)
        self.log("acc", acc, prog_bar=True, sync_dist=False)
        self.log("total_loss", total, prog_bar=True, sync_dist=False)
        return total

    def on_validation_epoch_end(self):
        # Source AMP scoring first (cosine_eer, the protocol metric), then the same embeddings in float64: fp16
        # centred norms above about 256 overflow and the source scorer then returns a silent 0 (ledger: 49935204,
        # 45872016, 45872018). Selection stays on cosine_eer; the fp32 EER and the overflow count are logged beside it.
        super().on_validation_epoch_end()
        vectors, mapping = self.eval_vectors, self.index_mapping
        if dist.is_available() and dist.is_initialized():
            all_vectors, all_mappings = [None] * dist.get_world_size(), [None] * dist.get_world_size()
            dist.all_gather_object(all_vectors, vectors)
            dist.all_gather_object(all_mappings, mapping)
            mapping, offset = {}, 0
            for rank_vectors, rank_mapping in zip(all_vectors, all_mappings):
                mapping.update({path: offset + index for path, index in rank_mapping.items()})
                offset += len(rank_vectors)
            vectors = [vector for rank_vectors in all_vectors for vector in rank_vectors]
        record = self.fp32_check(np.vstack(vectors), mapping)
        self.log("cosine_eer_fp32", record["cosine_eer_fp32"], sync_dist=True)
        self.log("fp16_norm_overflow", float(record["fp16_norm_overflow"]), sync_dist=True)
        if self.trainer.is_global_zero:
            print("FT_VALIDATION " + json.dumps({"epoch": self.current_epoch, **record}), flush=True)

    def fp32_check(self, raw, mapping):
        with np.errstate(over="ignore", invalid="ignore"):
            overflow = int((~np.isfinite(np.linalg.norm(raw - np.mean(raw, axis=0), axis=1))).sum())
        wide = raw.astype(np.float64)
        labels, scores = self.similarity_score(self.trials, mapping, wide - wide.mean(axis=0))
        eer, _ = self.compute_eer(labels, scores)
        return {"dtype": str(raw.dtype), "cosine_eer_fp32": eer * 100, "fp16_norm_overflow": overflow}

    def on_save_checkpoint(self, checkpoint):
        checkpoint["method"] = method_for(self.config["ft_arm"])


def build_task(config, root=None):
    # Same construction order as the control: features, model, criterion.
    features = build_feature(config)
    model = build_model(config, "cuda" if torch.cuda.is_available() else "cpu")
    if (config.get("am_margin", 0.2), config.get("am_scale", 30)) != (0.2, 30):
        raise ValueError("AM-Softmax margin/scale must stay 0.2/30")
    criterion = amsoftmax_gan(config["embedding_dim"], config["num_spk"])
    return Task(features, model, criterion, identity_loss_for(config, root), config)


def slim_init(checkpoint, task):
    """Encoder, features, real classifier and main AdamW state of the 3.11 checkpoint, checked against task."""
    state = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    weights = {key: value for key, value in state["state_dict"].items()
               if key.startswith(("features.", "model.")) or key == "loss.W"}
    if (state.get("epoch") != INIT_EPOCH or state.get("global_step") != INIT_STEP
            or tuple(weights["loss.W"].shape) != tuple(task.loss.W.shape)):
        raise RuntimeError(f"Unexpected checkpoint: epoch {state.get('epoch')}, step {state.get('global_step')}")
    own = {key for key in task.state_dict() if key.startswith(("features.", "model.", "loss."))}
    if set(weights) != own:
        raise RuntimeError(f"Weight keys differ: {sorted(set(weights) ^ own)[:10]}")
    optimizer = state["optimizer_states"][0]
    expected = len(list(task.model.parameters())) + len(list(task.loss.parameters()))
    if len(optimizer["param_groups"][0]["params"]) != expected:
        raise RuntimeError("First optimizer state is not the embedding optimizer")
    return {"state_dict": weights, "optimizer": optimizer,
            "source": {"path": str(checkpoint), "epoch": INIT_EPOCH, "global_step": INIT_STEP}}


def apply_init(task, init):
    missing, unexpected = task.load_state_dict(init["state_dict"], strict=False)
    missing = [key for key in missing if key.startswith(("features.", "model.", "loss."))]
    if missing or unexpected:
        raise RuntimeError(f"Initialisation mismatch: missing {missing[:5]}, unexpected {unexpected[:5]}")
    task.init_optimizer_state = init["optimizer"]


def runtime_probe(config, device="cuda"):
    """16-mixed forward/backward of the arm's losses on one P x K batch of random embeddings."""
    target = torch.device(device)
    seed_everything(42, workers=True)
    labels = torch.arange(pk.SPEAKERS_PER_BATCH, device=target).repeat_interleave(pk.UTTERANCES_PER_SPEAKER) * 100
    x = torch.randn(labels.numel(), 192, device=target, requires_grad=True)
    real = amsoftmax_gan(192, int(config["num_spk"])).to(target)
    identity = identity_loss_for(config)
    with torch.autocast(device_type=target.type, dtype=torch.float16, enabled=target.type == "cuda"):
        total, _, _ = real(x, labels)
        if identity is not None:
            syn, samples = identity.to(target)(x, labels)
            total = total + SYNTHETIC_WEIGHT * syn
            per_class = samples.shape[0] / len(torch.unique(labels))
            if per_class != pk.UTTERANCES_PER_SPEAKER:
                raise RuntimeError("Expected five samples per synthetic identity")
    total.float().backward()
    if not torch.isfinite(total) or x.grad is None or not torch.isfinite(x.grad).all():
        raise RuntimeError("Runtime probe failed")
    result = {"status": "PASS", "device": str(target), "arm": config["ft_arm"], "loss": float(total)}
    print("FT_RUNTIME_PROBE " + json.dumps(result), flush=True)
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
    if pk.sha256(INIT_CHECKPOINT) != INIT_SHA256:
        raise RuntimeError("3.11 checkpoint changed")
    init = slim_init(INIT_CHECKPOINT, build_task(config))
    torch.save(init, str(out / INIT_NAME))
    run = {
        "status": "prepared", "job_id": os.environ.get("SLURM_JOB_ID"), "commit": commit, "branch": BRANCH,
        "config": config, "config_sha256": pk.sha256(config_path), "protocol": report,
        "input_hashes": input_hashes, "runtime_probe": runtime_probe(config, "cuda"),
        "initialization": {"checkpoint": INIT_CHECKPOINT, "sha256": INIT_SHA256, "epoch": INIT_EPOCH,
                           "global_step": INIT_STEP, "slim_sha256": pk.sha256(out / INIT_NAME)},
        "identity_file": dict(zip(("path", "sha256"), IDENTITY_FILES.get(config["ft_arm"], (None, None)))),
        "method": method_for(config["ft_arm"]), "full_control_job": CONTROL_JOB,
        "versions": {name: importlib.metadata.version(name) for name in
                     ("torch", "torchaudio", "pytorch-lightning", "numpy")},
        "limitations": ["Single seed (42)", "Continued training, not the from-scratch protocol",
                        "Identities fixed in the epoch-17 embedding space; the encoder moves during training",
                        "Fresh AMP grad scaler (its state is not restored)",
                        "placed_shaped: cluster shape calibrated offline in the frozen epoch-17 space (fixed mean and "
                        "speaker centres); placed_shaped runs on a later commit than none/midpoint/placed (2ee3c5b)"],
    }
    pk.write_json(out / "manifest.json", run)
    print("PREPARED " + json.dumps(run, sort_keys=True, default=str), flush=True)


def trainer_for(config, out, callback):
    return Trainer(
        strategy=DDPStrategy(find_unused_parameters=True, gradient_as_bucket_view=True, static_graph=False),
        accelerator="gpu", devices=int(config["devices"]), max_epochs=config["epochs"],
        logger=CSVLogger(str(out), name="metrics", version=0), num_sanity_val_steps=0,
        sync_batchnorm=bool(config.get("sync_batchnorm", False)), precision="16-mixed", callbacks=[callback],
        enable_checkpointing=True, default_root_dir=config["save_dir"], reload_dataloaders_every_n_epochs=1,
        accumulate_grad_batches=1, log_every_n_steps=25, benchmark=True, deterministic=False,
        limit_val_batches=1.0)


def check_initial_eer(metrics):
    eer = float(metrics[0]["cosine_eer"])
    record = {"cosine_eer": eer, "cosine_eer_fp32": float(metrics[0].get("cosine_eer_fp32", float("nan"))),
              "fp16_norm_overflow": float(metrics[0].get("fp16_norm_overflow", float("nan"))),
              "expected": INIT_EER, "tolerance": INIT_TOLERANCE,
              "status": "PASS" if abs(eer - INIT_EER) <= INIT_TOLERANCE else "FAIL"}
    print("FT_INITIAL_VALIDATION " + json.dumps(record), flush=True)
    if record["status"] != "PASS":
        raise RuntimeError(f"Loaded checkpoint gives {eer:.3f}% EER, expected {INIT_EER} +- {INIT_TOLERANCE}")
    return record


def check_saved(path):
    state = torch.load(str(path), map_location="cpu", weights_only=False)
    weights = state["state_dict"]
    if not all(torch.isfinite(value).all() for key, value in weights.items() if value.is_floating_point()):
        raise RuntimeError(f"Non-finite weights in {path}")
    return {"path": str(path), "epoch": state.get("epoch"), "keys": len(weights), "method": state.get("method")}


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
    if pk.sha256(out / INIT_NAME) != run["initialization"]["slim_sha256"]:
        raise RuntimeError("Slim initialisation changed")
    seed_everything(int(config.get("seed", 42)), workers=True)
    dataloader = pk.PKDataModule(config)
    task = build_task(config)
    apply_init(task, torch.load(str(out / INIT_NAME), map_location="cpu", weights_only=False))
    callback = ModelCheckpoint(monitor="cosine_eer", save_top_k=3, mode="min", filename="{epoch}_{cosine_eer:.2f}",
                               dirpath=config["save_dir"], save_last=True)
    trainer = trainer_for(config, out, callback)
    try:
        initial = check_initial_eer(trainer.validate(task, datamodule=dataloader))
        trainer.fit(task, datamodule=dataloader)
        if trainer.is_global_zero:
            best, last = check_saved(callback.best_model_path), check_saved(Path(config["save_dir"]) / "last.ckpt")
    except Exception as error:
        if trainer.is_global_zero:
            pk.write_json(out / "failure.json", {"status": "failed", "error": repr(error)})
        raise
    if trainer.is_global_zero:
        pk.write_json(out / "result_summary.json", {
            "status": "completed", "arm": config["ft_arm"], "method": method_for(config["ft_arm"]),
            "initial_validation": initial, "best_checkpoint": best, "last_checkpoint": last,
            "best_cosine_eer": float(callback.best_model_score) if callback.best_model_score is not None else None,
            "comparison_policy": ("Best-epoch EER: placed vs midpoint (same weight), both vs none; "
                                  "placed_shaped vs placed; Vox1-O only")})


if __name__ == "__main__":
    cli_main()
