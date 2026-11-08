"""GPU dress rehearsal of one arm: the production code path on fake audio, every phase forced early (pipeline gate).

  python tools/gpu_rehearsal.py --entry ft|live --arm ARM --fixture DIR --out DIR [--devices 2]

Runs on CUDA (Kaggle 2 x T4 before every PSC submission; never on the local CPU). It uses the production arm config,
1211 speakers, the production identity files / placement targets, the entry's build_task, runtime_probe, slim_init,
trainer_for (DDP, 16-mixed, ModelCheckpoint) and check_saved. Only the data and the epoch budget differ: fake WAVs
(1211 speakers x 15 utterances, 20 evaluation speakers) and 2 epochs (ft) or 3 epochs with placement from the second
(live), so the epoch-16 placement hook, the identity broadcast, validation with source scoring, checkpoint writes and
reloads all run within minutes. Before training, on rank 0:
  * the entry's own runtime_probe(config, "cuda"), exactly as prepare calls it (50264522/50264525 failed here);
  * the synthetic-loss contract on CUDA: constructed from CUDA tensors, float32 under fp16 autocast, finite, and
    scale-invariant (gradient has no component along x; 50319952 grew norms because its loss was not).
Writes OUT/rehearsal.json on rank 0; exits non-zero on any failure.
"""

import argparse
import csv
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import train_caarma_vox1_3p11_live_identity as live  # noqa: E402
import train_caarma_vox1_3p11_placed_ft as ft  # noqa: E402
import train_paper_aligned as control  # noqa: E402
from criterion.build_criterion import build_criterion  # noqa: E402
from criterion.fixed_identity_loss import FixedIdentityLoss  # noqa: E402
from feature.build_feature import build_feature  # noqa: E402
from helper.config_utils import load_experiment_config  # noqa: E402
from model.model_build import build_model  # noqa: E402
from pipeline import arms  # noqa: E402

SPEAKERS, PER_SPEAKER, EVAL_SPEAKERS, EVAL_PER_SPEAKER = 1211, 15, 20, 4
SAMPLES = 49600  # 3.1 s at 16 kHz, enough for the 3 s crop
RANK = int(os.environ.get("LOCAL_RANK", "0"))


class TinyHubert(nn.Module):
    """Stand-in for MixupDiscriminator, only to build the fake 3.11-shaped source checkpoint (no HuBERT download)."""

    def __init__(self, **kwargs):
        super().__init__()
        self.freeze_hubert = False
        self.proj = nn.Linear(192, 1)

    def forward(self, x):
        return self.proj(x)


def make_fixture(root):
    root = Path(root)
    done = root / "DONE"
    if done.exists():
        return
    if RANK != 0:
        raise RuntimeError("Fixture must be written by rank 0 before DDP starts")
    rng = np.random.default_rng(0)
    rows = []
    for s in range(SPEAKERS):
        tone = rng.standard_normal(64).astype(np.float32)
        for u in range(PER_SPEAKER):
            path = root / "train" / f"id{s:05d}" / "v" / f"{u:05d}.wav"
            path.parent.mkdir(parents=True, exist_ok=True)
            wave = rng.standard_normal(SAMPLES).astype(np.float32) * 0.05 + np.resize(tone, SAMPLES) * 0.05
            sf.write(path, wave, 16000, subtype="PCM_16")
            rows.append((str(path), s))
    with (root / "train.csv").open("w") as handle:
        handle.write("utt_paths,utt_spk_int_labels\n" + "".join(f"{p},{s}\n" for p, s in rows))
    names = []
    for s in range(EVAL_SPEAKERS):
        for u in range(EVAL_PER_SPEAKER):
            name = f"ev{s:03d}/v/{u:05d}.wav"
            path = root / "eval" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(path, rng.standard_normal(SAMPLES * 2).astype(np.float32) * 0.05, 16000, subtype="PCM_16")
            names.append(name)
    trials = []
    for i, a in enumerate(names):
        for b in names[i + 1:i + 6]:
            trials.append(("1" if a.split("/")[0] == b.split("/")[0] else "0", a, b))
    (root / "trials.txt").write_text("".join(" ".join(t) + "\n" for t in trials))
    done.write_text("ok\n")


def production_config(entry, arm, fixture, out):
    """The arm's production YAML, resolved through the launcher's environment variables, pointing at the fixture."""
    fixture, out = Path(fixture), Path(out)
    os.environ.update(CAARMA_TRAIN_MANIFEST=str(fixture / "train.csv"), CAARMA_TRIAL_PATH=str(fixture / "trials.txt"),
                      CAARMA_VOX1_EVAL_ROOT=str(fixture / "eval"), CAARMA_RUN_DIR=str(out / "run"),
                      CAARMA_HUBERT_CACHE=str(out / "hubert"))
    prefix = {"ft": "config_psc_vox1_3p11_ft_", "live": "config_psc_vox1_3p11_live_"}[entry]
    config = load_experiment_config(str(ROOT / f"{prefix}{arm}.yaml"))
    (ft if entry == "ft" else live).validate_config(config, load_experiment_config(str(ROOT / ft.REFERENCE_CONFIG)))
    if int(config["num_spk"]) != SPEAKERS:
        raise RuntimeError(f"Fixture gives {config['num_spk']} speakers")
    return config


def rehearsal_config(config, entry, devices):
    """Only the device count and the epoch budget differ from production (placement forced from the second epoch)."""
    config = dict(config, devices=devices)
    if entry == "ft":
        config.update(epochs=2)
    else:
        config.update(epochs=3, placement_start_epoch=1, warmup_step=3, lr_decay_after_epoch=2)
    return config


def contract(entry, arm, config):
    """The synthetic loss on CUDA: device-safe construction, float32 under autocast, finite, scale-invariant."""
    device = torch.device("cuda")
    if entry == "ft":
        loss = ft.identity_loss_for(config)
        if loss is None:
            return {"synthetic_loss": None}
        loss = loss.to(device)
    else:
        if arms.LIVE_ARMS[arm]["identities"] is None:
            return {"synthetic_loss": None}
        t = {k: v.to(device) if torch.is_tensor(v) else v for k, v in live.load_targets().items()}
        centres = F.normalize(torch.randn(SPEAKERS, 192, device=device), dim=1)
        z = arms.live_identities(arm, centres, t, steps=20)
        loss = FixedIdentityLoss(z, z - centres)  # built from CUDA tensors, as in the probe
    labels = (torch.arange(10, device=device) * 100).repeat_interleave(5)
    x = (torch.randn(50, 192, device=device) * 200).requires_grad_()
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        value, samples = loss(x, labels)
    if value.dtype != torch.float32 or samples.dtype != torch.float32 or not torch.isfinite(value):
        raise RuntimeError(f"Synthetic loss not float32/finite: {value.dtype}, {samples.dtype}, {value}")
    value.backward()
    radial = (x.grad * F.normalize(x.detach(), dim=1)).sum(1).abs().max() / x.grad.norm(dim=1).max()
    if not torch.isfinite(x.grad).all() or float(radial) > 1e-3:
        raise RuntimeError(f"Synthetic loss is not scale-invariant: radial/gradient = {float(radial):.2e}")
    return {"synthetic_loss": type(loss).__name__, "loss": float(value), "radial_over_gradient": float(radial)}


def source_checkpoint(config, path):
    """A 3.11-shaped Lightning checkpoint (control Task weights, both AdamW states after one step), on rank 0."""
    if path.exists():
        return
    original = control.MixupDiscriminator
    control.MixupDiscriminator = TinyHubert
    try:
        torch.manual_seed(7)
        source = control.Task(build_feature(config), build_model(config, "cpu"), build_criterion(config), config,
                              trial_path=config["trial_path"])
    finally:
        control.MixupDiscriminator = original
    main, d = source.configure_optimizers()
    labels = torch.arange(10).repeat_interleave(2)
    loss, _, _ = source.loss(source(torch.randn(20, 48000) * .1), labels)
    loss.backward()
    main.step()
    torch.save({"state_dict": source.state_dict(), "optimizer_states": [main.state_dict(), d.state_dict()],
                "epoch": ft.INIT_EPOCH, "global_step": ft.INIT_STEP}, str(path))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--entry", choices=("ft", "live"), required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--fixture", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--devices", type=int, default=2)
    args = parser.parse_args()
    out = Path(args.out)
    module = ft if args.entry == "ft" else live
    record = {"entry": args.entry, "arm": args.arm, "devices": args.devices, "status": "FAIL",
              "torch": torch.__version__, "gpus": torch.cuda.device_count()}
    started = time.time()
    try:
        if torch.cuda.device_count() < args.devices:
            raise RuntimeError(f"Need {args.devices} GPUs, found {torch.cuda.device_count()}")
        if RANK == 0:
            out.mkdir(parents=True, exist_ok=True)
            make_fixture(args.fixture)
        prod = production_config(args.entry, args.arm, args.fixture, out)
        config = rehearsal_config(prod, args.entry, args.devices)
        if RANK == 0:
            record["runtime_probe"] = module.runtime_probe(prod, "cuda")  # exactly as prepare calls it
            record["contract"] = contract(args.entry, args.arm, prod)
            Path(config["save_dir"]).mkdir(parents=True, exist_ok=True)
        torch.manual_seed(int(config["seed"]))
        datamodule = ft.pk.PKDataModule(config)
        callback = ft.ModelCheckpoint(monitor="cosine_eer", save_top_k=3, mode="min",
                                      filename="{epoch}_{cosine_eer:.2f}", dirpath=config["save_dir"], save_last=True)
        run_dir = Path(config["save_dir"]).parent  # as in cli_main: CAARMA_RUN_DIR
        trainer = ft.trainer_for(config, run_dir, callback)
        if args.entry == "ft":
            task = ft.build_task(config)
            init_path = out / "source.ckpt"
            if RANK == 0:
                source_checkpoint(config, init_path)
            init = ft.slim_init(init_path, task)
            ft.apply_init(task, init)
            initial = trainer.validate(task, datamodule=datamodule)
            record["initial_validation"] = {k: float(v) for k, v in initial[0].items()}
        else:
            task = live.build_task(config)
        trainer.fit(task, datamodule=datamodule)
        if trainer.is_global_zero:
            best = ft.check_saved(callback.best_model_path)
            last = ft.check_saved(Path(config["save_dir"]) / "last.ckpt")
            if last["epoch"] != config["epochs"] - 1 or best["method"] != module.method_for(args.arm):
                raise RuntimeError(f"Unexpected checkpoints: {best}, {last}")
            metrics = list(csv.DictReader((run_dir / "metrics" / "version_0" / "metrics.csv").open()))
            header = set(metrics[0]) if metrics else set()
            needed = {"am_loss", "cosine_eer", "cosine_eer_fp32", "fp16_norm_overflow"}
            synthetic = (arms.FT_ARMS if args.entry == "ft" else arms.LIVE_ARMS)[args.arm]
            has_syn = (synthetic.get("loss") or synthetic.get("identities")) is not None
            if has_syn:
                needed.add("syn_loss")
            if not needed <= header or (not has_syn and "syn_loss" in header):
                raise RuntimeError(f"Metric columns wrong: {sorted(header)}")
            validations = [r for r in metrics if r.get("cosine_eer")]
            record.update(best=best, last=last, validations=len(validations),
                          eer=[float(r["cosine_eer"]) for r in validations],
                          overflow=[float(r["fp16_norm_overflow"]) for r in validations])
            if args.entry == "live" and has_syn:
                saved = torch.load(str(Path(config["save_dir"]) / "last.ckpt"), map_location="cpu", weights_only=False)
                placed = sorted(p.name for p in (run_dir / "placement").glob("*.npz"))
                if int(saved["state_dict"]["placed_epoch"]) != config["epochs"] - 1 or placed != ["epoch_01.npz", "epoch_02.npz"]:
                    raise RuntimeError(f"Placement did not run every epoch from 1: {placed}")
                record["placement_files"] = placed
            record["status"] = "PASS"
        else:
            record["status"] = "PASS"  # non-zero ranks: fit returned; rank 0 holds the checks
    except Exception as error:
        record["error"] = repr(error)
        record["traceback"] = traceback.format_exc()[-4000:]
    record["seconds"] = round(time.time() - started, 1)
    if RANK == 0:
        out.mkdir(parents=True, exist_ok=True)
        (out / "rehearsal.json").write_text(json.dumps(record, indent=1, default=str) + "\n")
        print("GPU_REHEARSAL " + json.dumps({k: record.get(k) for k in ("entry", "arm", "status", "error", "seconds")}),
              flush=True)
    sys.exit(0 if record["status"] == "PASS" else 1)


if __name__ == "__main__":
    main()
