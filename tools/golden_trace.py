"""Golden trace (refactor step 0) and parity check (step 3): old 3.11 trainer vs caarma.train, same inputs.

Both trainers are built from the same weights (the new one loads the old state dict through
map_legacy_state_dict, strict), see the same deterministic synthetic waveforms, and are reseeded
identically before fitting. Every logged value (am_loss, am_loss_syn, g_loss, d_loss, lambda_adv, learning
rates, total_loss) is recorded per call, and the final parameters are compared.

GPU only (project rule: no compute on the local Mac). Synthetic audio exercises the whole computation path
(features -> encoder -> loss -> generator -> critic -> both optimisers, warm-up and epoch decay); the real
data path is checked separately by the baseline rerun.

  python tools/golden_trace.py --out OUT [--precision 32-true] [--epochs 3 --steps 12]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

NUM_SPEAKERS, BATCH, SECONDS, RATE = 60, 50, 3.0, 16000


class SyntheticAudio(Dataset):
    """Deterministic waveforms: item i is always the same tensor and label."""

    def __init__(self, n: int):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        g = torch.Generator().manual_seed(1000 + i)
        label = int(torch.randint(NUM_SPEAKERS, (1,), generator=g))
        t = torch.arange(int(SECONDS * RATE)) / RATE
        tone = torch.sin(2 * math.pi * (100 + 7 * label) * t)          # speaker-dependent pitch
        wave = 0.3 * tone + 0.1 * torch.randn(len(t), generator=g)
        return {"waveform": wave.float(), "mapped_id": label}


def old_config(args, trial_path, cache_dir):
    return {
        "model": "MFA-CONFORMER", "features": "Fbank", "criterion": "AMSoftmaxGAN", "embedding_dim": 192,
        "num_spk": NUM_SPEAKERS, "init_lr": 2e-3, "discriminator_lr": 2e-4, "weight_decay": 1e-7,
        "warmup_step": args.warmup, "lr_decay_after_epoch": args.decay_after, "lr_decay_gamma": 0.5,
        "epochs": args.epochs, "batch_size": BATCH, "num_workers": 0, "second": SECONDS,
        "hubert_model_name": args.hubert, "hubert_cache_dir": cache_dir, "freeze_hubert": False,
        "lambda_adv_mode": "dynamic", "lambda_adv_init": 0.25, "lambda_adv_floor": 1e-4, "lambda_adv_cap": 0.01,
        "lambda_adv_fixed": 0.05, "lambda_adv_pretrain": 5e-4, "gan_schedule": "paired",
        "pretrain_epochs": 15, "pretrain_g_steps": 5, "trial_path": trial_path, "root": "/", "seed": 42,
    }


def new_config_yaml(args, trial_path, cache_dir, run_root):
    return f"""
base: {ROOT / 'configs/base/caarma_3p11.yaml'}
name: golden_trace
data:
  train_manifest: unused.csv
  trial_path: {trial_path}
  eval_root: /
  model_cache_dir: {cache_dir}
  num_speakers: {NUM_SPEAKERS}
  num_workers: 0
critic:
  params: {{hubert_model_name: {args.hubert}}}
optim: {{warmup_steps: {args.warmup}, decay_after_epoch: {args.decay_after}, epochs: {args.epochs}}}
compute: {{devices: 1, precision: "{args.precision}"}}
output: {{run_root: {run_root}}}
"""


def recorder(task, trace):
    original = task.log

    def log(name, value, *a, **k):
        trace.setdefault(name, []).append(float(value.detach().float().cpu()) if torch.is_tensor(value) else float(value))
        return original(name, value, *a, **k)

    task.log = log


def fit(task, args, seed):
    from pytorch_lightning import Trainer, seed_everything
    trace = {}
    recorder(task, trace)
    seed_everything(seed, workers=True)
    loader = DataLoader(SyntheticAudio(args.steps * BATCH), batch_size=BATCH, shuffle=False, num_workers=0)
    trainer = Trainer(accelerator="gpu", devices=1, max_epochs=args.epochs, logger=False, enable_checkpointing=False,
                      num_sanity_val_steps=0, limit_val_batches=0, precision=args.precision,
                      deterministic="warn", benchmark=False, enable_progress_bar=False)
    trainer.fit(task, train_dataloaders=loader)
    return trace


def compare(old_trace, new_trace, old_state, new_state, tol):
    report = {"values": {}, "params": {}, "pass": True,
              "only_old": sorted(set(old_trace) - set(new_trace)), "only_new": sorted(set(new_trace) - set(old_trace))}
    for key in sorted(set(old_trace) & set(new_trace)):
        a, b = old_trace[key], new_trace[key]
        if len(a) != len(b):
            report["values"][key] = {"pass": False, "reason": f"length {len(a)} vs {len(b)}"}
            report["pass"] = False
            continue
        worst = max((abs(x - y) / max(1.0, abs(x)) for x, y in zip(a, b)), default=0.0)   # relative above 1
        ok = worst <= tol
        report["values"][key] = {"pass": ok, "count": len(a), "max_rel_diff": worst, "first": a[:2], "last": a[-2:]}
        report["pass"] &= ok
    worst_param, worst_name = 0.0, ""
    for key, value in old_state.items():
        if not torch.is_floating_point(value):
            continue
        diff = float((value.float() - new_state[key].float()).abs().max())
        if diff > worst_param:
            worst_param, worst_name = diff, key
    report["params"] = {"max_abs_diff": worst_param, "at": worst_name, "pass": worst_param <= tol}
    report["pass"] &= report["params"]["pass"]
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--precision", default="32-true")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--steps", type=int, default=12, help="batches per epoch")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--decay-after", type=int, default=1)
    parser.add_argument("--hubert", default="facebook/hubert-large-ls960-ft")
    parser.add_argument("--cache", default=os.environ.get("HF_HOME", ""))
    parser.add_argument("--tol", type=float, default=None)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("GPU only")
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    tol = args.tol if args.tol is not None else (1e-5 if args.precision.startswith("32") else 1e-3)
    args.out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp())
    trial_path = work / "trials.txt"
    trial_path.write_text("1 a.wav b.wav\n0 a.wav c.wav\n")

    from pytorch_lightning import seed_everything
    import train_paper_aligned as old
    from caarma.config import load_config, run_hash
    from caarma.train import CaarmaTask, map_legacy_state_dict
    from criterion.build_criterion import build_criterion
    from feature.build_feature import build_feature
    from model.model_build import build_model

    cfg = old_config(args, str(trial_path), args.cache)
    seed_everything(42)
    old_task = old.Task(build_feature(cfg), build_model(cfg, "cuda"), build_criterion(cfg), cfg,
                        learning_rate=cfg["init_lr"], weight_decay=cfg["weight_decay"], batch_size=BATCH,
                        num_workers=0, max_epochs=args.epochs, trial_path=str(trial_path),
                        warmup_step=cfg["warmup_step"])
    (work / "new.yaml").write_text(new_config_yaml(args, trial_path, args.cache, work / "runs"))
    config = load_config(work / "new.yaml", validate_components=True)
    new_task = CaarmaTask(config, NUM_SPEAKERS)
    initial = {k: v.detach().clone() for k, v in old_task.state_dict().items()}
    mapped = map_legacy_state_dict(initial)
    missing, unexpected = new_task.load_state_dict(mapped, strict=False)
    keys = {"missing": sorted(missing), "unexpected": sorted(unexpected)}
    print("STATE_DICT_KEYS " + json.dumps({k: len(v) for k, v in keys.items()}), flush=True)
    if missing or unexpected:
        (args.out / f"keys_{args.precision}.json").write_text(json.dumps(keys, indent=1))
        raise SystemExit("state dict keys differ between the old and new trainer")

    import copy
    old_again = copy.deepcopy(old_task)                       # run-to-run floor of the old trainer itself
    old_trace = fit(old_task, args, seed=123)
    floor_trace = fit(old_again, args, seed=123)
    new_trace = fit(new_task, args, seed=123)
    old_mapped = map_legacy_state_dict(old_task.state_dict())
    floor = compare(old_trace, floor_trace, old_mapped, map_legacy_state_dict(old_again.state_dict()), 0.0)
    floor_value = max([v.get("max_rel_diff", 0.0) for v in floor["values"].values()] + [floor["params"]["max_abs_diff"]])
    tol = max(tol, 10 * floor_value)
    report = compare(old_trace, new_trace, old_mapped, dict(new_task.state_dict()), tol)
    report.update({"precision": args.precision, "epochs": args.epochs, "steps_per_epoch": args.steps,
                   "tolerance": tol, "old_vs_old_floor": floor_value, "hubert": args.hubert,
                   "config_hash": run_hash(config), "torch": torch.__version__,
                   "gpu": torch.cuda.get_device_name(0)})
    (args.out / f"golden_trace_{args.precision}.json").write_text(json.dumps(
        {"report": report, "old_trace": old_trace, "new_trace": new_trace}, indent=1))
    print("PARITY " + json.dumps({"precision": args.precision, "pass": report["pass"],
                                  "params": report["params"],
                                  "values": {k: v.get("max_rel_diff", v.get("reason")) for k, v in report["values"].items()}}),
          flush=True)
    sys.exit(0 if report["pass"] else 1)


if __name__ == "__main__":
    main()
