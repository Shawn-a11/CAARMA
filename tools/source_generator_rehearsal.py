"""GPU rehearsal of the source-track entry (Kaggle 2 x T4 gate; never the local CPU).

Runs train_caarma_vox1_3p11_source.py's Task through the unchanged train_paper_aligned.cli_main with DDP on N GPUs,
16-mixed, the real HuBERT Mixup Discriminator (downloaded), on fake audio for 1211 speakers. Only the rehearsal
budget differs from the production config: 3 epochs, batch 8 per GPU, 2 workers, warmup 3 updates, decay at epoch 2,
the generator from epoch index 1 (production 16) with 300 diffusion iterations (production 4000). Checks: both ranks
bind the generator, GENERATOR_FIT at epoch 1 (all ranks gathered, finite realism record), GENERATOR_STATS at epochs
1 and 2, three validations with the source scorer, last.ckpt with the diffusion state, and a strict reload of its
state_dict into a fresh Task (the generator adds no parameters).

  python tools/source_generator_rehearsal.py --work DIR [--devices 2]

HuBERT comes from $CAARMA_HUBERT_CACHE when set (PSC), else it is downloaded into DIR/hubert (Kaggle). Under SLURM the
caller sets SLURM_JOB_NAME=bash so Lightning launches the DDP ranks itself, as on Kaggle (scripts/psc/source_generator_gate.slurm).
"""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SPEAKERS, PER_SPEAKER, EVAL_SPEAKERS, EVAL_PER_SPEAKER, SAMPLES = 1211, 2, 20, 4, 49600
ARM = "repulsor_diffusion"
OVERRIDES = {"epochs": 3, "batch_size": 8, "num_workers": 2, "warmup_step": 3, "lr_decay_after_epoch": 2}


def make_fixture(root):
    import numpy as np
    import soundfile as sf

    root = Path(root)
    if (root / "DONE").exists():
        return
    rng = np.random.default_rng(0)
    rows = []
    for s in range(SPEAKERS):
        tone = rng.standard_normal(64).astype(np.float32)
        for u in range(PER_SPEAKER):
            path = root / "train" / f"id{s:05d}" / "v" / f"{u:05d}.wav"
            path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(path, rng.standard_normal(SAMPLES).astype(np.float32) * 0.05 + np.resize(tone, SAMPLES) * 0.05,
                     16000, subtype="PCM_16")
            rows.append((str(path), s))
    (root / "train.csv").write_text("utt_paths,utt_spk_int_labels\n" + "".join(f"{p},{s}\n" for p, s in rows))
    names = []
    for s in range(EVAL_SPEAKERS):
        for u in range(EVAL_PER_SPEAKER):
            name = f"ev{s:03d}/v/{u:05d}.wav"
            (root / "eval" / name).parent.mkdir(parents=True, exist_ok=True)
            sf.write(root / "eval" / name, rng.standard_normal(SAMPLES * 2).astype(np.float32) * 0.05, 16000,
                     subtype="PCM_16")
            names.append(name)
    trials = [("1" if a.split("/")[0] == b.split("/")[0] else "0", a, b)
              for i, a in enumerate(names) for b in names[i + 1:i + 6]]
    (root / "trials.txt").write_text("".join(" ".join(t) + "\n" for t in trials))
    (root / "DONE").write_text("ok\n")


def run_mode():
    """Child: the entry's Task in the source cli_main, with the rehearsal schedule for the generator."""
    import train_caarma_vox1_3p11_source as entry
    import train_paper_aligned as control
    from pipeline import arms

    spec = arms.SOURCE_ARMS[ARM]["params"]
    spec["start_epoch"] = 1
    spec["diffusion"] = dict(spec["diffusion"], iterations=300)
    control.Task = entry.Task
    control.cli_main()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--devices", type=int, default=2)
    args = parser.parse_args()
    import yaml

    work = args.work.resolve()
    fixture, out = work / "fixture", work / "run"
    make_fixture(fixture)
    os.environ.update(CAARMA_TRAIN_MANIFEST=str(fixture / "train.csv"), CAARMA_TRIAL_PATH=str(fixture / "trials.txt"),
                      CAARMA_VOX1_EVAL_ROOT=str(fixture / "eval"), CAARMA_RUN_ROOT=str(out),
                      CAARMA_HUBERT_CACHE=os.environ.get("CAARMA_HUBERT_CACHE", str(work / "hubert")))
    raw = yaml.safe_load((ROOT / f"config_psc_vox1_3p11_source_{ARM}.yaml").read_text())
    raw.update(OVERRIDES, devices=args.devices)
    config_path = work / "rehearsal.yaml"
    config_path.write_text(yaml.safe_dump(raw, sort_keys=False))
    log = work / "rehearsal.log"
    with log.open("w") as handle:
        code = subprocess.run([sys.executable, "-u", str(Path(__file__).resolve()), "--config", str(config_path),
                               "--devices", str(args.devices)], cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT,
                              env={**os.environ, "PYTHONPATH": str(ROOT)}).returncode
    text = log.read_text(errors="replace")
    # Tags can follow progress-bar text on the same line (gate 50359024): match them anywhere.
    lines = lambda tag: [json.loads(m) for m in re.findall(re.escape(tag) + r" (\{[^\n\r]*\})", text)]
    starts, fits, stats = lines("SOURCE_RUNTIME_START"), lines("GENERATOR_FIT"), lines("GENERATOR_STATS")
    eers = [float(v) for v in re.findall(r"cosine EER: ([0-9.]+)%", text)]
    save_dir = out / "vox1_3p11_source_repulsor_diffusion" / "checkpoints"
    checks = {
        "returncode": code,
        "ranks_bound": sorted((s["rank"], s["generator_bound"]) for s in starts),
        "fit": fits[0] if fits else None,
        "stats_epochs": [s["epoch"] for s in stats],
        "validations": eers,
        "checkpoints": sorted(p.name for p in save_dir.glob("*.ckpt")) if save_dir.exists() else [],
    }
    def finite(value):
        if isinstance(value, dict):
            return all(finite(v) for v in value.values())
        if isinstance(value, (list, tuple)):
            return all(finite(v) for v in value)
        return not isinstance(value, float) or (value == value and abs(value) != float("inf"))

    ok = (code == 0 and checks["ranks_bound"] == [(r, True) for r in range(args.devices)] and len(fits) == 1
          and fits[0]["epoch"] == 1 and fits[0]["gathered_rows"] >= SPEAKERS * PER_SPEAKER
          and finite(fits[0]["realism"]) and finite(stats)
          and checks["stats_epochs"] == [1, 2] and all(s["calls"] > 0 for s in stats) and len(eers) == 3
          and "last.ckpt" in checks["checkpoints"])
    if ok:
        import torch
        import train_caarma_vox1_3p11_source as entry
        from criterion.build_criterion import build_criterion
        from feature.build_feature import build_feature
        from helper.config_utils import load_experiment_config
        from model.model_build import build_model

        state = torch.load(str(save_dir / "last.ckpt"), map_location="cpu", weights_only=False)
        config = load_experiment_config(str(config_path))
        fresh = entry.Task(build_feature(config), build_model(config, "cpu"), build_criterion(config),
                           dict(config, generator_arm="mixup"), trial_path=config["trial_path"])
        missing = fresh.load_state_dict(state["state_dict"], strict=True)
        checks["reload"] = {"strict": True, "missing": list(missing.missing_keys),
                            "unexpected": list(missing.unexpected_keys),
                            "generator_diffusion_keys": sorted(state.get("generator_diffusion", {})),
                            "method_arm": state.get("method", {}).get("arm")}
        ok = bool(checks["reload"]["generator_diffusion_keys"]) and checks["reload"]["method_arm"] == ARM
    checks["status"] = "PASS" if ok else "FAIL"
    (work / "rehearsal.json").write_text(json.dumps(checks, indent=1) + "\n")
    print("SOURCE_REHEARSAL " + json.dumps(checks), flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    if "--config" in sys.argv:
        run_mode()
    else:
        main()
