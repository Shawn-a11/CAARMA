"""Build a deterministic N-speaker VoxCeleb1 subset manifest (e.g. 300 speakers from 336 or 1,211)
with strict zero-overlap verification against veri_test2.txt and proportional warmup_steps calculation.

Example (run on a compute node, never scan large audio trees on login nodes):
  python tools/build_vox1_subset_manifest.py \
      --dev-root /work/hdd/bcey/mbaali/speaker_ver_explainability/vox_data/VoxCeleb1/vox1_dev_wav/wav \
      --trial-path /u/sge2/data/veri_test2.txt \
      --num-speakers 300 --seed 42 --global-batch-size 200 \
      --out /u/sge2/data/vox1_300_manifest.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
from pathlib import Path
from typing import Iterable


def parse_trial_speakers(trial_path: Path) -> set[str]:
    """Extract all speaker IDs (first path segment, e.g. id10270) present in a Vox1-O trial list."""
    speakers: set[str] = set()
    for line in trial_path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) < 3:
            continue
        for rel in (parts[1], parts[2]):
            spk = Path(rel.replace("\\", "/")).parts[0]
            speakers.add(spk)
    return speakers


def select_speakers(
    available_speakers: Iterable[str],
    num_speakers: int,
    seed: int,
    forbidden_speakers: set[str],
) -> list[str]:
    """Sort speaker IDs deterministically, sample ``num_speakers`` with ``seed``, and assert zero test overlap."""
    ordered = sorted(set(available_speakers))
    if num_speakers > len(ordered):
        raise ValueError(f"Requested {num_speakers} speakers, but only {len(ordered)} available")
    rng = random.Random(seed)
    chosen = sorted(rng.sample(ordered, num_speakers))
    overlap = sorted(set(chosen) & forbidden_speakers)
    if overlap:
        raise ValueError(f"DATA LEAKAGE: selected training speakers overlap with test trials: {overlap[:10]}")
    return chosen


def recommend_warmup_steps(
    num_utterances: int,
    global_batch_size: int = 200,
    target_warmup_epochs: float = 2.7,
) -> tuple[int, int]:
    """Return ``(steps_per_epoch, recommended_warmup_steps)`` matching the 3.11 2.7-epoch warmup ratio."""
    if num_utterances < 1 or global_batch_size < 1:
        raise ValueError("num_utterances and global_batch_size must be positive")
    steps_per_epoch = max(1, math.ceil(num_utterances / global_batch_size))
    warmup_steps = max(1, round(target_warmup_epochs * steps_per_epoch))
    return steps_per_epoch, warmup_steps


def build_subset_manifest(
    dev_root: Path,
    trial_path: Path,
    out_csv: Path,
    *,
    num_speakers: int = 300,
    seed: int = 42,
    global_batch_size: int = 200,
    extensions: tuple[str, ...] = (".wav", ".m4a"),
) -> dict:
    if not dev_root.is_dir():
        raise FileNotFoundError(f"dev_root not found: {dev_root}")
    if not trial_path.is_file():
        raise FileNotFoundError(f"trial_path not found: {trial_path}")

    test_speakers = parse_trial_speakers(trial_path)
    if not test_speakers:
        raise ValueError(f"No test speakers parsed from {trial_path}")

    all_spk_dirs = sorted(d.name for d in dev_root.iterdir() if d.is_dir() and d.name.startswith("id"))
    chosen_speakers = select_speakers(all_spk_dirs, num_speakers, seed, test_speakers)

    rows: list[tuple[str, int]] = []
    ext_set = {e.lower() for e in extensions}
    for label, spk in enumerate(chosen_speakers):
        spk_dir = dev_root / spk
        files: list[str] = []
        for root_dir, _, filenames in os.walk(spk_dir):
            for fn in filenames:
                if os.path.splitext(fn)[1].lower() in ext_set:
                    files.append(os.path.join(root_dir, fn))
        files.sort()
        if not files:
            raise ValueError(f"Speaker {spk} under {dev_root} has 0 audio files")
        for path in files:
            rows.append((path, label))

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["utt_paths", "utt_spk_int_labels"])
        writer.writerows(rows)

    steps_per_epoch, warmup_steps = recommend_warmup_steps(len(rows), global_batch_size=global_batch_size)
    summary = {
        "dev_root": str(dev_root),
        "trial_path": str(trial_path),
        "out_csv": str(out_csv),
        "available_dev_speakers": len(all_spk_dirs),
        "selected_speakers": len(chosen_speakers),
        "test_speakers_checked": len(test_speakers),
        "overlap_count": 0,
        "utterances": len(rows),
        "seed": int(seed),
        "global_batch_size": int(global_batch_size),
        "steps_per_epoch": int(steps_per_epoch),
        "recommended_warmup_steps": int(warmup_steps),
        "first_speakers": chosen_speakers[:5],
        "last_speakers": chosen_speakers[-5:],
    }
    summary_path = out_csv.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build leak-free Vox1 N-speaker subset manifest + warmup scaling.")
    parser.add_argument("--dev-root", type=Path, required=True)
    parser.add_argument("--trial-path", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--num-speakers", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--global-batch-size", type=int, default=200)
    args = parser.parse_args()
    summary = build_subset_manifest(
        args.dev_root,
        args.trial_path,
        args.out,
        num_speakers=args.num_speakers,
        seed=args.seed,
        global_batch_size=args.global_batch_size,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
