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


def _collect_speaker_files(
    spk_dir: Path,
    extensions: set[str],
    *,
    max_videos_per_speaker: int | None,
    min_videos_per_speaker: int,
    seed: int,
    spk: str,
) -> tuple[list[str], int]:
    """Collect sorted audio files for one speaker, optionally subsampling up to ``max_videos_per_speaker`` video dirs."""
    if max_videos_per_speaker is None and min_videos_per_speaker <= 1:
        files: list[str] = []
        for root_dir, _, filenames in os.walk(spk_dir):
            for fn in filenames:
                if os.path.splitext(fn)[1].lower() in extensions:
                    files.append(os.path.join(root_dir, fn))
        files.sort()
        vid_count = sum(1 for d in spk_dir.iterdir() if d.is_dir())
        return files, vid_count

    video_files: list[tuple[str, list[str]]] = []
    for entry in sorted(spk_dir.iterdir()):
        if not entry.is_dir():
            continue
        vfiles: list[str] = []
        for root_dir, _, filenames in os.walk(entry):
            for fn in filenames:
                if os.path.splitext(fn)[1].lower() in extensions:
                    vfiles.append(os.path.join(root_dir, fn))
        if vfiles:
            vfiles.sort()
            video_files.append((entry.name, vfiles))

    if len(video_files) < min_videos_per_speaker:
        raise ValueError(
            f"Speaker {spk} has only {len(video_files)} non-empty video dirs (< min_videos_per_speaker={min_videos_per_speaker})"
        )

    chosen = video_files
    if max_videos_per_speaker is not None and len(video_files) > max_videos_per_speaker:
        rng = random.Random(f"{seed}:{spk}")
        chosen_idx = set(rng.sample(range(len(video_files)), max_videos_per_speaker))
        chosen = [video_files[i] for i in sorted(chosen_idx)]

    files = [path for _, vfiles in chosen for path in vfiles]
    files.sort()
    return files, len(chosen)


def build_subset_manifest(
    dev_root: Path,
    trial_path: Path,
    out_csv: Path,
    *,
    num_speakers: int = 300,
    seed: int = 42,
    global_batch_size: int = 200,
    max_videos_per_speaker: int | None = None,
    min_videos_per_speaker: int = 1,
    extensions: tuple[str, ...] = (".wav", ".m4a"),
) -> dict:
    if not dev_root.is_dir():
        raise FileNotFoundError(f"dev_root not found: {dev_root}")
    if not trial_path.is_file():
        raise FileNotFoundError(f"trial_path not found: {trial_path}")
    if max_videos_per_speaker is not None and max_videos_per_speaker < 1:
        raise ValueError(f"max_videos_per_speaker must be >= 1, got {max_videos_per_speaker}")
    if min_videos_per_speaker < 1:
        raise ValueError(f"min_videos_per_speaker must be >= 1, got {min_videos_per_speaker}")

    test_speakers = parse_trial_speakers(trial_path)
    if not test_speakers:
        raise ValueError(f"No test speakers parsed from {trial_path}")

    all_spk_dirs = sorted(d.name for d in dev_root.iterdir() if d.is_dir() and d.name.startswith("id"))
    chosen_speakers = select_speakers(all_spk_dirs, num_speakers, seed, test_speakers)

    rows: list[tuple[str, int]] = []
    ext_set = {e.lower() for e in extensions}
    total_videos_selected = 0
    for label, spk in enumerate(chosen_speakers):
        spk_dir = dev_root / spk
        files, n_vids = _collect_speaker_files(
            spk_dir,
            ext_set,
            max_videos_per_speaker=max_videos_per_speaker,
            min_videos_per_speaker=min_videos_per_speaker,
            seed=seed,
            spk=spk,
        )
        if not files:
            raise ValueError(f"Speaker {spk} under {dev_root} has 0 audio files")
        total_videos_selected += n_vids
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
        "max_videos_per_speaker": max_videos_per_speaker,
        "min_videos_per_speaker": int(min_videos_per_speaker),
        "total_videos_selected": int(total_videos_selected),
        "avg_videos_per_speaker": round(total_videos_selected / max(1, len(chosen_speakers)), 2),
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
    parser.add_argument("--max-videos-per-speaker", type=int, default=None)
    parser.add_argument("--min-videos-per-speaker", type=int, default=1)
    args = parser.parse_args()
    summary = build_subset_manifest(
        args.dev_root,
        args.trial_path,
        args.out,
        num_speakers=args.num_speakers,
        seed=args.seed,
        global_batch_size=args.global_batch_size,
        max_videos_per_speaker=args.max_videos_per_speaker,
        min_videos_per_speaker=args.min_videos_per_speaker,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
