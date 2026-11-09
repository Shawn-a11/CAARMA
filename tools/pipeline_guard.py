"""Freeze the training pipeline; let an experiment change only its slot (contract: pipeline/README.md).

  python tools/pipeline_guard.py check            exit 1 unless the working tree keeps the frozen core
  python tools/pipeline_guard.py write --reason R  record a new pipeline version (core change: baselines rerun)

The manifest (pipeline/core_manifest.json) holds the sha256 of every tracked file at the pipeline version except the
slot registry, and a snapshot of every arm registered then. `check` fails when a manifest file changed or vanished,
when a registered arm's definition changed, or when a new tracked file falls outside the slot paths.
Lightweight: hashing and a pure-Python import of pipeline/arms.py; no torch.
"""

import argparse
import fnmatch
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "pipeline/core_manifest.json"
REGISTRY = "pipeline/arms.py"
SLOT_PATTERNS = (
    REGISTRY,
    "criterion/*_identity_loss.py", "criterion/*_identities.py",     # a new synthetic module
    "criterion/*_generator.py",                                       # a new generator for the source track
    "config_psc_vox1_3p11_ft_*.yaml", "config_psc_vox1_3p11_live_*.yaml", "config_psc_vox1_3p11_source_*.yaml",
    "scripts/psc/train_vox1_3p11_ft_*.slurm", "scripts/psc/train_vox1_3p11_live_*.slurm",
    "scripts/psc/train_vox1_3p11_source_*.slurm",
    "data/*",
    "tests/test_slot_*.py",
)


def tracked():
    out = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z"], check=True, capture_output=True).stdout
    return sorted(p for p in out.decode().split("\0") if p)


def sha256(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def arms_snapshot():
    sys.path.insert(0, str(ROOT))
    from pipeline import arms
    return json.loads(json.dumps({"ft": arms.FT_ARMS, "live": arms.LIVE_ARMS, "source": arms.SOURCE_ARMS,
                                  "weight": arms.SYNTHETIC_WEIGHT}))


def check():
    manifest = json.loads(MANIFEST.read_text())
    problems = []
    for path, digest in manifest["files"].items():
        if not (ROOT / path).is_file():
            problems.append(f"core file missing: {path}")
        elif sha256(path) != digest:
            problems.append(f"core file changed: {path}")
    for path in tracked():
        if path not in manifest["files"] and path != str(MANIFEST.relative_to(ROOT)) \
                and not any(fnmatch.fnmatch(path, pattern) for pattern in SLOT_PATTERNS):
            problems.append(f"new file outside the slot paths: {path}")
    now = arms_snapshot()
    frozen = manifest["arms"]
    for track in ("ft", "live", "source"):
        for arm, spec in frozen.get(track, {}).items():
            if now[track].get(arm) != spec:
                problems.append(f"registered arm changed or removed: {track}/{arm}")
    if now["weight"] != frozen["weight"]:
        problems.append("synthetic weight changed")
    new = {track: sorted(set(now[track]) - set(frozen.get(track, {}))) for track in ("ft", "live", "source")}
    report = {"pipeline_version": manifest["version"], "status": "FAIL" if problems else "PASS",
              "problems": problems, "new_arms": new}
    print(json.dumps(report, indent=1))
    return not problems


def write(reason):
    old = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {"version": 0}
    files = {p: sha256(p) for p in tracked() if p not in (REGISTRY, str(MANIFEST.relative_to(ROOT)))}
    manifest = {"version": int(old["version"]) + 1, "reason": reason, "files": files, "arms": arms_snapshot()}
    MANIFEST.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    print(f"pipeline version {manifest['version']}: {len(files)} core files, "
          f"{len(manifest['arms']['ft'])} ft + {len(manifest['arms']['live'])} live + "
          f"{len(manifest['arms']['source'])} source arms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("check", "write"))
    parser.add_argument("--reason")
    args = parser.parse_args()
    if args.action == "write":
        if not args.reason:
            parser.error("write needs --reason")
        write(args.reason)
    else:
        sys.exit(0 if check() else 1)
