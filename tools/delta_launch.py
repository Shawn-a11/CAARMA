"""Plan (and, with --stage, prepare) Delta runs for a list of experiment configs, one job per config hash.

  python tools/delta_launch.py configs/experiments/a.yaml configs/experiments/b.yaml \
      --partition gpuA40x4 --time 24:00:00 [--check-remote] [--stage]

For each config: load + validate (components included), run_id = <name>-<hash8>, GPUs from compute.devices, maximum
charge = GPUs x hours x partition factor. Refuses to plan when the commit is not clean, when a Delta path is still a
placeholder, or (--check-remote, needs the user's open `ssh delta` session) when the run already has result.json or a
job with that name is queued. --stage writes job_<run_id>.sh files into a code snapshot (git archive of the commit)
and prints the delta-ncsa commands; submission itself goes through that skill with the user's approval.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

FACTOR = {"gpuA40x4": 0.5, "gpuA40x4-preempt": 0.25, "gpuA100x4": 1.0, "gpuA100x4-preempt": 0.5,
          "gpuA100x8": 1.5, "gpuH200x8": 3.0}
PATHS_ENV = ROOT / "scripts/delta/paths.env"
SNAPSHOT_PATHS = ["src", "pyproject.toml", "configs", "criterion", "model", "feature", "functions", "helper", "tools", "tests", "third_party"]
JOB = """#!/bin/bash
#SBATCH --job-name={run_id}
#SBATCH --account=bcey-delta-gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task={cpus}
#SBATCH --mem={mem}g
set -euo pipefail
test -f src/caarma/train.py -a -f COMMIT || {{ echo "WRONG_WORKDIR $(pwd)"; exit 2; }}   # Slurm --chdir = staged folder
module reset >/dev/null 2>&1
module load pytorch-conda/2.8
source /u/sge2/envs/caarma-pt28/bin/activate
set -a; source scripts/delta/paths.env; set +a
export PYTHONPATH="$(pwd)/src:$(pwd)" PYTHONDONTWRITEBYTECODE=1 HF_HOME=/u/sge2/hf_cache
echo "COMMIT $(cat COMMIT)  RUN {run_id}  HASH {run_hash}  NODE $(hostname)  START $(date -u +%FT%TZ)"
python -m caarma.train --config {config}
echo "DONE $(date -u +%FT%TZ)"
"""


def git(*args) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True).stdout.strip()


def hours(walltime: str) -> float:
    parts = [int(p) for p in walltime.replace("-", ":").split(":")]
    if len(parts) == 4:
        d, h, m, s = parts
        return 24 * d + h + m / 60 + s / 3600
    h, m, s = ([0] * (3 - len(parts)) + parts)
    return h + m / 60 + s / 3600


def load_paths() -> dict:
    values = {}
    for line in PATHS_ENV.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            key, _, value = line.partition("=")
            values[key.strip()] = value.strip().strip('"')
    todo = [k for k, v in values.items() if not v or "TODO" in v]
    if todo:
        raise SystemExit(f"{PATHS_ENV}: set the Delta paths first: {', '.join(todo)}")
    return values


def remote(command: str) -> str:
    if subprocess.run(["ssh", "-O", "check", "delta"], capture_output=True).returncode != 0:
        raise SystemExit("No open Delta session: the user runs `ssh delta` (password + Duo) first")
    out = subprocess.run(["ssh", "-o", "BatchMode=yes", "delta", command], capture_output=True, text=True)
    return "\n".join(l for l in out.stdout.splitlines() if not l.startswith("**"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("configs", nargs="+", type=Path)
    parser.add_argument("--partition", default="gpuA40x4", choices=sorted(FACTOR))
    parser.add_argument("--time", default="24:00:00")
    parser.add_argument("--check-remote", action="store_true")
    parser.add_argument("--stage", action="store_true")
    args = parser.parse_args()

    if git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("Commit first: runs are identified by config hash + a clean commit")
    commit = git("rev-parse", "HEAD")
    paths = load_paths()
    os.environ.update(paths)
    from caarma.config import load_config, run_hash, run_id

    plan, seen = [], set()
    for path in args.configs:
        config = load_config(path, validate_components=True)
        rid = run_id(config) + (f"-{config.output.rerun_tag}" if config.output.rerun_tag else "")
        if rid in seen:
            raise SystemExit(f"{path}: same run as another config in this list ({rid})")
        seen.add(rid)
        gpus = config.compute.devices * config.compute.num_nodes
        if config.compute.num_nodes != 1:
            raise SystemExit(f"{path}: multi-node runs are not supported by this launcher")
        plan.append({"config": str(path.resolve().relative_to(ROOT)), "run_id": rid, "run_hash": run_hash(config),
                     "gpus": gpus, "cpus": 16 * gpus, "mem": 60 * gpus,
                     "max_su": round(gpus * hours(args.time) * FACTOR[args.partition], 2),
                     "run_dir": f"{paths['CAARMA_RUN_ROOT']}/{rid}"})

    if args.check_remote:
        queued = set(remote("squeue -u sge2 -h -o %j").split())
        for row in plan:
            done = remote(f"test -f {shlex.quote(row['run_dir'])}/result.json && echo yes || echo no").strip()
            row["finished"] = done.endswith("yes")
            row["queued"] = row["run_id"] in queued
        blocked = [r["run_id"] for r in plan if r["finished"] or r["queued"]]
        if blocked:
            print(json.dumps(plan, indent=1))
            raise SystemExit(f"Already finished or queued: {', '.join(blocked)} (set output.rerun_tag to rerun)")

    total = round(sum(r["max_su"] for r in plan), 2)
    print(json.dumps({"commit": commit, "partition": args.partition, "time": args.time, "jobs": plan,
                      "total_max_su": total}, indent=1))
    if not args.stage:
        print("dry run: nothing written or submitted")
        return

    name = f"caarma-{commit[:7]}"
    snapshot = Path(os.environ.get("TMPDIR", "/tmp")) / "caarma_delta_stage" / name
    if snapshot.exists():
        raise SystemExit(f"{snapshot} exists; remove it or commit a change")
    snapshot.mkdir(parents=True)
    archive = subprocess.run(["git", "-C", str(ROOT), "archive", commit, *SNAPSHOT_PATHS, "scripts/delta"],
                             capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(snapshot)], input=archive, check=True)
    (snapshot / "COMMIT").write_text(commit + "\n")
    (snapshot / "scripts/delta/paths.env").write_text("".join(f'{k}="{v}"\n' for k, v in paths.items()))
    for row in plan:
        (snapshot / f"job_{row['run_id']}.sh").write_text(JOB.format(config=row["config"], **row))
    cli = "python3 ~/.claude/skills/delta-ncsa/scripts/delta_remote.py"
    print(f"\nstaged locally: {snapshot}\n{cli} stage --local {snapshot} --name {name} --yes")
    for row in plan:
        print(f"{cli} submit --script /projects/bcey/sge2/{name}/job_{row['run_id']}.sh --partition {args.partition}"
              f" --gpus {row['gpus']} --time {args.time} --dry-run      # then --yes after approval")


if __name__ == "__main__":
    main()
