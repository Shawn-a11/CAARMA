"""Slurm runtime helpers (pure Python, safe to import in CPU-only CI)."""

from __future__ import annotations

import os
from collections.abc import Mapping


def is_single_task_slurm_ddp(
    devices: int,
    num_nodes: int,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Return True when launching multi-GPU single-node DDP under a 1-task Slurm allocation.

    PyTorch Lightning auto-detects ``SLURMEnvironment`` whenever ``SLURM_JOB_ID`` is set and
    requires ``SLURM_NTASKS_PER_NODE == devices``. Batch scripts submitted with
    ``--nodes=1 --ntasks-per-node=1 --gpus-per-node=N`` (such as NCSA Delta single-node runs
    without ``srun``) need ``LightningEnvironment`` so Lightning spawns the ``N`` local DDP
    worker processes itself, while multi-task ``srun --ntasks-per-node=N`` launches keep
    ``SLURMEnvironment``.
    """
    if num_nodes != 1 or devices <= 1:
        return False
    environ = os.environ if env is None else env
    if not environ.get("SLURM_JOB_ID"):
        return False
    raw = environ.get("SLURM_NTASKS_PER_NODE") or environ.get("SLURM_NTASKS") or ""
    # Slurm can format SLURM_NTASKS_PER_NODE as "1" or "1(x1)".
    digits = raw.split("(", 1)[0].strip()
    return digits.isdigit() and int(digits) == 1
