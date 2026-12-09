"""Regression test for Incident 25092609/25092621: Slurm spool `dirname "$0"` bug in Delta wrapper scripts."""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WRAPPERS = [
    ROOT / "scripts/delta/vox1_full_b3_decoupled.sh",
    ROOT / "scripts/delta/vox1_full_b2_center_loss.sh",
    ROOT / "scripts/delta/vox1_full_b3_decoupled_diffusion.sh",
]


def test_delta_wrappers_resolve_from_slurm_spool_dir():
    """Simulate Slurm copying each wrapper to /var/spool/slurmd/job<ID>/slurm_script."""
    for wrapper in WRAPPERS:
        assert wrapper.is_file(), f"Missing wrapper: {wrapper}"
        text = wrapper.read_text()
        assert 'dirname "$0"' not in text, f"{wrapper.name} must not use dirname $0 under Slurm"
        assert "SLURM_SUBMIT_DIR" in text, f"{wrapper.name} must resolve via SLURM_SUBMIT_DIR"

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_repo = tmp_path / "repo"
            fake_delta = fake_repo / "scripts" / "delta"
            fake_delta.mkdir(parents=True)
            sentinel = fake_delta / "vox1_full_arm.sh"
            sentinel.write_text('#!/bin/bash\necho "OK_CONFIG=${CAARMA_CONFIG}"\n')
            sentinel.chmod(sentinel.stat().st_mode | stat.S_IXUSR)

            spool_dir = tmp_path / "var_spool_slurmd_job999"
            spool_dir.mkdir()
            spooled_script = spool_dir / "slurm_script"
            shutil.copyfile(wrapper, spooled_script)
            spooled_script.chmod(spooled_script.stat().st_mode | stat.S_IXUSR)

            env = os.environ.copy()
            env["SLURM_SUBMIT_DIR"] = str(fake_repo)
            proc = subprocess.run(
                ["bash", str(spooled_script)],
                cwd=str(spool_dir),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, f"{wrapper.name} failed under spool execution: {proc.stderr}"
            assert proc.stdout.strip().startswith("OK_CONFIG=configs/experiments/"), proc.stdout
