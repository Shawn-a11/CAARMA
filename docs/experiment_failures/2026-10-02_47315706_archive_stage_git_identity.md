---
job_id: 47315706
experiment: vox1-3p11-full-crp-single-gpu
branch: exp/psc/vox1/3p11-full-crp-single-gpu
phase: launcher-preflight
status: failed
date_utc: 2026-10-02
---

# PSC archive identity failure

## Evidence

- Job `47315706` (`vox1-3p11-crp-sg`) allocated one V100 for about four
  seconds and exited with code `1:0`.
- Stdout was empty. Stderr was:

  ```text
  fatal: not a git repository (or any of the parent directories): .git
  Stopping at filesystem boundary (GIT_DISCOVERY_ACROSS_FILESYSTEM not set).
  ```

- The failure occurred before `--prepare-only`, dataset construction, model
  initialization, first batch, validation, or checkpoint creation.

## Root cause

The PSC staging command creates an immutable archive containing the source
files and a `.caarma_commit` marker, but it does not include `.git`. The Slurm
launcher and the Python entrypoint both assumed a Git worktree and called
`git rev-parse HEAD`. The archive therefore failed its source identity check
even though its commit marker was valid.

## Repair and regression

The launcher now validates `CAARMA_METHOD_COMMIT` against `.caarma_commit`.
The Python identity check accepts that marker for staged archives and retains
the Git plus clean-worktree check for local worktrees. A regression test covers
identity validation from an archive directory without Git metadata.

The original JobID, log paths, and this incident are retained. A retry must
use a new clean commit, refreshed source hashes, a new staged repository, and
a new review receipt; this failed run is not treated as training evidence.

## Retry tracking

- Repaired commit: `2348e9bb3ac1376b02ea957d5694a443ebc4e097`.
- Fresh staged repository: `/jet/home/sge2/caarma_jobs/vox1-3p11-full-crp-single-gpu-fix-2348e9b`.
- Replacement Job `47332693` was submitted with the new review receipt and is
  currently `PENDING (Priority)`. No replacement log exists yet, so the
  failing launch stage is not yet marked resolved.
