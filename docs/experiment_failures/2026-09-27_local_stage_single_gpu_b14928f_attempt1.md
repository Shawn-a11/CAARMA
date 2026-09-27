# Local PSC staging incident: single-GPU Full CAARMA attempt 1

Date: 2026-09-27

## Scope

The guarded stage of commit `b14928f809d09707afbc2ff978644f73ab810d12`
targeted `/jet/home/sge2/caarma_jobs/vox1-full309-single-gpu-b14928f`.
No Slurm job was submitted and no training was started.

## Evidence

The remote directory contained the expected `.caarma_commit` marker and the
configuration file, but the required launcher
`scripts/psc/train_vox1_paper_aligned_single_gpu.slurm` was absent. A direct
read-only check returned a non-zero status at the launcher existence check.
The guarded submit dry-run therefore could not establish a valid remote
identity. The local commit still contains the launcher and passes local shell,
compile and regression checks.

## Classification and correction

Classification: incomplete DTN/SSH staging, not a model or scheduler failure.
The incomplete remote directory is preserved and will not be submitted or
overwritten. The retry uses a fresh commit that records this incident and a
new remote directory; the remote launcher, config and entrypoint hashes must
be rechecked before dry-run and actual submission.

## Resolution criterion

This incident is resolved only after the replacement staging directory has the
marker, launcher, config, entrypoint, rules and regression files, and the PSC
runner's exact dry-run passes against that directory.
