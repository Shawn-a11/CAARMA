---
job_id: 47332693
experiment: vox1-3p11-full-crp-single-gpu
branch: exp/psc/vox1/3p11-full-crp-single-gpu
phase: first-training-batch
status: failed
date_utc: 2026-10-02
---

# CRP cache boundary failure

## Evidence

- Job `47332693` passed the archive identity check, `--prepare-only`, CUDA CRP
  runtime probe, manifest audit, real WAV routing, model construction and
  `CRP_RUNTIME_START`.
- It entered epoch 0 with 744 batches and failed after the first training
  forward, before the first optimizer update, validation, or checkpoint.
- Exit was `1:0` after about four minutes. No EER or checkpoint is valid.
- The terminal exception was:

  ```text
  RuntimeError: CRP cache crossed a physical batch
  ```

## Root cause

The CRP cache used Python tensor-object identity (`cache["x"] is x`) as its
physical-batch key. Full CAARMA performs a discriminator forward and then a
generator forward for the same loader batch; the encoder is evaluated again,
so the second embedding tensor is a different object even though the labels
and source paths are the same physical batch. This was incorrectly classified
as a crossed-batch access.

## Correction and regression

The cache boundary will be keyed by normalized source paths and labels, which
are the actual physical-batch identity. The cached synthetic observations and
pair plan remain shared across the discriminator and generator phases, while
the latest real embedding is retained for the end-of-batch memory-bank update.
A regression will exercise two distinct embedding tensors from the same paths
and labels and will still reject a genuinely different batch.

The failed JobID, commit, remote repository and logs remain preserved. A retry
requires a new clean commit, refreshed hashes/review, a new staged repository,
and a new JobID. This run produced no scientific result.
