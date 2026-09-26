# Vox1 single-GPU Full CAARMA schedule validation

## Authorized question

Does the historical Full CAARMA schedule remain numerically useful when run on
one V100 while keeping one optimizer step at the historical global batch size?

## Locked method

- Dataset: VoxCeleb1 training manifest and VoxCeleb1-O evaluation protocol.
- Initialization: from scratch.
- Model/loss: MFA-Conformer + Full CAARMA (`AMSoftmaxGAN`).
- Main LR: `2e-3`; discriminator LR: `2e-4`.
- Warmup: 2,000 optimizer updates.
- Decay: one `0.5x` decay at zero-based epoch 16.
- Adversarial policy: paired updates with dynamic lambda schedule.
- Epochs: 30; seed: 42; precision: `16-mixed`; SyncBN disabled.
- Batch: one GPU with physical batch 200, matching the historical 4-GPU
  global batch of `4 x 50`.

## Interpretation boundary

This is a single-GPU effective-batch validation, not a strict reproduction of
the four-GPU run. BatchNorm statistics, sample ordering and CUDA execution
remain different. The original four-GPU source route is unchanged.

## Reference

Historical Job `44709891` used the same scientific schedule on four V100s and
reported best VoxCeleb1-O EER `3.11%` at epoch 18 (final `3.47%`). The earlier
single-GPU Job `46520098` is not this test: it used physical/global batch 50
and StepLR every four epochs.

## Runtime record

To be filled after guarded PSC submission: JobID, immutable commit, remote
repository, scheduler state, first-batch/first-validation evidence, best EER,
same-epoch minDCF, final EER, and any OOM or evaluation incident.
