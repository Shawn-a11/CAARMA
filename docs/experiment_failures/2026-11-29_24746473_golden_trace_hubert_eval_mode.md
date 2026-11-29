# 2026-11-29 · Delta job 24746473 · golden trace fails: the new critic's HuBERT was in eval mode

- **Job:** 24746473 (`gpuA40x4`, 1×A40, `/u/sge2/stage/caarma-golden-007ec95/job.sh`, commit `007ec95`), 3 min 46 s, exit 0.
- **Passed:** the pre-flight import and **all 41 unit tests**, including the end-to-end trainer smoke test on real WAV files.
- **Failed: golden-trace parity**, old 3.11 trainer vs `caarma.train`, in both fp32 and 16-mixed.
  - State-dict keys match exactly (0 missing, 0 unexpected).
  - The old trainer run twice is bit-identical (floor 0.0).
  - LR and λ_adv sequences are identical.
  - But the first values already differ: step-0 `d_loss` 1.38638 (old) vs 1.39236 (new); step-0 `am_loss` 12.297 vs 12.268. After 36 steps, losses differ by about 10% and the encoder BatchNorm running means by up to 5.9.
- **Cause:** Lightning reported *"Found 406 module(s) in eval mode at the start of training"* for the new task, and 0 for the old one. `HubertModel.from_pretrained` returns HuBERT in eval mode. The old trainer builds `MixupDiscriminator(...).train()`; `HubertMixupCritic` did not call `.train()`. So the discriminator's dropout and layer-drop were off in the new trainer, changing the D loss and the random stream from the first update.
- **Why the unit tests missed it:** the critic formula tests use a small stand-in network instead of HuBERT.
- **Repair:**
  - `HubertMixupCritic` builds `MixupDiscriminator(...).train()`.
  - `CaarmaTask` refuses to build if any module is in eval mode.
  - The trace comparison measures values below 1 on an absolute scale (accuracy is 0 in the first steps, which made the relative difference meaningless).
- **Lesson:** a pretrained submodule's mode is part of the behaviour. Check the train/eval module count of old vs new before comparing numbers.
- **Status: resolved** by job 24747687 (see below).

## Retry: job 24747178 (commit `a5f2ed3`, 3 min 35 s)

- Modes now match (0 eval-mode modules on both sides); 41/41 tests pass.
- **fp32: step 0 is bit-identical** (d_loss 1.38638, am_loss 12.29698, am_loss_syn 11.34015, g_loss 1.38563). The first difference is at step 1 G: am_loss 11.89527 vs 11.89494 (3e-5 relative). It grows over the next steps, because Adam's first updates normalise every gradient, so rounding-level differences are amplified.
- **16-mixed: am_loss differs at step 0** (12.32874 vs 12.3268).
- **Causes:**
  1. `amsoftmax_mix_gan` builds the margin tensor in fp32 even under autocast; `_am_logits` used `zeros_like(cos)` (fp16).
  2. The old G step runs the mixup twice: inside the real-loss call (those samples go to the critic) and inside the synthetic-loss call. The new one ran it once and shared it. That's mathematically identical, but the encoder gradient is accumulated in a different order.
- **Repair:**
  1. The margin is fp32.
  2. The G step calls the generator once for the critic and once for the synthetic loss, in the old order. This is safe for every generator: midpoint is deterministic, distribution is seeded per batch, and CRP returns its cached plan.

## Resolved: job 24747687 (commit `a1ccb6e`, 3 min 49 s)

- 41/41 tests pass.
- **Golden trace PASS in fp32 and 16-mixed, bit-identical.** Over 3 epochs × 12 batches (D and G each), every logged value (d_loss, am_loss, am_loss_syn, g_loss, λ_adv, both learning rates, total_loss) is exactly equal between the old 3.11 trainer and `caarma.train`, at every step. The final parameters differ by 0.0. The only non-zero difference is 9.5e-8 in a 16-mixed accuracy value, which is float printing.
