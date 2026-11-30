# 2026-11-30 · Delta job 24764336 · 64/65 tests: the PaCMAP store test compared floats exactly

- **Job:** 24764336 (`gpuA40x4`, 1×A40, `/u/sge2/stage/caarma-golden-d3cb66c/job.sh`, commit `d3cb66c`), 3 min 46 s, COMPLETED.
- **Passed:**
  - 64 of 65 unit tests, including the new PaCMAP random-batch regression (`PaCMAPRandomBatchTest`: neighbour coverage, tight vs loose, checkpoint of the store), the identity-diffusion tests, the 809bf11 ReDimNet2 test fix (closes incident 24748675 / 24748785) and the trainer smoke test of the joint framework (diffusion + shared softmax + PaCMAP store).
  - Golden trace, old 3.11 trainer vs `caarma.train`: **fp32 bit-identical** (every logged value at all 36 D+G steps and every final parameter, difference 0.0). **16-mixed:** every logged value identical at all 36 steps (accuracy 9.5e-8, as before); final parameters differ by at most **1.5e-8**, in `loss.W` (one float32 rounding step; tolerance 1e-3, PASS). The previous 16-mixed runs (`a1ccb6e`, `9edf57a`) had 0.0. The trainer changes since then add nothing on the baseline path (`structure: none` returns the same zero, `auxiliary_loss` returns None, `stats()` returns None), and this job's old-vs-old floor was 0.0 on one repeat, so the cause is not identified; GPU run-to-run nondeterminism under mixed precision is the likely one, not proven.
- **Failed:** `PaCMAPRandomBatchTest.test_store_keeps_each_speakers_latest_rows`. The right rows were stored, but the store keeps unit-normalised rows and the test compared them with the (already unit) inputs as exact Python tuples; they differ by one float step (e.g. 0.07645095139 vs 0.07645094394).
- **Repair:** the test compares stored rows with the expected ones to 1e-6, in any slot order. Code unchanged.
- **Lesson:** never compare GPU floats that went through an operation (even a no-op normalisation) with exact equality.
- **Status: resolved** by job 24783530 (commit `5b6ed44`): the repaired test passes.
