# 2026-11-30 · Delta job 24783530 · 67/68 tests: the smoke test reloaded the "best" checkpoint, which can predate the fit

- **Job:** 24783530 (`gpuA40x4`, 1×A40, `/u/sge2/stage/caarma-golden-5b6ed44/job_tests.sh`, commit `5b6ed44`, tests only), 1 min 16 s, COMPLETED.
- **Passed:** 67 of 68 tests, including the repaired store test (**closes incident 24764336**), all new 2-D map tests (`PaCMAPMapTest`: gradients reach encoder and head, training the head separates 20 speakers in 2-D, bank neighbours in map space) and the joint-framework trainer smoke test (diffusion + shared softmax + PaCMAP map head, head trains).
- **Failed:** `TrainerSmokeTest.test_full_path` (written 29 Nov, passed in jobs 24747687 and 24764336). It reloads `ckpt.best_model_path` and expects the distribution generator's state, which is fitted at the start of epoch 1. The best checkpoint is chosen by EER over the test's 8 trials: here epoch 0 = 25.00000000004 and epoch 1 = 24.99999999999, equal once logged as float32, so the epoch-0 checkpoint (no generator state) stayed "best". In job 24764336 the epochs scored 50 and 0, so the test passed. Training differs between runs on the GPU (cuDNN algorithm choice), so the outcome was a coin flip.
- **Not a trainer bug:** the generator was fitted (GENERATOR_FIT logged) and saving/restoring its state is what the last checkpoint carries.
- **Repair:** the test saves and reloads the last checkpoint; it still requires a best checkpoint to exist.
- **Lesson:** a test must not depend on which epoch wins a metric computed from a handful of trials.
- **Status: open** until a GPU run passes the repaired test.
