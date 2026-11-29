# 2026-11-29 · Delta job 24745143 · `librosa` missing: smoke test and golden trace did not run

- **Job:** 24745143 (`gpuA40x4`, 1×A40, `/u/sge2/stage/caarma-golden-fd15372/job.sh`, commit `fd15372`), retry of 24729087 (wrong working directory, fixed).
- **State:** COMPLETED in 1 min 24 s (exit 0).
- **Passed: 40 of 41 unit tests.** These include every parity check of the refactor:
  - AM-Softmax vs the old loss (values and gradients)
  - critic formulas, λ_adv rule and schedule
  - shared softmax vs the hand calculation
  - distribution generator (including the ported v6 maths tests)
  - CRP produces the same samples as the old fresh-CRP loss
- **Failed:** `tests.test_trainer_smoke` and both golden traces, with `ModuleNotFoundError: No module named 'librosa'` from `feature/fbanks.py` line 1 (used for `librosa.filters.mel`).
- **Cause:** the job's environment step installed only the packages it listed, and the list missed `librosa` (and `asteroid_filterbanks`, imported by RawNet). Every component test that builds the fbank front end failed. The tests that passed never import `feature.fbanks`.
- **Repair:** `scripts/delta/golden_trace.sh` now installs `librosa>=0.10.2` (works with numpy 2) and `asteroid_filterbanks==0.4.0`. It also runs a **pre-flight import of every module the trainers and tests use** before anything else, and exits 3 (`PREFLIGHT_IMPORT_FAILED`) on the first missing package.
- **Scientific note:** requirements.txt pins `librosa==0.10.0`. The mel filterbank is the same across 0.10.x, and the old and new trainers share one environment, so the parity comparison is unaffected. The baseline rerun will record the versions it used.
- **Status: resolved** by job 24747687 (commit `a1ccb6e`): the pre-flight import, all 41 tests (including the smoke test) and the golden trace passed.
