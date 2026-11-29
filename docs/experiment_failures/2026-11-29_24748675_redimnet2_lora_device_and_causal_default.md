# 2026-11-29 · Delta job 24748675 · 47/49 tests: LoRA adapter device and ReDimNet2 `causal` default

- **Job:** 24748675 (`gpuA40x4`, 1×A40, commit `9edf57a`), tests + golden trace.
- **Passed:** golden-trace parity, still bit-identical in fp32 and 16-mixed; 47 of 49 unit tests.
- **Failed (2 tests, `tests/test_remaining_components.py`):**
  1. LoRA: the new adapter matrices were created on the CPU while the wrapped layer was on the GPU (device mismatch in the forward pass).
  2. ReDimNet2 random init: the upstream wrapper's default `causal=False` is not a valid value for its own code path; it expects `'none'`.
- **Repair (`f160e15`):** adapters are created on their layer's device and dtype; random init passes `causal='none'`. Added a `TESTS_ONLY=1` switch to the job script so a test-only retry does not repeat the golden trace.
- **Lesson:** build test modules on the target device before wrapping them, and do not trust an upstream default without calling it.
- **Status:** retried as job 24748785 (below).

## Retry: job 24748785 (commit `f160e15`, tests only)

- 48/49 tests pass; both failures above are fixed.
- **Remaining failure:** `ReDimNet2Test.test_forward_and_modes` asserted that `mode: full` makes every parameter trainable. Upstream deliberately keeps single-feature aggregation weights fixed (`requires_grad=False`), so the test assumption was wrong, not the encoder.
- **Repair (`809bf11`):** the test compares the trainable set with the official model's own trainable set.
- **Status: open until the next GPU run passes this test** (included in the check of the commit after `5e36800`).
