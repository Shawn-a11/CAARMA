# 2026-12-01 · Delta job 24837345 · Stage 0 PASS (95/95 + 0.0 parity); Stage 1 crashed at k=192 on cond_dim=0 mismatch

- **Job:** 24837345 (`gpuA40x4`, 1×A40, `/u/sge2/stage/geovirt-671984a/job.sh`, commit `671984a`), 4 min 01 s, FAILED (exit 1).
- **Passed (Stage 0):**
  - **95 / 95 unit tests** in 36.2 s, including `tests.test_geovirt`, `tests.test_experiment_arms`, and the repaired `TrainerSmokeTest.test_full_path` (**closes incident 24783530**).
  - **Golden trace parity:** `32-true` PASS (`max_abs_diff = 0.0`), `16-mixed` PASS (`max_abs_diff = 0.0` across all parameters).
- **Passed (Stage 1 partial, $k \in \{16, 32, 64\}$):**
  - `gaussian_k32_isotropic`: `in_band=0.664`, `mmd_gated=0.00014`, `r1=0.281` vs `held=0.281`.
  - `gaussian_k32_anisotropic`: `mmd_gated=-0.00006`.
  - `diffusion_k16 / k32`: 5×–10× worse MMD² than Subspace-Gaussian (`0.00037–0.00087`).
  - `diffusion_k64`: collapsed (`in_band=0.024`, `mmd_gated=0.00710`).
- **Failed (Stage 1 at $k = 192$):** `RuntimeError: mat1 and mat2 shapes cannot be multiplied (256x448 and 256x512)` inside `tools/geovirt_subspace_offline_check.py`.
- **Root cause:** `train_denoiser` constructed `Denoiser(dim, hidden, steps, cond_dim=0, unit=unit)` (input width `dim + 0 + 64 = 256` at `dim=192`), but passed `cond = torch.zeros((batch_size, dim))` whenever `unit=True` (concatenated width `192 + 192 + 64 = 448`), and `draw_candidates` had the same `zeros((b, dim))` shape at `k == dim`.
- **Repair:** pass `torch.zeros((batch_size, 0), device=device)` unconditionally for both `train_denoiser` and `draw_candidates` when `cond_dim=0`, and add regression test `test_stage1_train_and_draw_full_dim_and_subspace` in `tests/test_geovirt.py` covering both `k < dim` and `k == dim`.
- **Lesson:** whenever an offline helper wraps `Denoiser(..., cond_dim=0, unit=True)`, test both `unit=False` and `unit=True` branches in the unit suite before staging.
- **Status: closed** — resolved by Delta job `24839542` (commit `57f39e5`, `gpuA40x4`, 1 min 03 s, exit 0): 8/8 `tests.test_geovirt` passed (including regression `test_stage1_offline_full_dim_denoiser_cond_shape`) and full Stage 1 JSON report saved locally at `results_psc/geovirt_stage1_20261201_24839542/out/stage1/geovirt_stage1_report.json`.
