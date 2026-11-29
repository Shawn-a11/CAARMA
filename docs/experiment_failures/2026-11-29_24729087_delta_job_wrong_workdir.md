# 2026-11-29 · Delta job 24729087 · job ran in the home directory, no test executed

- **Job:** 24729087 (`gpuA40x4`, 1×A40, script `/projects/bcey/sge2/caarma-golden-d3605c0/job.sh`, commit `d3605c0`), refactor step 0 + new-slot tests.
- **State:** COMPLETED after 58 s (about 0.01 SU). Exit 0, but every stage failed:
  - `ModuleNotFoundError: No module named 'tests.test_config_system'` (and the four other test modules)
  - `python: can't open file '/u/sge2/tools/golden_trace.py'`
- **What did work:** the GPU (NVIDIA A40, 46 GB); outbound access (PyPI 200, Hugging Face 307); the environment `/u/sge2/envs/caarma-pt28` (torch 2.8.0+cu128, torchaudio 2.8.0, Lightning 2.5.5, transformers 4.56.1, speechbrain 1.0.3).
- **Cause:** the job script ran `cd "${SLURM_SUBMIT_DIR:-$(pwd)}"`. The delta-ncsa skill submits with `--chdir=<staged folder>`, but `SLURM_SUBMIT_DIR` is the directory `sbatch` was called from (`/u/sge2`). So the script left the staged folder, and wrote its `out/` files to `/u/sge2/out/`.
- **Why it looked like success:** each stage is guarded with `|| echo ..._FAILED`, so failures are tolerated and the job continues to the next stage. That's right for test failures, but not for a broken environment.
- **Repair:** both job templates (`scripts/delta/golden_trace.sh`, the `tools/delta_launch.py` job) now use the Slurm working directory, and **exit 2 immediately (`WRONG_WORKDIR`)** if the code isn't there.
- **Lesson:** Delta jobs submitted with `--chdir` must not `cd` to `SLURM_SUBMIT_DIR`; every job script checks it can see its own code before doing anything.
- **Leftovers:** 5 small files in `/u/sge2/out/` (env.txt, missing.txt, unit_tests.txt, trace logs) from this job. Not removed (deletion needs approval).
- **Status: resolved** by job 24747687 (commit `a1ccb6e`): the job ran in its staged folder, all 41 tests passed and the golden trace passed.
