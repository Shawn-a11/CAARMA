# Incident 2026-12-07 — Delta Job `24980237` (`vox1-caarma-3p09`, Lightning `SLURMEnvironment` rejected `--ntasks-per-node=1` with `devices=4`)

- **JobID:** `24980237` (`gpuA40x4`, `4 × NVIDIA A40` on `gpub040.delta.ncsa.illinois.edu`, commit `89da200`, elapsed `00:06:51`, exit `1:0`, ~`0.23 SU`).
- **What Passed Before Failure:**
  1. Pre-staged `/u/sge2/data/{vox1_dev_wav.zip,vox1_test_wav.zip,veri_test.txt}` + HuBERT-Large cache verified.
  2. Unpacked full VoxCeleb1 dev + test archives onto node-local 1.5 TB NVMe `/tmp/caarma_vox1_sge2` (`UNZIP_WALL_SECONDS 371`).
  3. Built deterministic 1,211-speaker / 148,642-utterance manifest (`overlap_count=0` with 40-speaker `veri_test.txt`, `steps_per_epoch=744`).
  4. `ManifestAudio.check_decoding(per_format=4)` **PASSED** on real `.wav` files (confirming the Incident `24913848` permission fix works on Delta GPU nodes).
  5. Constructed `MFA-Conformer` + `HuBERT-Large` + `caarma_3p09` (`run_hash=d28f3df4...`) on 4 × A40.
- **Symptom:** Immediately at `trainer.fit(...)`, PyTorch Lightning aborted with:
  ```text
  File ".../lightning_fabric/plugins/environments/slurm.py", line 163, in validate_settings
  ValueError: You set `devices=4` in Lightning, but the number of tasks per node configured in SLURM `--ntasks-per-node=1` does not match. HINT: Set `devices=1`.
  ```
- **Root Cause:** `delta_remote.py` submits single-node multi-GPU batch jobs with `--nodes=1 --ntasks-per-node=1 --gpus-per-node=4` so the job script invokes `python -m caarma.train` once (without `srun --ntasks-per-node=4`). However, `src/caarma/train.py` constructed `Trainer(strategy=DDPStrategy(...), devices=4, num_nodes=1)` without specifying a cluster environment plugin, causing Lightning to auto-detect `SLURM_JOB_ID`, select `SLURMEnvironment`, and reject `SLURM_NTASKS_PER_NODE=1 != devices=4`.
- **Fix Implemented:**
  - Added `_single_task_slurm_ddp(devices, num_nodes, env)` in `src/caarma/train.py`. When `num_nodes == 1`, `devices > 1`, `SLURM_JOB_ID` is set, and `SLURM_NTASKS_PER_NODE` (or `SLURM_NTASKS`) parses to `1`, `run_training()` passes `plugins=[LightningEnvironment()]` to `Trainer(...)` so Lightning spawns the `devices` local DDP worker processes across the allocated GPUs (while preserving standard `SLURMEnvironment` whenever `srun --ntasks-per-node=N` is used, such as multi-task PSC launches).
  - Added unit regression test `test_single_task_slurm_ddp_detection` in `tests/test_modern_packaging.py` covering single-task Slurm (`"1"` and `"1(x1)"`), multi-task Slurm (`"4"`), single-GPU, multi-node, and non-Slurm environments.
  - Added fail-fast `LightningEnvironment` import check to Step 4 of `scripts/delta/vox1_full_caarma_3p09.sh`.
- **Status:** Fix implemented and CPU-tested; pending Delta GPU verification on the retry job (incident stays open until 4-GPU DDP initializes and completes at least Epoch 1).
