# Incident 2026-12-04 — Delta Job `24913848` (`vox1-300-smoke-r2`, `EACCES` on Massa's VoxCeleb1 `.wav` files)

- **JobID:** `24913848` (`gpuA40x4`, `1 × A40`, commit `f4b4d48`, elapsed `00:00:23`, exit `1:0`, ~`0.003 SU`).
- **Symptom:** Steps 1 & 2 succeeded (manifest built: 300 speakers, 35,943 utterances, 0 test overlap, `steps_per_epoch=180`, `recommended_warmup_steps=486`), then Step 3 (`ManifestAudio.check_decoding`) failed fast with:
  `soundfile.LibsndfileError: Error opening '/work/hdd/bcey/mbaali/speaker_ver_explainability/vox_data/VoxCeleb1/vox1_dev_wav/wav/id10003/5ablueV_1tw/00001.wav': System error.`
- **Root Cause:** Every `.wav` file inside `/work/hdd/bcey/mbaali/speaker_ver_explainability/vox_data/VoxCeleb1/{vox1_dev_wav,vox1_test_wav}/` has POSIX permissions `-rw-------+` (`mbaali:delta_bcey`, owner-only read). Directories had `drwxrws---+` so listing succeeded, but `sge2` cannot open the audio bytes until the owner adds group-read permissions (or until a user-owned VoxCeleb1 archive is staged under `/u/sge2/data/`).
- **Resolution Path Implemented:**
  - User staged full 1,211-speaker VoxCeleb1 dev + 40-speaker test archives from HuggingFace `ProgramComputer/voxceleb` directly into user-owned `/u/sge2/data/` (`vox1_dev_wav.zip` 31G, `vox1_test_wav.zip` 1.0G, `vox1_meta.csv` 40K; verified complete with `unzip -l` showing `wav/id.../*.wav`).
  - Updated `scripts/delta/vox1_300_smoke.sh` to atomically unpack both archives (with `flock`) onto compute-node local NVMe `/tmp/caarma_vox1_sge2/{dev,test}` at job start, build `/tmp/caarma_vox1_sge2/vox1_300_manifest.csv` deterministically from the full 1,211-speaker pool, and run `ManifestAudio.check_decoding` + P0/P1 GPU unit tests + 1 full real-WAV epoch (`batch_size=200`, `1 x A40`).
- **Status:** Fix staged; pending Delta GPU verification in `vox1-300-smoke-r3` (incident stays open until `ManifestAudio.check_decoding` and 1-epoch real-WAV training pass).
