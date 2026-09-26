# CAARMA Experiment Rules

These rules apply to every new experiment branch, worktree and retry. Preserve
the user's exact scientific request; a repair is not permission to change the
method, learning rate, data, scoring or resource budget.

## Branch and Submission Contract

- Name PSC experiment branches `exp/psc/<dataset>/<purpose>` or preserve an
  existing `repro/psc/...` convention. Commit this file on each new experiment
  branch, including branches created from older commits. Do not rewrite old runs.
- Use the project PSC remote-runner skill, not raw `sbatch` or an older runner
  to bypass a rejected review. Actual submission requires `--review` with a
  fresh identity-bound receipt. A missing, failed or stale check blocks submit.
- Freeze a clean full Git commit. Bind the review to the exact commit, remote
  repository, launcher, config, entrypoint, relevant helpers, this rule file,
  resources, environment identity and evidence hashes. Any change requires a
  refreshed review; inherited results from another branch are not proof.
- Before a retry, preserve a separate failure incident and read the failure
  ledger plus relevant earlier incidents. Repair the actual failing call path,
  not merely its installed dependencies. Add a regression that exposes it.

## Required Verification

- Trace launcher -> environment -> entrypoint -> actual DataModule/Dataset ->
  decode/crop -> initialization -> first batch -> optimizer phases -> validation
  -> checkpoint save/reload -> final result serialization.
- Exercise real representative inputs in every format present in the manifest.
  Vox1+Vox2 requires real WAV and M4A decoding through the training loader with
  workers. `import av` alone, mocked decoding, and a standalone unused decoder
  are insufficient. Keep label mapping, sample rate, crop and batching checked.
- Test startup and completion, target API compatibility, and distributed
  behavior when using multiple GPUs. Preserve baseline hashes and explicitly
  document every scientific difference. Never silently skip bad audio.
- Distinguish local CPU PASS from PSC/CUDA PASS. Under an explicitly approved
  direct-PSC workflow, run declared fail-fast target checks within the same
  training allocation. No extra paid gate, hold or dependency is implied.
- Only lightweight metadata/scheduler checks on login nodes; transfer through
  PSC DTN; decode, construct models and train only on compute nodes.
- Run doctor and exact dry-run, check duplicates, then submit the approved
  stage once. Verify actual scheduler state and save the receipt. If receipt
  saving fails after sbatch, recover the existing JobID; never resubmit blindly.
- A queued job is not running. A submitted retry does not resolve the incident
  until the previously failing stage passes. Report remaining runtime checks
  honestly; these controls cannot guarantee error-free full training.
