# CAARMA Experiment Rules

These rules apply to every experiment run, code change, worktree and retry.
Preserve the user's exact scientific request; a repair is not permission to
change the method, learning rate, data, scoring or resource budget.

## Code, Config and Submission Contract

- One codebase, every experiment a config. Experiments are config files under
  `configs/experiments/`; they switch components by registered name only. An
  experiment never forks the trainer. A new method is a new registered
  implementation of an existing slot (see `docs/refactor_plan.md`).
- Code changes go through branches and pull requests into `main`. A change to
  the trainer or a shared component must pass the golden-trace parity test on
  GPU before merge. Old `exp/...` and `repro/...` branches are kept as archive
  tags; do not rewrite old runs.
- An experiment's identity is the config hash (sha256 of the resolved
  scientific config) plus the exact commit. Never start a run whose hash already
  has a finished result unless an explicit rerun tag is set.
- Submit through the project cluster skills (PSC runner, Delta skill), not raw
  `sbatch` or an older runner to bypass a rejected review. Actual submission
  requires a fresh identity-bound receipt. A missing, failed or stale check
  blocks submit.
- Freeze a clean full Git commit. Bind the review to the exact commit, remote
  repository, config hash, entrypoint, relevant components, this rule file,
  resources, environment identity and evidence hashes. Any change requires a
  refreshed review; results from another commit or config are not proof.
- Before a retry, preserve a separate failure incident and read the failure
  ledger plus relevant earlier incidents. Repair the actual failing call path,
  not merely its installed dependencies. Add a regression that exposes it.
- **Slurm Spool Path Contract (Incident `25092609` / `25092621`)**: Never use
  `$(dirname "$0")` inside a Slurm batch script to locate sibling scripts or
  repo files — Slurm copies the submitted script into
  `/var/spool/slurmd/job<ID>/slurm_script`, causing `ExitCode 127` (`No such
  file or directory`). Always resolve repository paths from
  `${SLURM_SUBMIT_DIR:-$(pwd)}` (or submit the main launcher directly with
  `--export=ALL,...`), and verify wrapper scripts under a simulated spool
  directory before submitting. Also right-size `--time` (e.g., `02:00:00` for
  ~55-min 4xA40 full-Vox1 runs) to accelerate Slurm backfill scheduling.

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
