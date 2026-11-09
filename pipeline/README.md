# Synthetic-speaker training pipeline (frozen core, one slot)

Version 3 adds the source track (below). Versions 1-2: two entries share one core: continued training from the 3.11 checkpoint (`train_caarma_vox1_3p11_placed_ft.py`) and
from-scratch training with identities rebuilt each epoch (`train_caarma_vox1_3p11_live_identity.py`). Data, model,
real AM-Softmax, optimiser and schedule, validation with the source AMP scorer, checkpointing, prepare and launchers
come from the source-aligned 3.11 recipe and are frozen.

## What an experiment may change (the slot)

- `pipeline/arms.py`: add an arm (registered arms are frozen).
- a new synthetic module `criterion/<name>_identity_loss.py` or `criterion/<name>_identities.py`;
- its identity data under `data/`;
- its config `config_psc_vox1_3p11_{ft,live}_<arm>.yaml` (differs from the reference only in the slot fields);
- its launcher `scripts/psc/train_vox1_3p11_{ft,live}_<arm>.slurm` (the arm template with the arm name);
- its tests `tests/test_slot_<name>.py`.

Everything else is listed with its sha256 in `pipeline/core_manifest.json`. `python tools/pipeline_guard.py check`
fails when a core file, a registered arm or the synthetic weight changed, or a new file lies outside the slot.
Changing the core is a new pipeline version (`write --reason`), and its baselines are rerun before any comparison.

## Source track (v3): Full CAARMA with one generator replaced

`train_caarma_vox1_3p11_source.py` runs the unchanged `train_paper_aligned.py` (the 3.11 recipe of Job 44709891:
L_syn at weight 1/num_spk, HuBERT Mixup Discriminator, paired D/G, dynamic lambda_adv, source scorer) with its Task
subclassed. An arm in `pipeline/arms.py` `SOURCE_ARMS` replaces only `helper.mixup_avg.mixup_data_euc_avg`, the
function that makes the synthetic speakers, from its start epoch; `mixup` is the source itself (Job 44709891 is its
run). The slot: a generator `criterion/<name>_generator.py` (same call and return as the source function; gradients
only through the source path), `config_psc_vox1_3p11_source_<arm>.yaml` (the 3.11 config except save_dir, title,
generator_arm, experiment_branch), `scripts/psc/train_vox1_3p11_source_<arm>.slurm`, `tests/test_slot_<name>.py`.
Gate: the slot tests, `tools/source_generator_offline_check.py` on the frozen 3.11 embeddings, and
`tools/source_generator_rehearsal.py` (DDP, 16-mixed, real HuBERT-D, fake audio, generator from epoch 1, checkpoint
reload) on Kaggle 2 x T4.

The synthetic-loss contract below is for the ft and live tracks. Its claim that scale invariance "cannot grow
embedding norms" is wrong: a scale-invariant loss has gradients orthogonal to x, and every such step lengthens x
(norm-drift probe 50357345); the ft/live synthetic weight 0.5 is about 600 times the source's 1/num_spk.

## Synthetic-loss contract

`loss(x, label) -> (loss, samples)`; sees x only through `unit(x)` like the source AM-Softmax (scale-invariant, so it
cannot grow embedding norms and overflow the source fp16 scorer, as 50319952 did); builds its constants on the input's
device (50264522/50264525 failed on CPU constants); returns float32 under fp16 autocast.

## Gate before every PSC submission (no local CPU runs)

1. `tools/pipeline_guard.py check`: PASS.
2. Kaggle private kernel, 2 x T4, Python 3.11 with the PSC versions (torch 2.1.2 cu121, lightning 2.5.0.post0):
   the unit tests, then `tools/gpu_rehearsal.py` for every arm to be submitted. The rehearsal runs the production
   config, identity files, `runtime_probe`, `build_task`, `slim_init`, `trainer_for` (DDP, 16-mixed), validation with
   source scoring, checkpoint save and reload, on fake audio for 1211 speakers, with the placement hook forced from
   the second epoch. Every arm must PASS.
3. Stage the same commit, compare hashes, doctor, dry-run, review receipt (schema v2) citing the Kaggle evidence,
   submit once.

What the gate cannot cover, and the job checks before training: real VoxCeleb decoding and protocol audit, the real
3.11 checkpoint and its 3.11 +- 0.05 EER, NCCL on 4 V100s. Long-run behaviour (norm growth over epochs, scientific
outcome) is only seen in the run; fp16 overflow counts are logged every validation.
