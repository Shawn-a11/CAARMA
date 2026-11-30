# Refactor plan: one codebase, every experiment a config

Draft, 28 Nov 2026. Based on the 27 Nov discussion and a survey of the current code. Meant to be edited together and merged with the plan on the `refactor` branch.

## 1. What we agreed

1. Every experiment runs from **one codebase** by changing **only a config file**. No branch per experiment.
2. Configs have a **schema with validation** (typed, unknown keys rejected), not a loosely read YAML dict.
3. Each part of the model sits behind a **base class with swappable implementations**, chosen by name in the config. Adding a method means adding one subclass, not editing the trainer.
4. Each resolved config gets a **hash**, which is the experiment's identity (run directory, logs, results), so runs never get mixed up.
5. The refactor must **not change behaviour**. We prove that before running anything new: first reproduce the baseline, then run the 10–15 experiment configs, scheduled whenever GPUs are free.

## 2. What the code looks like now

| | `main` (`65f0366`) | Reproduction line (`9130872`, pipeline v5) |
|---|---|---|
| Trainers | `train.py` (453 lines, close to the official CAARMA) | 8 trainer scripts: `train.py` (480), `train_paper_aligned.py` (532, the 3.11 recipe), `train_source_faithful.py` (465), five `train_caarma_vox1_3p11_*.py` (204–388) |
| Configs | `config.yaml` | 15 YAML files; the 3.11 baseline is `config_psc_vox1_paper_aligned.yaml` |
| Config loading | raw `yaml.load` | `helper/config_utils.load_experiment_config`: expands env vars and checks paths, but has no schema. Each trainer adds its own `validate_config` / `ALLOWED_DIFFERENCES` whitelist. |
| Component choice | string dispatch in `model/model_build.py`, `criterion/build_criterion.py`, `feature/build_feature.py` | same, plus `pipeline/arms.py` (an arm registry) and `tools/pipeline_guard.py` (hash of frozen core files) |

The main problem is **duplication**: each experiment family forked a whole trainer, so a fix in one doesn't reach the others, and comparing two experiments means comparing two scripts. `pipeline/arms.py` + `pipeline_guard.py` are an early version of the registry + hash idea and can be folded into the new design.

**Baseline to preserve:** CAARMA 3.11% Vox1-O EER, from `train_paper_aligned.py` + `config_psc_vox1_paper_aligned.yaml`. MFA-Conformer, AM-Softmax (m 0.2, s 30), lr 2e-3, 2,000 warm-up steps, decay ×0.5 after epoch 16, 30 epochs, batch 50, 3 s crops, HuBERT mixup discriminator, 16-mixed precision. Trained from scratch on 4×V100-32, single seed, under a 9-hour job limit. Run-to-run noise is up to 0.21 EER.

## 3. Target design

### 3.1 Slots (one base class each)

| Slot | Base class | Implementations to port first | Added later |
|---|---|---|---|
| Features | `FeatureExtractor` | fbank, mfcc | — |
| Encoder | `SpeakerEncoder` | MFA-Conformer, ECAPA-TDNN, RawNet, SKA-TDNN | ReDimNet (frozen / LoRA / full) |
| Speaker loss | `SpeakerLoss` | AM-Softmax (real + synthetic heads) | AAM-Softmax, shared real+synthetic softmax |
| Synthetic generator | `SyntheticGenerator` | none, midpoint mixup, parent-SLERP, CRP / fresh-CRP, placed | speaker-as-distribution (reparam), diffusion |
| Realism critic | `RealismCritic` | none, HuBERT mixup-D (GAN), Projection-D | — |
| Structure loss | `StructureLoss` | none | PaCMAP / ParamRepulsor on embeddings |
| Batch sampler | `BatchSampler` | random, PK (P speakers × K utterances) | — |
| Optimiser + schedule | `OptimSchedule` | AdamW + warm-up + step decay; dynamic λ_adv | — |

**One deviation from the meeting sketch:** in CAARMA the GAN does not *make* synthetic speakers. Mixup makes them, and the GAN only judges whether they look real. So "GAN vs diffusion" is really two slots: **how synthetic speakers are made** (`SyntheticGenerator`: midpoint, CRP, distribution, diffusion) and **how realism is enforced** (`RealismCritic`: none, GAN, Projection-D). Keeping them separate lets us run combinations such as diffusion + no critic, or midpoint + GAN (= CAARMA), without writing new code.

### 3.2 Registry

```python
@register("generator", "midpoint")
class MidpointGenerator(SyntheticGenerator): ...
```
The config names an implementation and its parameters:
```yaml
generator: {name: midpoint, params: {}}
critic:    {name: hubert_mixup_d, params: {lr: 2.0e-4, lambda_adv: dynamic}}
```
An unknown name fails at load time, and the error lists the registered names.

### 3.3 Config system

- **Typed schema:** pydantic v2 models (or dataclasses with OmegaConf), one per slot plus `data`, `train`, `eval` and `compute`. Unknown keys, wrong types and out-of-range values are rejected at load time, before any GPU time is spent.
- **Composition:** `configs/base/caarma_3p11.yaml` holds the baseline; each experiment file holds only its differences. A `--set a.b=c` command-line override is for debugging, not for real runs.
- **Cross-field checks**, e.g. `num_spk: auto` must match the manifest, a ReDimNet encoder needs its pretrained weights, a frozen encoder with no trainable head is an error.
- **Resolved config:** the fully merged and expanded config is written into the run directory.

### 3.4 Experiment identity

- `run_hash` = sha256 of the canonical JSON of the resolved **scientific** config (sorted keys). Paths, titles and logging options are excluded, but anything that can change results is included: seed, devices, precision, batch size.
- Run directory: `runs/<experiment-name>-<hash8>/` containing the resolved config, git commit, environment, logs, checkpoints and the final result JSON.
- Starting a run whose hash already has a finished result is refused (no silent duplicates). A rerun needs an explicit `rerun_tag`.
- The cluster submission receipt records the commit plus the config hash, replacing the current branch-based identity.

### 3.5 One entrypoint, one trainer

- `python -m caarma.train --config configs/experiments/<x>.yaml` and `python -m caarma.eval ...`.
- A single LightningModule built from the slots. The training step calls slot hooks (`generator.sample`, `critic.d_step`/`g_step`, `structure.loss`) in a fixed order. **No experiment-specific `if` branches in the trainer.**

## 4. Migration, step by step

Each step ends with a check. No step changes behaviour until step 4.

| Step | Work | Check (where it runs) |
|---|---|---|
| **0 Freeze the reference** | Tag the 3.11 recipe commit. Record a **golden trace**: fixed seed, a small fixed batch list, per-step losses / grad norms / λ_adv for the first ~200 steps, plus initial weight hashes and the checkpoint key list. | Trace recorded on a GPU (Kaggle gate or Delta), never on a laptop CPU. |
| **1 Config system** | Schema, loader, composition and hash. Port the 3.11 config. | Unit tests: the resolved new config matches the old dict on every reference key; unknown keys fail; the hash is stable across key order. |
| **2 Registry + base classes** | Wrap the existing code as implementations (adapters first, rewrites later). | Each component builds from config; shapes and parameter counts match the old builders. |
| **3 Unified trainer** | One LightningModule built from slots. | **Parity:** the new trainer reproduces the golden trace (same losses within fp16 tolerance for 200 steps, same checkpoint keys, save → reload → identical eval). Then **one full run** of the 3.11 config; it should land within the 0.21 noise band. |
| **4 Port experiment families** | none, midpoint, SLERP, CRP / fresh-CRP, Projection-D, placed, distribution (reparam), repulsor diffusion become configs. Delete the forked trainers once each has parity. | Short parity trace against each old trainer, not a full retrain. |
| **5 New framework parts** | ReDimNet encoder (frozen / LoRA / full), PaCMAP structure loss, diffusion generator, Vox2 data loader. | Real WAV **and M4A** decoding through the training loader with workers; one smoke run per new config (train → validate → checkpoint → reload → result JSON). |
| **6 Schedule** | A list of configs → submissions keyed by hash; finished hashes are skipped. | Dry-run prints each job's hash, resources and command before anything is submitted. |

## 5. Tests that stay in CI

- Config: validation errors, composition, hash stability.
- Components: every registered implementation builds from a minimal config and runs a forward pass on random input.
- Trainer: a 2-step train + validate + checkpoint-reload smoke test on a tiny synthetic batch.
- Parity: the golden-trace comparison, on GPU, run before any change to the trainer or a shared component is merged.

## 6. Rule changes to agree on

Our current `AGENTS.md` requires one branch per experiment (`exp/psc/<dataset>/<purpose>`) and a frozen-core pipeline guard. Under this plan:
- **Code** changes go through branches and pull requests into `main`.
- **Experiments** are config files under `configs/experiments/`, identified by config hash + commit.
- The pipeline guard becomes: the trainer and shared components are protected by the parity test; new experiments may only add configs or new registered implementations.
- The other verification rules stay (real decoding through the loader, startup to completion, checkpoint reload, honest local-vs-cluster PASS).

## 7. Division of work (proposal)

- **Config system, registry, hashing** (steps 1–2): the collaborator who proposed the design.
- **Golden trace, porting CAARMA components, parity tests, baseline rerun** (steps 0, 3, 4): Shawn, who knows the current trainers.
- **New parts** (step 5): split after step 3 passes.
- **Papers:** all six papers in section E of the board (HyperFace, INSIDE, Feature Transfer, RCG, REPA-E, MemVir) have been read; notes are in `results_psc/literature_deepread_20261122/notes.md`. New reading should focus on diffusion design for embeddings and conditional generation of many samples per class.

## 8. Status (28 Nov)

Steps 1–2 started, using the author's 3.09 source (`caarma_original/`) and the 3.11 trainer (`train_paper_aligned.py`) as the reference behaviour:

- `caarma/config.py`: typed schema (dataclasses, no new dependency), `base:` composition, `${ENV}` expansion, unknown-key and type errors, `run_hash` / `run_id`.
- `caarma/registry.py`: six slots (`features`, `encoder`, `loss`, `generator`, `critic`, `structure`) with strict per-component params.
- `caarma/components/`: `fbank`; `mfa_conformer`, `ecapa_tdnn`; `am_softmax`; generators `none`, `midpoint`; critics `none`, `hubert_mixup_d` (paired / source schedule, sum / mean reduction, dynamic / fixed λ_adv as params); structure `none`.
- `configs/base/caarma_3p11.yaml` plus three experiments: `caarma_3p11`, `no_synthetic`, `no_critic`.
- Tests: `tests/test_config_system.py` (config) and `tests/test_component_parity.py` (new loss / generator / critic vs the old code, numbers and gradients). **Not run yet**; they need a GPU host or Kaggle.

Found while porting: `build_criterion` passed `m=`/`s=` but `amsoftmax_gan` reads `margin`/`scale`, so `am_margin`/`am_scale` were always ignored. No past result changes, because the defaults were the values used, but the new loss honours them.

Mapped from the 3.11 trainer into explicit critic params: the paired D→G schedule; summed rather than averaged BCE terms; λ_adv carried across batches; the real/fake concatenation order; and warm-up on the main learning rate only.

Step 3 (29 Nov): `caarma/train.py`, one trainer for every config; `tools/golden_trace.py` (old vs new trainer, same weights and synthetic audio) submitted on Delta as job 24728557.

Ported next (29 Nov), each a config switch:
- **`dataset` slot** (`manifest_audio`): the 3.11 loaders unchanged, plus `check_decoding` (decodes real files of every format in the manifest through the training dataset, checks the sample rate, crop and labels) and the embedding pass used for fitting generators.
- **Shared softmax** (`synthetic.shared_softmax`, `shared_start_epoch`): one AM-Softmax over real and synthetic classes; real recordings see the synthetic speakers as negatives.
- **`distribution` generator** (the speaker-as-distribution idea, maths unchanged from the v6 branch) through a generic fit-at-epoch hook: embed the training set, fit on rank 0, broadcast, save in checkpoints, restore on resume. Diffusion will use the same hook.
- Configs: `distribution_gaussian`, `distribution_residual`, `shared_softmax_midpoint` (known-bad control), `shared_softmax_distribution`.
- Tests (GPU): `test_new_slots.py`, `test_reparam_speaker_generator.py` (ported), `test_trainer_smoke.py` (real WAV files end to end: decoding with workers, generator fit, shared softmax, EER, checkpoint reload).

Also (29 Nov):
- **`crp` generator**: the fresh-CRP of the 3.05 run, with its state machine (`tools/fresh_crp_state.py`) unchanged. It needed a per-batch generator lifecycle (`on_epoch_start`, `begin_batch` with the loader batch, one plan shared by D and G, `end_batch` commit, any picklable checkpoint state), now part of the generator interface. Config `crp`. Test `tests/test_crp_generator.py`, including the same samples as the old CRP loss on identical inputs.
- **`tools/delta_launch.py`**: a list of configs → run_id / hash / GPUs / maximum SU. It refuses dirty commits, placeholder paths, and runs already finished or queued; `--stage` writes one job script per config into a code snapshot. Delta paths go in `scripts/delta/paths.env` (still TODO until the data location is agreed).

Ported (29 Nov), not yet run on GPU:
- **`encoder: redimnet2`**: the official ReDimNet2 code (`third_party/redimnet2_official`, PalabraAI/redimnet2 @ cdc8756, MIT) and the `b6-vox2-lm.pt` checkpoint, loaded exactly with a SHA-256 check. Modes `full`, `frozen` (eval mode, fixed BatchNorm statistics) and `lora` (`caarma/components/lora.py`: frozen base + LoRA on Linear and 1x1 conv layers, exactly the base model at step 0). Paired with `features: waveform`.
- **`structure: pacmap`**: PaCMAP / ParamRepulsor pair loss on the batch embeddings, using the same terms as the v5 `repulsor_loss`. Neighbours are same-speaker utterances; `variant: pacmap` uses the three-phase PaCMAP weights by epoch; `variant: repulsor` uses the final ParamRepulsor weights with hard negatives. It has its own random generator.
- **`generator: repulsor_diffusion`**: the v5 arm (ParamRepulsor placement + diffusion residuals, maths unchanged) through the fit hook. The diffusion network is kept out of the task's parameters.
- Configs: `configs/base/redimnet2_b6.yaml` (provisional batch / lr / data, to settle with Massa), `redimnet2_frozen_check`, `redimnet2_lora`, `redimnet2_lora_pacmap`, `redimnet2_lora_pacmap_diffusion` (joint framework draft), `repulsor_diffusion`, `pacmap_3p11`.
- Tests: `tests/test_remaining_components.py`.

Added (29 Nov), not yet run on GPU: **`generator: identity_diffusion`**, our reading of Massa's joint framework. Until now the only diffusion in the code modelled utterance residuals; nothing created new speakers.
- Identities: a diffusion over the class directions, or a Gaussian control. Recordings: a conditional diffusion, or the speaker-as-distribution model.
- `auxiliary_loss` (new generator hook) adds the diffusion loss to the total. `joint: true` also trains the encoder; `joint: false` is the stop-gradient arm.
- Kept identities must be as close to their nearest real speaker as real speakers are to each other (quantiles recomputed at every refresh), and not crowd each other. Rejections are counted and logged.
- Its samples are detached, so the trainer refuses to build it without the shared softmax.
- Configs: `joint_control`, `joint_diffusion`, `joint_diffusion_stopgrad`, `joint_diffusion_distribution`, `joint_gaussian_identity`. Test: `tests/test_identity_diffusion.py`, plus a trainer smoke test.

**Fixed (30 Nov), `structure: pacmap`:** neighbours were same-speaker pairs in the batch, and a random batch of 50 from 1,211 speakers holds about one, so the loss almost only repelled (the earlier tests used four utterances per speaker and missed it). Now `neighbour_source: bank` (default) adds each speaker's 4 most recent embeddings as detached neighbour candidates (only the anchor moves; gathered from every rank; saved in checkpoints). The batch-only behaviour stays available as `neighbour_source: batch`. Regression: `PaCMAPRandomBatchTest` (random batches of 50 from 1,211 speakers: about 4% of anchors have a neighbour from the batch alone, over 95% with the bank).
- The joint-framework base (`configs/base/joint_diffusion.yaml`) now includes the structure loss, as on the board (section B); `joint_diffusion_no_structure` measures what it adds. Main run: `joint_diffusion` (joint training, Massa's choice on 30 Nov); `joint_diffusion_stopgrad` stays as the ablation.
- **2-D map (30 Nov, user's decision):** the diffusion works in 192-d; PaCMAP is shown in 2-D. `space: map` (default) chooses every pair in the 192-d embedding space and computes the loss on 2-D coordinates from a small head (192 → 256 → 256 → 2), as parametric PaCMAP does. The head trains with the encoder and is dropped at inference. `coordinates()` maps any embedding, real or synthetic, for plots. `space: embedding` (the previous behaviour) is the ablation `joint_diffusion_structure_embedding`. Tests: `PaCMAPMapTest` (gradients reach the encoder and the head; training the head separates 20 speakers in 2-D; bank neighbours in map space).
- The trainer logs a structure loss's `stats()` (here `structure_anchors_with_neighbour`). This touches the trainer, so the golden trace is repeated.

Open with Massa: does the diffusion generate map coordinates or embeddings (`identity_diffusion` assumes embeddings), the training data for the joint framework (Vox2), and the ReDimNet2 fine-tuning recipe.

**Step 0 + 3 verified (29 Nov, Delta job 24747687, commit `a1ccb6e`):** the unified trainer reproduces the 3.11 trainer **bit for bit** in fp32 and 16-mixed. Every logged value at every one of 36 D+G steps (3 epochs, warm-up and LR decay included) and every final parameter is identical. All 41 unit tests pass, including the end-to-end smoke test on real WAV files. Getting there took four fixes, each with an incident record: working directory, missing `librosa`, HuBERT train mode, fp32 margin + generator call order.

**Open readings as arms (30 Nov), not yet run on GPU** (list: `docs/experiment_arms.md`):
- `generator: identity_diffusion` gains `identity: coordinate` (a map-coordinate diffusion, then a 192-d identity for the coordinate; checked by `coordinate_error`), `recordings: residual` (borrowed real variation with the encoder's gradient; `borrow_gradient: false` keeps the samples but cuts the gradient), and `denoise_recordings` (the utterance denoiser as a loss only).
- `structure: pacmap` gains `train_encoder: false`, which turns the map into a display only.
- `critic: redimnet_space`, ReDimNet in place of HuBERT: a frozen ReDimNet2 teacher, a bridge fitted on real pairs, and a small discriminator in that space.
- `encoder: redimnet2` gains `output_head`, a linear head initialised to the identity.
- Trainer hooks, inactive on the baseline path: `generator.connect(structure)`, `critic.begin_batch(waveform)`, `critic.stats()`, and critic `eval_prefixes`. The trainer changed, so the golden trace is repeated.
- Configs: `r1_gaussian`, `r2_borrowed`, `r2_borrowed_detached`, `r2_borrowed_weight_1n`, `r3_diffusion_identity`, `joint_diffusion_coordinate`, `joint_diffusion_structure_display`, `joint_diffusion_persistent`, `joint_diffusion_weight01`, `joint_borrowed`, `joint_borrowed_denoiser`, `caarma_redimnet_critic`, `redimnet2_full`, `redimnet2_head`, `redimnet2_full_pacmap_diffusion`, `redimnet2_head_pacmap_diffusion`.
- Tests: `tests/test_experiment_arms.py` (each arm changes only what it declares, hashes are unique; torch-free) plus GPU tests for every switch and two trainer smoke tests.

## 9. Compute

- **PSC Bridges-2:** offline for migration until about 14 Dec.
- **NCSA Delta** (`bcey-delta-gpu`): about 1.1K GPU-hours left for the whole group, so save it for the parity trace and the single baseline rerun.
- **Kaggle 2×T4:** unit tests and short parity traces.
