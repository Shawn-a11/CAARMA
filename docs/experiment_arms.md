# Experiment arms: every open reading as a config

30 Nov 2026. The meetings (18 and 24 Nov) leave several points open, and Massa's written formulation has not arrived. Each open point is a switch in the code, so every reading runs from the same commit as its own config, identified by its hash. Each arm changes **one thing** from its parent. `tests/test_experiment_arms.py` checks this by comparing each resolved config with its parent's, and it also checks that no two configs share a hash.

None of these arms has been trained. They all still need a GPU check (unit tests + trainer smoke test + golden trace) before any run.

## A. Our idea, one change at a time (3.11 recipe, no critic, no PaCMAP)

Shared setting: `configs/base/new_speakers.yaml`. New speakers join the real softmax at epoch 16. Before that, every arm is identical to R0. The only exception is R3, whose denoisers train from epoch 0 without reaching the encoder or W. Because of this, R1–R3 could later branch from R0's epoch-15 checkpoint, which needs a full resume (not written yet).

| Arm | Parent | One change | Question |
|---|---|---|---|
| `no_synthetic` (R0) | `caarma_3p11` | no synthetic speakers, no critic | Is the old 3.27 reproduced on this data? |
| `r1_gaussian` | R0 | Gaussian identities; recordings = fixed offset + Gaussian variation | Do new speakers help at all? |
| `r2_borrowed` | R1 | recordings **borrow the variation of a real recording** in the batch | **Does our idea help?** |
| `r2_borrowed_detached` | R2 | same samples, gradient cut | R2 − this = the gradient path; this − R1 = realism alone |
| `r2_borrowed_weight_1n` | R2 | synthetic-loss weight 1/N (CAARMA's) | What the larger weight does |
| `r3_diffusion_identity` | R2 | identities from the 192-d diffusion | Does diffusion place speakers better than a Gaussian? Run only if it wins offline. |

**Provisional:** the synthetic-loss weight is 0.1 (1/1211 makes the recordings almost inert, and 0.5 overflowed in fp16 before). It must be fixed before R1, using a short stability check that does not look at EER, and then kept the same across R1–R3.

## B. Readings of the joint framework (board section B)

Parent: `joint_diffusion` (the main run, as decided: joint training, diffusion in 192-d, PaCMAP on a 2-D map).

| Open point | Arm | One change from its parent |
|---|---|---|
| Does diffusion generate **192-d embeddings or map coordinates**? | `joint_diffusion_coordinate` | A diffusion draws a 2-D coordinate, and a second diffusion draws a 192-d identity for that coordinate. The run logs `coordinate_error` vs `coordinate_error_shuffled`: if they are equal, the coordinate does not control the identity. |
| Is PaCMAP a **training loss or a display**? | `joint_diffusion_structure_display` | The map head trains on detached embeddings, so the encoder gets no PaCMAP gradient but the run still produces a map. |
| | `joint_diffusion_no_structure` | No PaCMAP at all. |
| | `joint_diffusion_structure_embedding` | PaCMAP on the 192-d embeddings instead of the map. |
| Does joint training mean the **diffusion loss reaches the encoder**? | `joint_diffusion_stopgrad` | Stop-gradient (REPA-E). Ablation only. |
| Diffusion vs a simple generator | `joint_gaussian_identity` | Gaussian identities. Recordings still come from diffusion. |
| Are new speakers a **fixed registry** or redrawn? | `joint_diffusion_persistent` | The identities drawn at epoch 16 are kept for the rest of the run (default: redrawn every 5 epochs). |
| Recordings: diffusion, fitted distribution, or borrowed | `joint_diffusion_distribution` | Fitted distribution. |
| | `joint_diffusion_weight01` → `joint_borrowed` | Weight 0.1, then borrowed variation. The encoder trains through the borrowed recordings, and the diffusion loss reaches only W. |
| | `joint_borrowed_denoiser` | The utterance denoiser is still trained as a loss, so the diffusion loss reaches the encoder again. |

## C. Discriminator

| Arm | Parent | Change |
|---|---|---|
| `no_critic` | `caarma_3p11` | No discriminator (old 3.08). |
| `caarma_redimnet_critic` | `caarma_3p11` | **ReDimNet replaces HuBERT.** The real audio goes through a frozen ReDimNet2-B6 to give a target point. A linear bridge learns to map our real embeddings onto those targets, and a small discriminator judges real vs synthetic in that space. Neither the bridge loss nor the discriminator loss reaches our encoder. The schedule and λ_adv are the same as in 3.11. B6 was trained on VoxCeleb2, which must be stated next to any result. Realism alone rewards copies, so check the distance to the nearest real speaker on every run. |

## D. Encoder (ReDimNet2-B6)

| Arm | Parent | Change |
|---|---|---|
| `redimnet2_lora` | base | LoRA |
| `redimnet2_full` | `redimnet2_lora` | Full fine-tuning. |
| `redimnet2_head` | `redimnet2_lora` | Frozen, plus a trainable linear output head (identity at step 0, kept at inference). A frozen encoder without a head cannot change its EER. |
| `*_pacmap_diffusion` | the matching control | The joint framework on each encoder mode. |

## E. GeoVirt modules & controls (ICML 2027 blueprint, `docs/geovirt_icml2027_blueprint.md`)

| Arm | Parent | Change | Question |
|---|---|---|---|
| `center_loss_control` | `no_synthetic` | `structure: center_loss` (EMA $\mu_y$ contraction from epoch 16, no virtual classes) | Separates pure radial intra-class contraction from virtual-class neighborhood competition. |
| `geovirt_ema_mean` | `r2_borrowed` | `residual_base: ema_mean` | Online EMA empirical mean $\mu_y$ vs classifier weight $W_y$ minus frozen offset. |
| `geovirt_pure_tangent` | `geovirt_ema_mean` | `use_identity_offset: false` | Pure norm-preserving Riemannian parallel transport ($\langle\tilde x_i, w_{\tilde c}\rangle = \langle x_i, \mu_{y_i}\rangle$). |
| `geovirt_subspace_gaussian` | `geovirt_pure_tangent` | `subspace_dim: 32` | Low-rank PCA top-32 subspace + PPCA isotropic residual placement (safe when $N < D$). |
| `geovirt_subspace_diffusion` | `geovirt_subspace_gaussian` | `identity: diffusion` | Top-32 PCA subspace MLP denoiser (stop-grad) vs Subspace-Gaussian control. |
| `geovirt_detached` | `geovirt_subspace_gaussian` | `borrow_gradient: false` | Cuts the encoder gradient through parallel transport. |
| `geovirt_partial_fc_10k` | `geovirt_subspace_gaussian` | `bank_size: 10000`, `neg_classes_per_batch: 4096`, `mutual_crowding: none` | Partial Virtual FC negative sampling decoupled from 1k-scale mutual crowding cutoff (calibrated neg/pos sum ~0.115×). |

## What the switches do not settle

- **What "joint" means once recordings are not made by diffusion.** `joint_borrowed` and `joint_borrowed_denoiser` are the two readings we can think of; Massa may mean something else.
- **Training data** (Vox1 or Vox2) and **the success criterion.** These are data and evaluation choices, not switches in the model.
- One seed: only differences of about 0.2 EER or more can be detected. Arms within that band of each other count as no difference.

## Suggested order

1. GPU check of this commit (tests + golden trace).
2. Offline on the saved 3.11 embeddings: the 192-d diffusion vs Gaussian (decides whether to run R3 and `joint_gaussian_identity`), then the stability check that fixes the synthetic-loss weight.
3. R0 → R1 → R2 (+ `r2_borrowed_detached`).
4. `joint_diffusion` with `joint_diffusion_structure_display`, then the other B arms that Massa's answers leave open.
