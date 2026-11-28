# Branch cleanup and what the refactored code keeps

Proposal, 28 Nov 2026. Nothing has been deleted. Full list: `docs/branch_inventory_20261128.csv` (one row per local branch: last commit date, commits ahead of `main`, on `origin`, worktree, uncommitted files, result records at the tip).

## 1. Where we are

- **285 local branches** (137 also on `origin`) and **31 worktrees**. 182 are older `exp/...` branches (July–Sept), 52 `exp/psc/vox1/...`, 15 `exp/psc/vox1v2/...`, 17 `repro/...`, 9 `research/...`, 5 `diagnostic/...`.
- **86 branch tips are the exact commit of a recorded run** (result JSON with that `COMMIT`). Those commits must stay reachable, or the run records stop being reproducible.
- **8 worktrees have uncommitted work** and must not be removed as they are:

| Branch | Uncommitted files | What it is |
|---|---|---|
| `exp/psc-cluster-random4` (main checkout) | 134 | weekly site, slides, board, incident reports, analyses, literature notes |
| `exp/psc/vox1/source-reparam-speaker-20261124` | 13 | the speaker-as-distribution generator (pipeline v6), staged |
| `exp/psc/vox1/source-repulsor-diffusion-20261109` | 9 | repulsor diffusion gate files |
| `exp/psc/vox1/position-tgrad-pilot-20261021` | 2 | t-gradient pilot |
| `exp/psc/vox1/3p11-full-crp-single-gpu` | 3 | single-GPU CRP |
| `exp/psc/vox1/single-gpu-full309-resume-callback-api-fix-20261002` | 2 | resume fix |
| `exp/psc/vox1v2/full-caarma-resume-callback-api-fix-20261002` | 1 | resume fix |
| `exp/psc/vox1/single-gpu-full309-equalbatch` | 2 | equal-batch run |

## 2. Proposed procedure (each step needs approval)

1. **Save uncommitted work first.** Commit each dirty worktree on its own branch as `wip: preserve before cleanup`. For `exp/psc-cluster-random4`, move the site, slides, notes and incident files to a new `workspace/notes-site` branch.
2. **Archive every branch as a tag.** `archive/<branch-name>` → same commit, for every branch except the keep list below. Push the tags to `origin`. After this, no commit is lost, and any old experiment can be checked out again from its tag.
3. **Delete branch refs:** first the local branches, then the `origin` branches (after the tags are confirmed on `origin`). Remove clean worktrees of archived branches.
4. **Result:** a short branch list, and every old run still reachable through `archive/...`.

**Keep as branches:**

| Branch | Why |
|---|---|
| `main` | target of the refactor |
| `refactor/plan-draft` → `refactor` | the refactor itself |
| `workspace/notes-site` (new) | site, board, slides, notes, incident reports |
| `exp/psc/vox1/source-reparam-speaker-20261124` | until the distribution generator is ported into the refactor |

## 3. What the refactored code keeps

Measured on the 3.11 recipe (best Vox1-O EER, single seed; runs differ by up to 0.21 on their own):

| Component | Result | Clear effect? |
|---|---|---|
| CAARMA recipe (MFA-Conformer, fbank, AM-Softmax, midpoint mixup, HuBERT-D, lr schedule) | 3.11 | the baseline |
| No synthetic speakers at all | 3.27 | no (within noise) |
| Synthetic loss without discriminator | 3.08 | no |
| Projection-D | 3.20 | no |
| CRP / CRP + SLERP + Projection-D | 3.23 / 3.05 | no |
| Memory bank K = 5 / 20, loss weight 0.01, PK 10×5, E7, E9, R1 residuals | 3.17–3.29 | no |
| E8 (5×10, distinct videos) | 3.54 | **yes, worse** |
| Midpoint-like classes in the real softmax | 3.13 → 4.36 | **yes, worse** |
| Simplified setup (no D, weight 0.5): midpoint vs none | 3.64 vs 3.19 | **yes, worse** |

By a strict "clear positive effect" rule, **nothing beyond the baseline qualifies**; the clear effects are all negative. So the keep rule is:

1. **Everything needed to reproduce 3.11:** MFA-Conformer, fbank, AM-Softmax, midpoint generator, HuBERT mixup-D, optimiser and λ_adv schedule.
2. **Everything the joint framework needs:** ReDimNet encoder, PaCMAP / ParamRepulsor structure loss, diffusion generator, speaker-as-distribution generator, Vox2 loader with M4A, and a **persistent class registry** (the CRP table, because each synthetic speaker needs many samples).
3. **Cheap controls as config options:** `generator: none`, `critic: none`, shared vs separate softmax.

**Not ported** (still available from `archive/...` tags): SLERP, Projection-D, memory-bank partners, PK sampler variants, live-identity and placed-shaped trainers, the forked trainer scripts, and the per-experiment validation whitelists.
