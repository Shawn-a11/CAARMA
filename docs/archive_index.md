# Archived branches

All old branches are kept as `archive/<branch>` tags (28 Nov 2026), so nothing is deleted. To look at one:

```
git log -1 archive/<branch>            # what it was
git switch -c <new-name> archive/<branch>   # work from it again
git tag -l 'archive/exp/psc/vox1/*'     # list a family
```

`best EER` is shown when a recorded run points at the tag's exact commit. Full columns (commits ahead of main, worktree, remote) are in `branch_inventory_20261128.csv`.

## exp (182)

| date | tag | commit | best EER | last commit |
|---|---|---|---|---|
| 2026-11-01 | `archive/exp/psc-cluster-random4` | `195e7e2` |  | analysis: VoxCeleb2 test report with bootstrap intervals over 118 speakers |
| 2026-09-01 | `archive/exp/innovation-task-aligned-crp-reuse-diagnostic` | `b94bc7c` |  | Add task-aligned CRP diagnostic gate |
| 2026-08-31 | `archive/exp/psc-paper309-star-ablation-full-slerp-crp-mlpd-projection` | `86055f4` | 3.2 | Fix Paper-Star PSC launchers |
| 2026-08-30 | `archive/exp/psc-tuned-lr2e3-decay16-mlpd-control` | `afc5c8d` | 3.24 | Add tuned lr2e3 MLP-D control |
| 2026-08-30 | `archive/exp/psc-tuned-lr2e3-decay16-missing-ablation-controls` | `edbc645` |  | Match one-shot control to fixed-NN pairing |
| 2026-08-30 | `archive/exp/psc-tuned-lr2e3-decay16-method-controls` | `a99e318` |  | Add optimizer-matched CAARMA method controls |
| 2026-08-30 | `archive/exp/psc-tuned-lr2e3-decay16-fixednn-projection-xavier` | `5670d8e` | 3.24 | Add tuned fixed-NN Projection-D Xavier control |
| 2026-08-30 | `archive/exp/psc-tuned-lr2e3-decay16-crp-projection-xavier` | `851f8fc` | 3.19 | Add tuned CRP Projection-D Xavier arm |
| 2026-08-30 | `archive/exp/psc-tuned-lr2e3-decay16-crp-projection-slerpinit` | `7b0c831` | 3.25 | Add tuned CRP Projection-D SLERP-init arm |
| 2026-08-30 | `archive/exp/psc-tuned-lr2e3-decay16-ablation-projection-crp-concat-xavier` | `79d8991` | 3.12 | Match one-shot control to fixed-NN pairing |
| 2026-08-30 | `archive/exp/psc-tuned-lr2e3-decay16-ablation-persistence-oneshot-projection-xavier` | `611ec9e` | 3.12 | Match one-shot control to fixed-NN pairing |
| 2026-08-29 | `archive/exp/psc-table2-id6-full309-lr2e3-decay-e16` | `f602804` | 3.11 | Add optimizer-matched full CAARMA Table 2 ID6 arm |
| 2026-08-29 | `archive/exp/psc-table2-id3-at-lr2e3-decay-e16` | `48af482` |  | Add optimizer-matched Table 2 AT-only arm |
| 2026-08-29 | `archive/exp/psc-table2-id2-lsyn-lr2e3-decay-e16` | `5e8c5e2` | 3.08 | Add optimizer-matched Table 2 Lsyn-only arm |
| 2026-08-28 | `archive/exp/psc-vox1v2-full-crp-slerpinit-projection-source-schedule` | `9c6dc9f` | 0.86 | Run Vox1+2 CRP SLERP-init Projection-D transfer |
| 2026-08-28 | `archive/exp/psc-mfa-lr2e3-wd1e6-from-job44607056` | `09d30f1` |  | Harden MFA NCCL startup on PSC |
| 2026-08-28 | `archive/exp/psc-mfa-lr2e3-once-decay-e16-from-job44607056` | `25aebc3` |  | Harden MFA NCCL startup on PSC |
| 2026-08-28 | `archive/exp/psc-mfa-lr2e3-margin015-from-job44607056` | `212f33f` |  | Harden MFA NCCL startup on PSC |
| 2026-08-28 | `archive/exp/psc-mfa-lr15e4-from-job44607056` | `7868122` |  | Harden MFA NCCL startup on PSC |
| 2026-08-28 | `archive/exp/psc-mfa-job44493754-locked-margin025` | `638945d` |  | Run locked MFA control with AM margin 0.25 |
| 2026-08-28 | `archive/exp/psc-mfa-job44493754-locked-margin015` | `4585c0b` |  | Run locked MFA control with AM margin 0.15 |
| 2026-08-28 | `archive/exp/psc-mfa-job44493754-locked-lr5e4` | `53aa2af` |  | Run locked MFA control with init_lr=5e-4 |
| 2026-08-28 | `archive/exp/psc-mfa-job44493754-locked-lr2e3` | `9c27d89` |  | Run locked MFA control with init_lr=2e-3 |
| 2026-08-28 | `archive/exp/psc-mfa-baseline-job44493754-locked-control` | `769985c` |  | Add MFA control isolation submission gate |
| 2026-08-27 | `archive/exp/psc-vox1v2-crp-persistent-hubert-ddp-retry` | `fa6359b` |  | Fix Vox1+2 CRP DDP retry and add 8-GPU launcher |
| 2026-08-27 | `archive/exp/psc-redimnet2-b6-caarma-resume-epoch5-to30` | `3bd652f` | 0.34 | Resume ReDimNet2 CAARMA from full Lightning state |
| 2026-08-27 | `archive/exp/psc-paper-table2-lsyn-only-328-matched-optimizer` | `2e9afed` |  | Fix Lsyn-only optimizer protocol |
| 2026-08-27 | `archive/exp/psc-mfa-baseline-coarse-margin025` | `276fedb` |  | Experiment: coarse MFA baseline search at margin 0.25 |
| 2026-08-27 | `archive/exp/psc-mfa-baseline-coarse-margin015` | `6e38114` |  | Experiment: coarse MFA baseline search at margin 0.15 |
| 2026-08-27 | `archive/exp/psc-mfa-baseline-coarse-lr5e4` | `c6a7a21` |  | Experiment: coarse MFA baseline search at init_lr 5e-4 |
| 2026-08-27 | `archive/exp/psc-mfa-baseline-coarse-lr2e3` | `9c35397` |  | Experiment: coarse MFA baseline search at init_lr 2e-3 |
| 2026-08-27 | `archive/exp/psc-final-xavier-projection` | `e71fc33` |  | Add Xavier final-recipe Projection-D control |
| 2026-08-27 | `archive/exp/psc-final-recipe-ablation-base` | `3adfc54` |  | Add matched final-recipe ablation controls |
| 2026-08-27 | `archive/exp/psc-final-q-shuffled-projection` | `3303f96` |  | Add final-recipe q-shuffled ablation |
| 2026-08-27 | `archive/exp/psc-final-q-only-projection` | `a31a4db` |  | Add final-recipe q-only ablation |
| 2026-08-27 | `archive/exp/psc-final-matched-oneshot-projection` | `7a8ed23` |  | Add matched top-k one-shot Projection-D ablation |
| 2026-08-27 | `archive/exp/psc-final-matched-concat` | `37b2e0a` |  | Add matched-size Concat-D final-recipe ablation |
| 2026-08-27 | `archive/exp/psc-e3-class-ratio-16` | `8205f18` |  | Add 16-to-1 synthetic class capacity control |
| 2026-08-27 | `archive/exp/psc-control-mlpd-lambda001-lr1e3-dlr2e4-vs-hubert-ddp` | `f597586` |  | Add tuned MLP-D fixed-lambda HuBERT control |
| 2026-08-26 | `archive/exp/psc-vox1v2-crp-persistent-hubert` | `4f3b75c` |  | Keep LERP in Vox1+2 CRP control |
| 2026-08-26 | `archive/exp/psc-source-faithful-vox1v2-pyav-fix` | `6ae7f76` |  | Decode VoxCeleb2 M4A with isolated PyAV |
| 2026-08-26 | `archive/exp/psc-redimnet2-b6-vox2lm-eval` | `b95c5b5` |  | Add PSC ReDimNet2-B6 architecture reference evaluation |
| 2026-08-26 | `archive/exp/psc-redimnet2-b6-crp-projection-caarma` | `b752903` |  | Fix ReDimNet2 V100 memory usage |
| 2026-08-26 | `archive/exp/psc-paper-table2-lsyn-only-328-audited` | `a85540f` |  | Fix Table 2 synthetic pair construction |
| 2026-08-26 | `archive/exp/psc-paper-table2-lsyn-only-328` | `745257b` |  | Add PSC Table 2 Lsyn-only reproduction |
| 2026-08-26 | `archive/exp/psc-paper-table2-at-only-315` | `1955837` |  | Add PSC Table 2 AT-only reproduction |
| 2026-08-26 | `archive/exp/psc-paper-mfa-conformer-baseline-333` | `16eedea` |  | Add PSC paper MFA-Conformer baseline control |
| 2026-08-26 | `archive/exp/psc-paper-aligned-wd3e6-v2` | `c9c869b` |  | Tune paper-aligned weight decay to 3e-6 |
| 2026-08-26 | `archive/exp/psc-paper-aligned-mlpd-controlled-ablation` | `8bd6b60` | 3.5 | Add controlled paper-aligned MLP-D ablation |
| 2026-08-26 | `archive/exp/psc-paper-aligned-lambda0150-v2` | `44f4b47` |  | Tune paper-aligned lambda_adv to 0.015 |
| 2026-08-26 | `archive/exp/psc-paper-aligned-lambda00075-v2` | `d80ccb1` | 3.47 | Tune paper-aligned lambda_adv to 0.0075 |
| 2026-08-26 | `archive/exp/psc-paper-aligned-dlr4e4-v2` | `77ce131` |  | Tune paper-aligned discriminator LR to 4e-4 |
| 2026-08-26 | `archive/exp/psc-paper-aligned-dlr16e3-v2` | `00892e7` |  | Tune paper-aligned discriminator LR to 1.6e-3 |
| 2026-08-26 | `archive/exp/psc-audit-vox1v2-protocol` | `5b22b0b` |  | Audit Vox1+2 training and Vox1-O evaluation overlap |
| 2026-08-25 | `archive/exp/psc-source-faithful-vox1v2-m4a-fix` | `60ecdd1` |  | Decode VoxCeleb2 M4A through PSC FFmpeg backend |
| 2026-08-25 | `archive/exp/psc-paper-aligned-source-schedule` | `202fe3c` | 3.62 | Configure paper-aligned source GAN schedule |
| 2026-08-25 | `archive/exp/psc-paper-aligned-lambda005` | `2586138` | 3.49 | Configure paper-aligned fixed lambda 0.05 |
| 2026-08-25 | `archive/exp/psc-paper-aligned-lambda0020-v2` | `8622a98` | 3.45 | Tune paper-aligned lambda_adv to 0.02 |
| 2026-08-25 | `archive/exp/psc-paper-aligned-lambda001` | `22e2aae` | 3.38 | Configure paper-aligned fixed lambda 0.01 |
| 2026-08-25 | `archive/exp/psc-paper-aligned-lambda0005-v2` | `25c1c6f` | 3.4 | Tune paper-aligned lambda_adv to 0.005 |
| 2026-08-25 | `archive/exp/psc-paper-aligned-lambda0000-v2` | `3602582` | 3.44 | Tune paper-aligned lambda_adv to zero |
| 2026-08-25 | `archive/exp/psc-paper-aligned-gan-tuning-base-v2` | `0e77c71` |  | Make paper-aligned GAN controls auditable |
| 2026-08-25 | `archive/exp/psc-paper-aligned-gan-controls` | `b1d54a9` |  | Add paper-aligned GAN control ablations |
| 2026-08-25 | `archive/exp/psc-paper-aligned-dlr8e4-v2` | `63040ec` | 3.41 | Tune paper-aligned discriminator LR to 8e-4 |
| 2026-08-25 | `archive/exp/psc-paper-aligned-dlr5e5-v2` | `c579674` | 3.48 | Tune paper-aligned discriminator LR to 5e-5 |
| 2026-08-25 | `archive/exp/psc-paper-aligned-dlr1e5` | `ed0d9e8` | 3.44 | Configure paper-aligned discriminator LR 1e-5 |
| 2026-08-25 | `archive/exp/psc-e3-class-ratio-8` | `9fe2dad` | 3.47 | Configure E3 synthetic class ratio 8-to-1 |
| 2026-08-25 | `archive/exp/psc-e3-class-ratio-1-rerun-exclude-v003` | `8b7fff4` | 3.5 | Fix CRP coverage for one-to-one class capacity |
| 2026-08-25 | `archive/exp/psc-e3-class-ratio-1` | `c571261` |  | Configure E3 synthetic class ratio 1-to-1 |
| 2026-08-24 | `archive/exp/psc-source-faithful-vox1v2-36h-exclude-v010` | `3e5e9cb` |  | Run PSC Vox1+2 for 36h excluding v010 |
| 2026-08-24 | `archive/exp/psc-source-faithful-vox1v2` | `7d27e67` |  | repro(vox1v2): add VoxCeleb1+VoxCeleb2 large-scale reproduction |
| 2026-08-24 | `archive/exp/psc-source-faithful-seed123-exclude-v010` | `2b1ce46` |  | PSC: exclude faulty v010 node from DDP jobs |
| 2026-08-24 | `archive/exp/psc-source-faithful-seed123` | `4cdae7c` |  | repro(seed): source-faithful seed=123 |
| 2026-08-24 | `archive/exp/psc-source-faithful-seed0` | `868901d` |  | repro(seed): run source-faithful with seed=0 |
| 2026-08-24 | `archive/exp/psc-source-faithful-s34` | `0d8a876` | 3.61 | repro(am): source-faithful am_scale=34 |
| 2026-08-24 | `archive/exp/psc-source-faithful-s32` | `29d036d` |  | repro(am): source-faithful am_scale=32 |
| 2026-08-24 | `archive/exp/psc-source-faithful-s28-slerp-exclude-v010` | `f403776` |  | PSC: exclude faulty v010 node |
| 2026-08-24 | `archive/exp/psc-source-faithful-s28-slerp` | `f2def0f` |  | source-faithful s28: replace Euclidean mixup with SLERP on unit hypersphere |
| 2026-08-24 | `archive/exp/psc-source-faithful-s28` | `8801ed9` |  | repro(am): source-faithful am_scale=28 |
| 2026-08-24 | `archive/exp/psc-source-faithful-s26` | `f777ba1` | 3.63 | repro(am): source-faithful am_scale=26 |
| 2026-08-24 | `archive/exp/psc-source-faithful-m022` | `e7cf706` |  | repro(am): source-faithful am_margin=0.22 |
| 2026-08-24 | `archive/exp/psc-source-faithful-m018` | `db48b88` |  | repro(am): source-faithful am_margin=0.18 |
| 2026-08-24 | `archive/exp/psc-source-faithful-m015-exclude-v010` | `2e20d80` |  | PSC: exclude faulty v010 node from DDP jobs |
| 2026-08-24 | `archive/exp/psc-source-faithful-m015` | `b784581` |  | repro(am): source-faithful am_margin=0.15 |
| 2026-08-24 | `archive/exp/psc-source-faithful-gamma07` | `3414c15` |  | repro(lr): source-faithful lr_scheduler_gamma=0.7 |
| 2026-08-24 | `archive/exp/psc-sample-ratio-projection-topk-v010` | `c48971e` | 3.6 | Add PSC ratio-2 Projection-D top-k experiment |
| 2026-08-24 | `archive/exp/psc-pure-natural-cluster-exclude-v010` | `65434dd` |  | PSC: exclude faulty v010 node |
| 2026-08-24 | `archive/exp/psc-powered-crp-beta05-exclude-v010` | `d30d9cf` |  | PSC: exclude faulty v010 node |
| 2026-08-24 | `archive/exp/psc-e3-natural-cluster-projection-v010` | `089be3a` | 3.62 | Rerun PSC E3 excluding v010 |
| 2026-08-24 | `archive/exp/psc-e2-powered-crp-beta75-exclude-v010` | `b5d406c` |  | PSC: exclude faulty v010 node |
| 2026-08-24 | `archive/exp/psc-concat-crp-persistent-synth-exclude-v010` | `5d12ec9` |  | PSC: exclude faulty v010 node |
| 2026-08-23 | `archive/exp/psc-tuned-repro-309-vox1` | `3afee15` |  | Tuned 3.09 repro on Vox1-only with locked AutoResearch recipe |
| 2026-08-23 | `archive/exp/psc-source-faithful-repro-309` | `bc085f5` |  | Fix source-faithful launcher self-location for 3.09 repro |
| 2026-08-23 | `archive/exp/psc-source-faithful-margin025` | `ff4e77f` |  | tune(repro-309): increase am_margin 0.2->0.25, am_scale 30->32 |
| 2026-08-23 | `archive/exp/psc-sample-ratio` | `e3e6a41` |  | fix(train): use os.path.join for trial audio paths in similarity_score |
| 2026-08-23 | `archive/exp/psc-q-shuffled` | `90b687f` |  | fix(train): use os.path.join for trial audio paths in similarity_score |
| 2026-08-23 | `archive/exp/psc-q-only` | `014e3ad` |  | fix(train): use os.path.join for trial audio paths in similarity_score |
| 2026-08-23 | `archive/exp/psc-pure-natural-cluster` | `2e3b0fc` | 3.5 | fix(train): use os.path.join for trial audio paths in similarity_score |
| 2026-08-23 | `archive/exp/psc-projection-crp-persistent-synth` | `fbd396a` |  | Port persistent CRP + Projection-D (ladder row D) to PSC |
| 2026-08-23 | `archive/exp/psc-projection-crp-bs13` | `e2b9477` |  | exp/psc-projection-crp-bs13: Align effective global batch to ~50: batch_size 13  |
| 2026-08-23 | `archive/exp/psc-powered-crp-beta05` | `844460d` |  | fix(train): use os.path.join for trial audio paths in similarity_score |
| 2026-08-23 | `archive/exp/psc-paper-exact-repro-309` | `1ab649b` |  | Add paper-exact arm: constant lr after warmup (no source StepLR decay) |
| 2026-08-23 | `archive/exp/psc-paper-exact-bs13` | `a3cc96b` |  | Align effective global batch to ~50: batch_size 13 per rank (exp/psc-paper-exact |
| 2026-08-23 | `archive/exp/psc-mlpd-jointlsyn-bs13` | `f6e0cd7` |  | Align effective global batch to ~50: batch_size 13 per rank (exp/psc-mlpd-jointl |
| 2026-08-23 | `archive/exp/psc-mlpd-devselected-final-eval` | `0693036` |  | PSC MLP-D dev-selected end-to-end: add --mode eval, train on dev trial, final Vo |
| 2026-08-23 | `archive/exp/psc-e2-powered-crp-beta75` | `9ad4f2a` |  | fix(train): use os.path.join for trial audio paths in similarity_score |
| 2026-08-23 | `archive/exp/psc-e1-slerp-init` | `c25c2bf` |  | fix(train): use os.path.join for trial audio paths in similarity_score |
| 2026-08-23 | `archive/exp/psc-e0-xavier-control` | `243233f` |  | fix(train): use os.path.join for trial audio paths in similarity_score |
| 2026-08-23 | `archive/exp/psc-crp-persistent-synth` | `db0d3c2` |  | Port CRP persistent-synth (spectral MLP-D, top-4 pool) to PSC |
| 2026-08-23 | `archive/exp/psc-crp-persistent-bs13` | `959df28` |  | Align effective global batch to ~50: batch_size 13 per rank |
| 2026-08-23 | `archive/exp/psc-corrected-concat` | `8e17e4e` |  | fix(train): use os.path.join for trial audio paths in similarity_score |
| 2026-08-23 | `archive/exp/psc-concat-crp-persistent-synth` | `5fdee43` | 3.58 | Wire --config CLI argument into cli_main (fix PSC launch) |
| 2026-08-23 | `archive/exp/psc-concat-crp-bs13` | `fa04cdb` |  | Align effective global batch to ~50: batch_size 13 per rank |
| 2026-08-23 | `archive/exp/psc-class-ratio` | `372132e` |  | fix(train): use os.path.join for trial audio paths in similarity_score |
| 2026-08-21 | `archive/exp/psc-e3-natural-cluster-projection` | `82c98b2` |  | Port E3 natural-cluster Projection-D to PSC |
| 2026-08-21 | `archive/exp/psc-bridges2-caarma-reproduction` | `ce5cd7e` |  | Use accepted PSC GPU shape for env repair |
| 2026-08-21 | `archive/exp/fix-psc-paper-method-hubert-slerp-ddp` | `ae07e82` |  | Add paper-aligned HuBERT CAARMA arm |
| 2026-08-10 | `archive/exp/ablation-synthetic-real-sample-ratio-e3-ddp` | `85605e5` |  | Expose achieved synthetic sample ratio |
| 2026-08-06 | `archive/exp/ablation-synthetic-real-class-ratio-e3-ddp` | `e003231` |  | Add E3 synthetic class ratio sweep controls |
| 2026-07-30 | `archive/exp/ablation-pure-natural-cluster-slerp-projection-persistent-synth-ddp` | `b547f9a` |  | Add pure natural-cluster candidate experiment |
| 2026-07-30 | `archive/exp/ablation-powered-crp-beta05-slerp-projection-persistent-synth-ddp` | `8709a61` |  | Add powered CRP beta 0.5 experiment |
| 2026-07-30 | `archive/exp/ablation-cluster-random4-slerp-projection-persistent-synth-ddp` | `bccb24e` |  | Add cluster-random candidate ablation |
| 2026-07-29 | `archive/exp/innovation-powered-crp-slerp-projection-persistent-synth-ddp` | `99e4426` |  | Enable powered CRP on E1 |
| 2026-07-29 | `archive/exp/innovation-natural-cluster-slerp-projection-persistent-synth-ddp` | `7d318cc` |  | Enable natural-cluster candidates on E1 |
| 2026-07-29 | `archive/exp/infrastructure-e1-crp-variants` | `afe7855` |  | Add matched E1 CRP experiment variants |
| 2026-07-29 | `archive/exp/ablation-corrected-concat-slerp-crp-persistent-synth-ddp` | `3ece841` |  | Enable corrected concat discriminator on E1 |
| 2026-07-28 | `archive/exp/innovation-slerp-initialized-projection-crp-persistent-synth-ddp` | `8e475dc` |  | Enable SLERP-initialized synthetic prototypes |
| 2026-07-28 | `archive/exp/control-corrected-projection-mlpd-crp-persistent-synth-ddp` | `4adcc3b` |  | Add configurable synthetic prototype initialization |
| 2026-07-27 | `archive/exp/innovation-natural-cluster-crp-persistent-synth-ddp` | `fe71128` |  | Add Natural-Cluster CRP candidate pools |
| 2026-07-27 | `archive/exp/innovation-natural-cluster-crp-corrected-persistent-synth-ddp` | `4041e70` |  | Add Natural-Cluster CRP candidate pools |
| 2026-07-27 | `archive/exp/fix-autoresearch-torchaudio-loader-deadlock` | `0a14987` |  | fix: replace torchaudio.load with soundfile.read in load_audio, and revert multi |
| 2026-07-27 | `archive/exp/control-corrected-popularity-crp-persistent-synth-ddp` | `53bdcc1` |  | Handle aliased CRP states in occupancy audit |
| 2026-07-27 | `archive/exp/autoresearch-joint-lsyn-mlpd-baseline-tuning-ddp` | `315abf4` |  | Add leakage-safe development split for MLP-D tuning |
| 2026-07-26 | `archive/exp/diagnostic-crp-occupancy-audit` | `805a810` |  | Add per-epoch CRP occupancy timeline logging |
| 2026-07-26 | `archive/exp/autoresearch-caarma-baseline-tuning-ddp` | `f69ae40` |  | Add restricted CAARMA baseline autotuning loop |
| 2026-07-24 | `archive/exp/innovation-explicit-match-projection-crp-persistent-synth-ddp` | `8f11361` |  | Add explicit prototype matching experiment |
| 2026-07-21 | `archive/exp/innovation-prototype-only-virtual-speakers-ddp` | `652fb1a` |  | Add prototype-only virtual speaker negatives |
| 2026-07-21 | `archive/exp/innovation-fisher-ucb-crp-persistent-synth-ddp` | `e2bf3b8` |  | Add Fisher-UCB persistent class reuse |
| 2026-07-11 | `archive/exp/ablation-q-shuffled-projection-crp-persistent-synth-ddp` | `4a748a0` |  | Show discriminator accuracy in progress |
| 2026-07-11 | `archive/exp/ablation-q-only-projection-crp-persistent-synth-ddp` | `fe9ae29` |  | Show discriminator accuracy in progress |
| 2026-07-06 | `archive/exp/innovation-projection-mlpd-crp-persistent-synth-ddp` | `48f97b3` |  | Add projection MLP-D CRP experiment |
| 2026-07-06 | `archive/exp/innovation-gender-dpp-crp-persistent-synth-ddp` | `48f97b3` |  | Add projection MLP-D CRP experiment |
| 2026-07-06 | `archive/exp/ablation-projection-mlpd-oneshot-slerp-ddp` | `a07535e` |  | Add projection MLP-D one-shot SLERP ablation |
| 2026-07-06 | `archive/exp/ablation-concat-mlpd-crp-persistent-synth-ddp` | `29dc0c0` |  | Add concat-conditioned MLP-D CRP ablation |
| 2026-07-05 | `archive/exp/source-faithful-mlpd-ddp` | `d318bb9` |  | Sync experiment output artifacts |
| 2026-07-05 | `archive/exp/rewrite-algorithm2-correct-gan` | `3160c03` |  | Sync experiment output artifacts |
| 2026-07-05 | `archive/exp/repro-3.09-one-shot` | `52d58f0` |  | Sync experiment output artifacts |
| 2026-07-05 | `archive/exp/match-source-faithfully` | `dae0e45` |  | Sync experiment output artifacts |
| 2026-07-05 | `archive/exp/innovation-wavlm-wganpgp-ddp` | `dc22426` |  | Sync experiment output artifacts |
| 2026-07-05 | `archive/exp/innovation-wavlm-ddp` | `e47bd70` |  | Sync experiment output artifacts |
| 2026-07-05 | `archive/exp/innovation-wavlm-base-plus-ddp` | `eeb280f` |  | Sync experiment output artifacts |
| 2026-07-05 | `archive/exp/innovation-vmf-ddp` | `6548803` |  | Sync experiment output artifacts |
| 2026-07-05 | `archive/exp/innovation-subcenter-ddp` | `9bb2af1` |  | Sync experiment output artifacts |
| 2026-07-05 | `archive/exp/innovation-specaug-ddp` | `00e1a66` |  | Sync experiment output artifacts |
| 2026-07-05 | `archive/exp/innovation-slerpvmf-faithful-ddp` | `b7fd752` |  | Sync experiment output artifacts |
| 2026-07-05 | `archive/exp/innovation-slerp-ddp` | `49c3898` |  | Sync experiment output artifacts |
| 2026-07-05 | `archive/exp/innovation-redimnet-faithful-ddp` | `35aaa3c` |  | Sync experiment output artifacts |
| 2026-07-05 | `archive/exp/innovation-redimnet-b6-ddp` | `a598d61` |  | Sync experiment output artifacts |
| 2026-07-05 | `archive/exp/innovation-persistent-synth-ddp` | `e3b1be1` |  | Sync experiment output artifacts |
| 2026-07-05 | `archive/exp/innovation-mlpd-slerp-vmf-ddp` | `5dbce2c` |  | Sync experiment output artifacts |
| 2026-07-05 | `archive/exp/innovation-mixup-nationality-ddp` | `46df145` |  | Sync experiment output artifacts |
| 2026-07-05 | `archive/exp/innovation-mixup-gender-ddp` | `6efdf74` |  | Sync experiment output artifacts |
| 2026-07-05 | `archive/exp/innovation-mixup-dedup-ddp` | `51d16d6` |  | Sync experiment output artifacts |
| 2026-07-05 | `archive/exp/innovation-margin-schedule-ddp` | `4b75107` |  | Sync experiment output artifacts |
| 2026-07-05 | `archive/exp/innovation-joint-lsyn-ddp` | `2da8692` |  | Sync experiment output artifacts |
| 2026-07-05 | `archive/exp/innovation-hubert-ll60k-ddp` | `74f02a1` |  | Sync experiment output artifacts |
| 2026-07-05 | `archive/exp/innovation-hard-gender-crp-persistent-synth-ddp` | `ee51b02` |  | Sync experiment output artifacts |
| 2026-07-05 | `archive/exp/innovation-hard-class-aug-ddp` | `3418cef` |  | Sync experiment output artifacts |
| 2026-07-05 | `archive/exp/innovation-gender-medium-hard-crp-persistent-synth-ddp` | `c372ae5` |  | Sync experiment output artifacts |
| 2026-07-05 | `archive/exp/innovation-full-aug-ddp` | `952a4c0` |  | Sync experiment output artifacts |
| 2026-07-05 | `archive/exp/innovation-feedback-crp-persistent-synth-ddp` | `96c9a0c` |  | Sync experiment output artifacts |
| 2026-07-05 | `archive/exp/innovation-crp-persistent-synth-ddp` | `ad37398` |  | Sync experiment output artifacts |
| 2026-07-05 | `archive/exp/innovation-boundary-utility-crp-persistent-synth-ddp` | `11b60da` |  | Sync experiment output artifacts |
| 2026-07-05 | `archive/exp/innovation-aug-per-sample-ddp` | `839fe6a` |  | Sync experiment output artifacts |
| 2026-07-05 | `archive/exp/fix-lambda-adv-source-control-law-ddp` | `337fbf3` |  | Sync experiment output artifacts |
| 2026-07-05 | `archive/exp/ddp-4gpu-v100-source_code` | `61696d6` |  | Sync experiment output artifacts |
| 2026-07-05 | `archive/exp/ddp-4gpu-v100` | `32d8cfe` |  | Sync experiment output artifacts |
| 2026-07-05 | `archive/exp/baseline-plain-mfa-ddp` | `5b6e6a0` |  | Sync experiment output artifacts |
| 2026-07-05 | `archive/exp/ablation-mlp-discriminator-ddp-baseline` | `a5ffebc` |  | Sync experiment output artifacts |
| 2026-07-05 | `archive/exp/ablation-lsyn-only-ddp` | `358f4c5` |  | Sync experiment output artifacts |
| 2026-07-05 | `archive/exp/ablation-at-only-ddp` | `e4ec834` |  | Sync experiment output artifacts |
| 2026-06-22 | `archive/exp/innovation-gender-faithful-ddp` | `fc349e1` |  | Innovation (gender on faithful base): same-gender mixup pairing, rebuilt clean |

## exp/psc/vox1 (51)

| date | tag | commit | best EER | last commit |
|---|---|---|---|---|
| 2026-11-28 | `archive/exp/psc/vox1/source-repulsor-diffusion-20261109` | `211826f` |  | wip: preserve uncommitted work before archiving branches |
| 2026-11-28 | `archive/exp/psc/vox1/single-gpu-full309-resume-callback-api-fix-20261002` | `aa21047` |  | wip: preserve uncommitted work before archiving branches |
| 2026-11-28 | `archive/exp/psc/vox1/single-gpu-full309-equalbatch` | `94d1b58` |  | wip: preserve uncommitted work before archiving branches |
| 2026-11-28 | `archive/exp/psc/vox1/position-tgrad-pilot-20261021` | `3ee2661` |  | wip: preserve uncommitted work before archiving branches |
| 2026-11-28 | `archive/exp/psc/vox1/3p11-full-crp-single-gpu` | `2728ce1` |  | wip: preserve uncommitted work before archiving branches |
| 2026-11-09 | `archive/exp/psc/vox1/norm-drift-probe-20261108` | `868812c` |  | diagnostic: probe launcher array CONDITION_SETS (GROUPS is a bash builtin; incid |
| 2026-11-08 | `archive/exp/psc/vox1/synthetic-pipeline-20261108` | `fb41c03` |  | pipeline v2: negative-control contract test uses the contract bound |
| 2026-11-07 | `archive/exp/psc/vox1/placed-shaped-ft-20261107` | `5862452` |  | test: FixedIdentityLoss file test covers the midpoint and placed files only (pla |
| 2026-11-05 | `archive/exp/psc/vox1/placed-identity-ft-20261105` | `2ee3c5b` |  | exp(psc): log an fp32 EER and the fp16 norm-overflow count beside the AMP EER |
| 2026-11-05 | `archive/exp/psc/vox1/live-identity-scratch-20261105` | `6ca4e5b` |  | exp(psc): from-scratch 3.11 recipe with synthetic identities placed against live |
| 2026-11-04 | `archive/exp/psc/vox1/3p11-full-method-lsyn0p5-20261104` | `185e2c7` |  | exp(psc): J1 full method with synthetic loss weight 0.5, and its J0 share probe |
| 2026-10-27 | `archive/exp/psc/vox1/train-embeddings-20261027` | `283c428` |  | diag(psc): frozen 3.11 embeddings of Vox1 dev training crops (step 3b generator  |
| 2026-10-27 | `archive/exp/psc/vox1/3p11-pk-session-20261026` | `8fccd60` |  | exp(psc): step 1 arm R1 (synthetic sample = norm-preserving parents' mean midpoi |
| 2026-10-25 | `archive/exp/psc/vox1/error-analysis-20261025` | `227db1f` |  | fix(diag): pass str path to torch.load(mmap=True) for PSC torch 2.1 |
| 2026-10-24 | `archive/exp/psc/vox1/3p11-pk10x5-20261024` | `a33e673` |  | exp(psc): Vox1 3.11 Full CAARMA with a 10x5 P x K sampler (A1 all anchors, A0 fi |
| 2026-10-23 | `archive/exp/psc/vox1/single-gpu-full309-last-resume-fix-20260930` | `f7647f9` |  | results_psc: preserve submission records and review receipts before worktree rem |
| 2026-10-23 | `archive/exp/psc/vox1/single-gpu-full309-last-resume-20260928` | `3884d8b` |  | results_psc: preserve submission records and review receipts before worktree rem |
| 2026-10-23 | `archive/exp/psc/vox1/3p11-synw-0p01-20261023` | `d3beae3` |  | exp(psc): Vox1 3.11 Full CAARMA with L_syn weight 0.01 |
| 2026-10-23 | `archive/exp/psc/vox1/3p11-synth-k20-20261023` | `b950724` |  | exp(psc): Vox1 3.11 Full CAARMA with 20 samples per synthetic class |
| 2026-10-22 | `archive/exp/psc/vox1/3p11-synth-k5-20261022` | `b6cb10e` |  | exp(psc): Vox1 3.11 Full CAARMA with 5 samples per synthetic class |
| 2026-10-20 | `archive/exp/psc/vox1/position-exp1-json-fix-20261020` | `cbdfcf2` |  | Disable scheduler requeue for single authorized Exp1 retry |
| 2026-10-20 | `archive/exp/psc/vox1/position-exp1-20261020` | `28a36bf` |  | Prepare guarded single-allocation Exp1 execution |
| 2026-10-20 | `archive/exp/psc/vox1/position-abc-pathfix-20261020` | `0a97ea9` |  | fix(psc): isolate diagnostic imports and audit lazy modules passively |
| 2026-10-20 | `archive/exp/psc/vox1/position-abc-medium-20261020` | `11533d0` |  | exp(psc): freeze medium CRP position diagnostic, one V100 hour |
| 2026-10-13 | `archive/exp/psc/vox1/3p11-projection-d-20261013` | `0636f07` |  | exp(psc): Vox1 3.11 Full CAARMA + Projection-D only, from scratch |
| 2026-10-13 | `archive/exp/psc/vox1/3p11-full-method-20261013` | `152c287` |  | exp(psc): Vox1 3.11 Full CAARMA + full method (CRP + SLERP + Projection-D) |
| 2026-10-13 | `archive/exp/psc/vox1/3p11-crp-20261013` | `dce53ab` |  | fix(crp): split 3.11 G-step discriminator output at the synthetic count |
| 2026-10-05 | `archive/exp/psc/vox1/projection-d-lr2e3` | `46c2d26` |  | docs: record blocked PSC projection submission |
| 2026-09-26 | `archive/exp/psc/vox1/full-caarma309-autoresearch-wd1e6-20260926` | `7823d08` |  | exp: register Vox1 Full CAARMA weight decay 1e-6 |
| 2026-09-26 | `archive/exp/psc/vox1/full-caarma309-autoresearch-lr5e4-20260926` | `efee2ec` |  | fix: bind low-lr launcher to candidate entrypoint |
| 2026-09-26 | `archive/exp/psc/vox1/full-caarma309-autoresearch-dlr1e4-20260926` | `794b3f5` |  | exp: register Vox1 Full CAARMA discriminator lr 1e-4 |
| 2026-09-22 | `archive/exp/psc/vox1/full-caarma309-weight-decay1e8-20260922` | `dd838fb` |  | exp(psc): test Vox1 Full CAARMA weight decay 1e-8 |
| 2026-09-22 | `archive/exp/psc/vox1/full-caarma309-autoresearch-20260922` | `bfe1e70` |  | fix(psc): rebuild Vox1 autoresearch archive identity |
| 2026-09-21 | `archive/exp/psc/vox1/full-caarma309-round2-20260921` | `0a998ae` |  | feat(psc): add isolated Full CAARMA decay and adversarial-weight trials |
| 2026-09-20 | `archive/exp/psc/vox1/full-caarma309-autoresearch-20260920` | `db4655e` |  | feat(psc): add bounded Vox1 Full CAARMA learning-rate reproduction study |
| 2026-09-15 | `archive/exp/psc/vox1/full-caarma-slerp-projection-d` | `490b756` |  | Add PSC Vox1 pairwise innovations with author-source scoring |
| 2026-09-15 | `archive/exp/psc/vox1/full-caarma-crp-slerp` | `490b756` |  | Add PSC Vox1 pairwise innovations with author-source scoring |
| 2026-09-15 | `archive/exp/psc/vox1/full-caarma-crp-projection-d` | `490b756` |  | Add PSC Vox1 pairwise innovations with author-source scoring |
| 2026-09-15 | `archive/exp/psc/vox1/author309-slerp-continuation` | `1d7b6f7` |  | Add PSC author Full CAARMA single-factor continuation experiments |
| 2026-09-15 | `archive/exp/psc/vox1/author309-slerp-aligned-continuation` | `a1b5060` |  | Align author CAARMA ablation training labels with verified classifier mapping |
| 2026-09-15 | `archive/exp/psc/vox1/author309-projection-d-continuation` | `1d7b6f7` |  | Add PSC author Full CAARMA single-factor continuation experiments |
| 2026-09-15 | `archive/exp/psc/vox1/author309-projection-d-aligned-continuation` | `a1b5060` |  | Align author CAARMA ablation training labels with verified classifier mapping |
| 2026-09-15 | `archive/exp/psc/vox1/author309-label-alignment` | `45281d2` |  | Add read-only PSC author classifier label recovery and validation |
| 2026-09-15 | `archive/exp/psc/vox1/author309-crp-continuation` | `1d7b6f7` |  | Add PSC author Full CAARMA single-factor continuation experiments |
| 2026-09-15 | `archive/exp/psc/vox1/author309-crp-aligned-continuation` | `a1b5060` |  | Align author CAARMA ablation training labels with verified classifier mapping |
| 2026-09-15 | `archive/exp/psc/vox1/author309-aligned-ablations` | `a1b5060` |  | Align author CAARMA ablation training labels with verified classifier mapping |
| 2026-09-14 | `archive/exp/psc/vox1/full-caarma-slerp` | `20c3b74` |  | feat(psc): add matched Vox1 single-GPU Full CAARMA SLERP arm |
| 2026-09-14 | `archive/exp/psc/vox1/full-caarma-projection-d` | `171c979` |  | Add PSC Vox1 Full CAARMA Projection-D independent ablation |
| 2026-09-14 | `archive/exp/psc/vox1/full-caarma-crp-slerp-projection-d` | `3d522ce` |  | feat(psc): add Vox1 fresh-CRP SLERP Projection-D full package |
| 2026-09-13 | `archive/exp/psc/vox1/mfa-matched-continuation` | `3244e1b` |  | Add matched MFA and Full CAARMA continuations from fixed baselines |
| 2026-09-13 | `archive/exp/psc/vox1/full-caarma-fresh-crp` | `58da2bc` |  | Add PSC Vox1 Full CAARMA fresh-parent CRP arm |

## repro (17)

| date | tag | commit | best EER | last commit |
|---|---|---|---|---|
| 2026-09-14 | `archive/repro/psc/vox1/mfa-baseline-to-full-caarma-low-lr` | `d52fdb5` |  | Add PSC low-main-LR MFA to Full continuation control |
| 2026-09-14 | `archive/repro/psc/vox1/mfa-baseline-to-full-caarma` | `7e2c505` |  | Add PSC single-GPU MFA best-checkpoint Full CAARMA continuation |
| 2026-09-14 | `archive/repro/psc/vox1/ecapa-large-full-caarma` | `9815bbb` | 3.88 | fix(ecapa): resume epoch-three full state with FP32 cosine scoring |
| 2026-09-14 | `archive/repro/psc/vox1/ecapa-large-baseline-to-full-caarma` | `8ebedc5` |  | Add PSC ECAPA baseline-to-Full continuation at source learning rate |
| 2026-09-14 | `archive/repro/psc/vox1/ecapa-large-at` | `9815bbb` | 3.88 | fix(ecapa): resume epoch-three full state with FP32 cosine scoring |
| 2026-09-13 | `archive/repro/psc/vox1v2/full-caarma-from-scratch` | `4fd6876` |  | Fix PyAV bootstrap and verify target runtime before data audit |
| 2026-09-13 | `archive/repro/psc/vox1/mfa-full-step-aligned` | `098de5f` |  | Align four-GPU MFA CAARMA schedules to reference update budget |
| 2026-09-13 | `archive/repro/psc/vox1/mfa-baseline-count-aligned` | `763e500` |  | Add PSC single-GPU Vox1 MFA baseline recipe |
| 2026-09-13 | `archive/repro/psc/vox1/full-caarma-from-scratch` | `17387b5` |  | Add PSC Vox1 single-GPU Full CAARMA scratch experiment |
| 2026-09-13 | `archive/repro/psc/vox1/ecapa-large-baseline` | `574dbc6` |  | Add PSC Vox1 ECAPA-LARGE single-GPU baseline |
| 2026-09-12 | `archive/repro/psc/vox1/mfa-to-full-caarma` | `843dd50` |  | Decouple MFA Full CAARMA continuation from author inference |
| 2026-09-12 | `archive/repro/psc/vox1/mfa-full-count-aligned` | `c09032c` |  | Add single-GPU MFA Full CAARMA count-aligned continuation |
| 2026-09-11 | `archive/repro/psc/vox1/mfa-baseline` | `f5f435c` |  | Add explicit author-runtime no-GAN reproduction with StepLR and SyncBN |
| 2026-09-10 | `archive/repro/mfa333-author-config-20260910` | `d5c7151` | 3.75 | Prepare author-informed MFA no-GAN baseline with direct full training |
| 2026-09-07 | `archive/repro/author309-120ep-gpu-layout` | `6accef7` |  | Respect enforced walltime with inline single-GPU throughput gate |
| 2026-09-05 | `archive/repro/author-309-runtime-paper-lr1e3` | `afa26c3` |  | Add author 3.09 warmup-5000 diagnostic |
| 2026-08-28 | `archive/repro/mfa333-paper-text-no-gan-20260910` | `769985c` |  | Add MFA control isolation submission gate |

## exp/psc/vox1v2 (15)

| date | tag | commit | best EER | last commit |
|---|---|---|---|---|
| 2026-11-28 | `archive/exp/psc/vox1v2/full-caarma-resume-callback-api-fix-20261002` | `a1132cd` |  | wip: preserve uncommitted work before archiving branches |
| 2026-10-23 | `archive/exp/psc/vox1v2/full-caarma-resume-callback-fix-20260927` | `b57b41b` |  | results_psc: preserve submission records and review receipts before worktree rem |
| 2026-10-22 | `archive/exp/psc/vox1v2/full-method-finalizer-manifest-fix` | `fc9f820` |  | docs(results): correct mainline index controls, metric and commit references |
| 2026-10-13 | `archive/exp/psc/vox1v2/projection-d-identity-fix-20261013` | `363bb3c` |  | docs: record replacement job 49092186 and receipt recovery |
| 2026-10-13 | `archive/exp/psc/vox1v2/full-method-20261013` | `67a5b52` |  | fix(config): keep YAML-1.1 numeric literals in Vox1V2 full-method config |
| 2026-10-13 | `archive/exp/psc/vox1v2/crp-from-scratch-48h-20261013` | `4b54071` |  | test(crp): compare non-empty source histories across ranks |
| 2026-10-13 | `archive/exp/psc/vox1v2/baseline-fp32-rescore-20261013` | `bcb00fd` |  | exp(psc): inference-only FP32 re-score of Vox1V2 pure MFA 45839231 |
| 2026-10-05 | `archive/exp/psc/vox1v2/projection-d-from-scratch` | `c19f15f` |  | fix: compare Projection-D to from-scratch Vox1V2 control |
| 2026-10-05 | `archive/exp/psc/vox1v2/crp-from-scratch` | `2fd52ef` |  | fix: compare CRP to from-scratch Vox1V2 control |
| 2026-09-26 | `archive/exp/psc/vox1v2/full-caarma-scratch-resume-retry-20260926` | `7c9dfbe` |  | fix: support staged archive identity for vox1v2 resume |
| 2026-09-22 | `archive/exp/psc/vox1v2/full-caarma-scratch-resume-20260922` | `ce5469a` |  | fix(psc): validate staged archive commit markers |
| 2026-09-20 | `archive/exp/psc/vox1v2/full-caarma-scratch-20260920` | `44b4412` |  | fix(psc): validate Vox1V2 scratch YAML through production loader |
| 2026-09-18 | `archive/exp/psc/vox1v2/best18-full-loader-retry` | `02719e3` |  | chore(psc): enforce per-branch identity-bound submission reviews |
| 2026-09-17 | `archive/exp/psc/vox1v2/mfa-matched-continuation` | `a6e8155` |  | vox1v2 continuation launchers: restore the PyAV overlay for Vox2 M4A decode |
| 2026-09-13 | `archive/exp/psc/vox1v2/mfa-baseline` | `93731ce` |  | Add PSC Vox1+Vox2 pure MFA baseline from scratch |

## research (9)

| date | tag | commit | best EER | last commit |
|---|---|---|---|---|
| 2026-09-04 | `archive/research/fresh-observation-crp-author309` | `dfe479c` |  | Align fresh CRP run with author runtime |
| 2026-09-03 | `archive/research/shared-angular-method-only-fix` | `5742367` |  | Harden shared angular retry provenance |
| 2026-09-03 | `archive/research/adaptive-geodesic-persistent-identity` | `9bd615d` |  | Add staged AGPI screening launchers |
| 2026-09-02 | `archive/research/shared-angular-boundary-augmentation` | `b4dd13d` |  | Add shared angular boundary experiment |
| 2026-09-02 | `archive/research/persistent-boundary-softmax-pilot` | `95da688` | 3.13 | Gate PSB retries with runtime validation |
| 2026-09-01 | `archive/research/lifecycle-crp-paperstar` | `79796dc` |  | Add lifecycle CRP full-chain launcher |
| 2026-09-01 | `archive/research/deep-layerwise-mlpd-paperstar` | `3a92b79` | 3.19 | Add deep layerwise MLP discriminator ablations |
| 2026-09-01 | `archive/research/adaptive-geodesic-paperstar` | `6b45b59` |  | Add adaptive geodesic full-chain launcher |
| 2026-08-31 | `archive/research/wf-research-001-icassp2027-manifold` | `d5bcf76` |  | research: map manifold terms to prior objectives |

## diagnostic (5)

| date | tag | commit | best EER | last commit |
|---|---|---|---|---|
| 2026-09-12 | `archive/diagnostic/psc/vox1/author-checkpoint` | `7101f76` |  | Fix checkpoint mmap filename compatibility with Torch 2.1 |
| 2026-09-06 | `archive/diagnostic/validate-author309-w2k-best` | `bcd336b` |  | Prepare standalone validation of warmup-2000 best checkpoint |
| 2026-09-06 | `archive/diagnostic/validate-author309-crp-best` | `0e04ce2` |  | Prepare strict standalone validation of fresh-CRP best checkpoint |
| 2026-09-06 | `archive/diagnostic/validate-author309-best-45189999` | `20c9a6e` |  | Add frozen author-runtime best-checkpoint validation |
| 2026-09-04 | `archive/diagnostic/standalone-validate-44709891` | `76f68a3` |  | Add standalone validation for Job 44709891 |

## exp/psc/vox2test (2)

| date | tag | commit | best EER | last commit |
|---|---|---|---|---|
| 2026-11-01 | `archive/exp/psc/vox2test/rescoring-e9-r1-20261101` | `d197d52` |  | diag(psc): re-score E9 and R1 on Vox1-O and the VoxCeleb2 test list |
| 2026-10-31 | `archive/exp/psc/vox2test/rescoring-20261027` | `09a1b95` |  | fix(diag): record fp16 scorer overflow and keep fp32 (49935204); retry VoxCeleb2 |

## researchstudio-method-ratio-plan (1)

| date | tag | commit | best EER | last commit |
|---|---|---|---|---|
| 2026-08-12 | `archive/researchstudio-method-ratio-plan` | `39d116c` |  | Require literature grounding for research ideas |
