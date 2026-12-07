"""1-Step Gradient Force Ratio Calibrator at B0 Epoch-15 (for full 1,211-speaker VoxCeleb1 branching).

Loads B0's ``before_ep16.ckpt`` + an arm YAML (e.g. ``vox1_full_b3_decoupled.yaml`` or
``vox1_full_b4_coupled_mild.yaml``), runs the exact Epoch-16 component ``fit()`` and
``on_epoch_start(16, W)`` on GPU, then measures exact first-order gradient norms on
``--batches`` real training batches:

  ratio_w1 = median_i( ||d L_syn / d x_i|| / ||d L_real / d x_i|| )

Prints recommended ``synthetic.weight`` values to place ``|g_syn| / |g_real|`` inside
``[0.08, 0.20]`` (midpoint ``0.14``), alongside ``neg_pos_sum_med`` and real/syn intra-class cosines.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import caarma.components  # noqa: F401
from caarma.config import load_config
from caarma.train import CaarmaTask, count_speakers, map_legacy_state_dict


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate synthetic.weight at B0 epoch-15 via 1-step gradient audit.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True, help="Path to B0 checkpoints/before_ep16.ckpt")
    parser.add_argument("--overrides", nargs="*", default=())
    parser.add_argument("--batches", type=int, default=4)
    parser.add_argument("--target-low", type=float, default=0.08)
    parser.add_argument("--target-high", type=float, default=0.20)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_config(args.config, overrides=args.overrides, validate_components=True)
    num_speakers = (
        count_speakers(cfg.data.train_manifest) if cfg.data.num_speakers == "auto" else int(cfg.data.num_speakers)
    )
    task = CaarmaTask(cfg, num_speakers, trials=np.loadtxt(cfg.data.trial_path, str), run_dir=None).to(device)

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    src_state = map_legacy_state_dict(ckpt["state_dict"])
    missing, unexpected = task.load_state_dict(src_state, strict=False)
    print(f"Loaded {args.ckpt}: missing={len(missing)} unexpected={len(unexpected)}", flush=True)

    # Run exact Epoch-16 embedding extraction + fit() on GPU
    datamodule = task.data_component.datamodule(cfg.data, seed=cfg.compute.seed)
    datamodule.setup("fit")
    emb_loader = task.data_component.embedding_loader(cfg.data, world_size=1, rank=0)
    task.features.eval()
    task.encoder.eval()
    vecs, lbls = [], []
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.type == "cuda"):
        for batch in emb_loader:
            w = batch["waveform"].to(device, non_blocking=True)
            vecs.append(task.encoder(task.features(w)).float())
            lbls.append(torch.as_tensor(batch["mapped_id"], device=device))
    units = torch.nn.functional.normalize(torch.cat(vecs), dim=1)
    labels_all = torch.cat(lbls).long()
    directions = torch.nn.functional.normalize(task.loss.W.detach().float().t(), dim=1)

    if task.generator.fit_epoch is not None:
        state, rec = task.generator.fit(units, labels_all, directions)
        task.generator.load_state({k: v.to(device) for k, v in state.items()})
        print("GENERATOR_FIT " + json.dumps(rec, default=float), flush=True)
    if getattr(task.structure, "fit_epoch", None) is not None:
        s_state, s_rec = task.structure.fit(units, labels_all, directions)
        task.structure.load_state({k: v.to(device) for k, v in s_state.items()})
        print("STRUCTURE_FIT " + json.dumps(s_rec, default=float), flush=True)

    task.generator.on_epoch_start(16, task.loss.W)
    if hasattr(task.structure, "set_epoch"):
        task.structure.set_epoch(16)

    task.features.eval()
    task.encoder.eval()
    train_loader = datamodule.train_dataloader()

    ratios_w1: list[float] = []
    ratios_cfg: list[float] = []
    neg_pos_list: list[float] = []
    real_cos_list: list[float] = []
    syn_cos_list: list[float] = []
    k_active_val = 0.0

    for b_idx, batch in enumerate(train_loader):
        if b_idx >= args.batches:
            break
        waveform = batch["waveform"].to(device, non_blocking=True)
        label = batch["mapped_id"].to(device, non_blocking=True)
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            emb_raw = task.encoder(task.features(waveform)).float()
        x = emb_raw.detach().clone().requires_grad_(True)

        task.generator.begin_batch(16, b_idx, 0, batch)
        syn = task.generator.generate(x, label, task.loss.W)
        if syn is not None and cfg.synthetic.shared_softmax:
            real_loss, syn_loss, _ = task.loss.shared(
                x, label, syn, decouple_real=cfg.synthetic.decoupled_real_softmax
            )
            aux_loss = syn_loss
            w_cfg = float(task.synthetic_weight)
        elif syn is not None:
            real_loss, _ = task.loss.real(x, label)
            aux_loss, _ = task.loss.synthetic(syn)
            w_cfg = float(task.synthetic_weight)
        else:
            real_loss, _ = task.loss.real(x, label)
            aux_loss = task.structure(x, label)
            w_cfg = 1.0

        g_real = torch.autograd.grad(real_loss, x, retain_graph=True)[0]
        g_aux = torch.autograd.grad(aux_loss, x, retain_graph=False)[0]
        nr = g_real.norm(dim=1).clamp(min=1e-12)
        na = g_aux.norm(dim=1)
        # Only count samples that actually received synthetic/aux gradient (>0)
        active_mask = na > 1e-12
        if active_mask.any():
            r_batch = float((na[active_mask] / nr[active_mask]).median().item())
        else:
            r_batch = 0.0
        ratios_w1.append(r_batch)
        ratios_cfg.append(w_cfg * r_batch)

        bm = task.generator.batch_metrics() if hasattr(task.generator, "batch_metrics") else None
        if bm:
            neg_pos_list.append(float(bm["neg_pos_sum_med"]))
            real_cos_list.append(float(bm["real_intraclass_cos_med"]))
            syn_cos_list.append(float(bm["syn_intraclass_cos_med"]))
            k_active_val = float(bm["k_active"])

    med_r1 = float(np.median(ratios_w1)) if ratios_w1 else 0.0
    med_rcfg = float(np.median(ratios_cfg)) if ratios_cfg else 0.0
    mid = 0.5 * (args.target_low + args.target_high)
    report = {
        "config": str(args.config),
        "ckpt": str(args.ckpt),
        "decoupled_real_softmax": bool(cfg.synthetic.decoupled_real_softmax),
        "configured_syn_weight": float(task.synthetic_weight),
        "ratio_at_w1_median": round(med_r1, 5),
        "ratio_at_configured_weight": round(med_rcfg, 5),
        "recommended_weight_low": None if med_r1 <= 0 else round(args.target_low / med_r1, 4),
        "recommended_weight_mid": None if med_r1 <= 0 else round(mid / med_r1, 4),
        "recommended_weight_high": None if med_r1 <= 0 else round(args.target_high / med_r1, 4),
        "k_active": k_active_val,
        "neg_pos_sum_med": None if not neg_pos_list else round(float(np.median(neg_pos_list)), 4),
        "real_intraclass_cos_med": None if not real_cos_list else round(float(np.median(real_cos_list)), 4),
        "syn_intraclass_cos_med": None if not syn_cos_list else round(float(np.median(syn_cos_list)), 4),
    }
    print("CALIBRATION " + json.dumps(report, indent=2), flush=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
