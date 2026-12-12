"""2-Video Fair Matched-Epoch Evaluation, Frozen Layer Geometry, and Gradient Diagnostics.

Three subcommands (reusing caarma.metrics & tools.eval_acl_suite):
  1. fair-eval  : Evaluate matched epochs between B0 and candidate (never comparing mismatched epochs),
                  save per-trial .npz scores, and run Stratified Paired Bootstrap + McNemar.
  2. layer-diag : Extract block_1..block_6, ASP, and final 192-D representations on frozen checkpoints;
                  measure absolute session/speaker variance, ratio, genuine/impostor cosine, hard
                  impostor P99, and effective rank.
  3. grad-diag  : Measure real vs weighted synthetic+invariance gradient norms, cosine similarity, and
                  layerwise contributions on shared encoder parameters using saved checkpoints.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from caarma.components.session_shift_diffusion import extract_video_hash  # noqa: E402
from caarma.metrics import eer_with_threshold, effective_rank  # noqa: E402
from tools.eval_acl_suite import (  # noqa: E402
    load_trials,
    mcnemar_test,
    paired_bootstrap_eer,
    score_checkpoint_on_trials,
)


# ---------------------------------------------------------------------------
# Helpers: Checkpoint discovery & pure math diagnostics
# ---------------------------------------------------------------------------
def discover_epoch_checkpoints(run_dir: Path) -> dict[int, Path]:
    """Map epoch index -> checkpoint path inside a CAARMA run directory."""
    ckpt_dir = run_dir / "checkpoints"
    found: dict[int, Path] = {}
    if not ckpt_dir.is_dir():
        return found
    for pat, group_idx in (
        (re.compile(r"^last5_eepoch=(\d+)\.ckpt$"), 1),
        (re.compile(r"^epoch=(\d+)_cosine_eer=.*\.ckpt$"), 1),
    ):
        for p in sorted(ckpt_dir.glob("*.ckpt")):
            m = pat.match(p.name)
            if m:
                found[int(m.group(group_idx))] = p
    before_16 = ckpt_dir / "before_ep16.ckpt"
    if before_16.is_file() and 15 not in found:
        found[15] = before_16
    return found


def compute_variance_decomposition(
    vectors: np.ndarray,
    speaker_ids: Sequence[int] | np.ndarray,
    video_ids: Sequence[int] | np.ndarray,
    *,
    min_videos: int = 2,
) -> dict[str, float]:
    """Exact 3-way decomposition: within-video, between-video within-speaker (session), between-speaker."""
    vecs = np.asarray(vectors, dtype=np.float64)
    spks = np.asarray(speaker_ids, dtype=np.int64)
    vids = np.asarray(video_ids, dtype=np.int64)
    by_spk_vid: dict[tuple[int, int], list[int]] = {}
    for idx in range(len(vecs)):
        by_spk_vid.setdefault((int(spks[idx]), int(vids[idx])), []).append(idx)

    spk_to_vid_means: dict[int, list[np.ndarray]] = {}
    within_sq = 0.0
    within_cnt = 0
    for (spk, _vid), indices in by_spk_vid.items():
        utts = vecs[indices]
        vmean = utts.mean(axis=0)
        spk_to_vid_means.setdefault(spk, []).append(vmean)
        if len(indices) > 1:
            within_sq += float(np.sum((utts - vmean[None, :]) ** 2))
            within_cnt += len(indices) - 1

    spk_means: list[np.ndarray] = []
    sess_sq = 0.0
    sess_cnt = 0
    multi_spk = 0
    for _spk, vid_list in sorted(spk_to_vid_means.items()):
        stack = np.stack(vid_list, axis=0)
        smean = stack.mean(axis=0)
        spk_means.append(smean)
        if len(vid_list) >= min_videos:
            multi_spk += 1
            sess_sq += float(np.sum((stack - smean[None, :]) ** 2))
            sess_cnt += len(vid_list) - 1

    spk_stack = np.stack(spk_means, axis=0)
    grand = spk_stack.mean(axis=0, keepdims=True)
    var_spk = float(np.sum((spk_stack - grand) ** 2)) / float(max(len(spk_means) - 1, 1))
    var_sess = sess_sq / float(max(sess_cnt, 1))
    var_within = within_sq / float(max(within_cnt, 1))
    feat_norm = float(np.mean(np.linalg.norm(vecs, axis=1)))
    return {
        "session_variance": var_sess,
        "speaker_variance": var_spk,
        "within_video_variance": var_within,
        "session_to_speaker_ratio": var_sess / max(var_spk, 1e-12),
        "session_to_within_ratio": var_sess / max(var_within, 1e-12),
        "feat_l2_norm_mean": feat_norm,
        "num_speakers": float(len(spk_means)),
        "multi_video_speakers": float(multi_spk),
    }


def compute_layer_trial_geometry(
    vectors: np.ndarray,
    index_mapping: dict[str, int],
    trials: Sequence[tuple[int, str, str]],
    eval_root: Path,
) -> dict[str, float]:
    """Compute genuine/impostor cosines, hard impostor P99, EER, and effective rank for one layer."""
    centered = np.asarray(vectors, dtype=np.float64)
    centered = centered - centered.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    unit = centered / np.maximum(norms, 1e-12)

    labels = np.empty(len(trials), dtype=np.int64)
    scores = np.empty(len(trials), dtype=np.float64)
    root_str = str(eval_root)
    for i, (lbl, p1, p2) in enumerate(trials):
        k1 = os.path.normpath(os.path.join(root_str, p1.lstrip("/\\")))
        k2 = os.path.normpath(os.path.join(root_str, p2.lstrip("/\\")))
        sc = float(np.dot(unit[index_mapping[k1]], unit[index_mapping[k2]]))
        labels[i] = int(lbl)
        scores[i] = 0.0 if math.isnan(sc) else sc

    pos = scores[labels == 1]
    neg = scores[labels == 0]
    eer_val, _ = eer_with_threshold(labels, scores)
    return {
        "genuine_cos_mean": float(np.mean(pos)) if pos.size else 0.0,
        "genuine_cos_p05": float(np.percentile(pos, 5.0)) if pos.size else 0.0,
        "impostor_cos_mean": float(np.mean(neg)) if neg.size else 0.0,
        "impostor_cos_p95": float(np.percentile(neg, 95.0)) if neg.size else 0.0,
        "hard_impostor_p99": float(np.percentile(neg, 99.0)) if neg.size else 0.0,
        "cosine_margin_mean": float(np.mean(pos) - np.mean(neg)) if (pos.size and neg.size) else 0.0,
        "layer_eer_pct": float(eer_val * 100.0),
        "effective_rank": float(effective_rank(centered)),
    }


def partition_encoder_param_groups(encoder: torch.nn.Module) -> dict[str, list[torch.nn.Parameter]]:
    """Group MFAConformer parameters into embed_subsampling, blocks_0_to_2, blocks_3_to_5, asp_bn_fc."""
    groups: dict[str, list[torch.nn.Parameter]] = {
        "embed_subsampling": [],
        "blocks_0_to_2": [],
        "blocks_3_to_5": [],
        "asp_bn_fc": [],
    }
    for name, param in encoder.named_parameters():
        if not param.requires_grad:
            continue
        if ".conformer.embed." in name:
            groups["embed_subsampling"].append(param)
        elif ".conformer.encoders." in name:
            m = re.search(r"\.conformer\.encoders\.(\d+)\.", name)
            blk = int(m.group(1)) if m else 0
            key = "blocks_0_to_2" if blk <= 2 else "blocks_3_to_5"
            groups[key].append(param)
        else:
            groups["asp_bn_fc"].append(param)
    return {k: v for k, v in groups.items() if v}


def summarize_gradient_pair(
    real_grads: Sequence[torch.Tensor | None],
    syn_grads: Sequence[torch.Tensor | None],
    params: Sequence[torch.nn.Parameter],
    param_groups: dict[str, list[torch.nn.Parameter]],
) -> dict[str, Any]:
    """Compute global + layerwise norms, ratio, cosine similarity, and squared-norm shares."""
    by_id = {id(p): (rg, sg) for p, rg, sg in zip(params, real_grads, syn_grads, strict=True)}

    def _stats(param_list: Sequence[torch.nn.Parameter]) -> dict[str, float]:
        r_sq = 0.0
        s_sq = 0.0
        dot = 0.0
        for p in param_list:
            rg, sg = by_id[id(p)]
            rf = rg.detach().float() if rg is not None else torch.zeros_like(p, dtype=torch.float32)
            sf = sg.detach().float() if sg is not None else torch.zeros_like(p, dtype=torch.float32)
            r_sq += float(rf.pow(2).sum().item())
            s_sq += float(sf.pow(2).sum().item())
            dot += float((rf * sf).sum().item())
        r_norm = math.sqrt(max(r_sq, 0.0))
        s_norm = math.sqrt(max(s_sq, 0.0))
        cos = dot / max(r_norm * s_norm, 1e-12) if (r_norm > 0.0 and s_norm > 0.0) else 0.0
        return {
            "real_grad_norm": r_norm,
            "weighted_syn_grad_norm": s_norm,
            "syn_to_real_ratio": s_norm / max(r_norm, 1e-12),
            "grad_cosine": float(max(-1.0, min(1.0, cos))),
            "_real_sq": r_sq,
            "_syn_sq": s_sq,
        }

    overall = _stats(params)
    tot_r_sq = max(overall.pop("_real_sq"), 1e-12)
    tot_s_sq = max(overall.pop("_syn_sq"), 1e-12)
    layers: dict[str, dict[str, float]] = {}
    for gname, plist in param_groups.items():
        st = _stats(plist)
        r_sq = st.pop("_real_sq")
        s_sq = st.pop("_syn_sq")
        st["real_grad_sq_share"] = r_sq / tot_r_sq
        st["syn_grad_sq_share"] = s_sq / tot_s_sq
        layers[gname] = st
    return {"global": overall, "layers": layers}


# ---------------------------------------------------------------------------
# Subcommand 1: Fair Matched-Epoch 2-Video Eval + Paired Bootstrap
# ---------------------------------------------------------------------------
def run_fair_eval(args: argparse.Namespace) -> None:
    b0_dir = Path(args.b0_run)
    cand_dir = Path(args.cand_run)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    b0_ckpts = discover_epoch_checkpoints(b0_dir)
    cand_ckpts = discover_epoch_checkpoints(cand_dir)
    req_epochs = [int(x) for x in args.epochs.split(",") if x.strip()]
    matched_epochs = [ep for ep in req_epochs if ep in b0_ckpts and ep in cand_ckpts]
    if not matched_epochs:
        raise RuntimeError(
            f"No matched checkpoints found across {req_epochs}. "
            f"B0 epochs={sorted(b0_ckpts)}, Cand epochs={sorted(cand_ckpts)}"
        )

    rows: list[dict[str, Any]] = []
    b0_last5_eers: list[float] = []
    cand_last5_eers: list[float] = []
    pair_tests: dict[str, Any] = {}

    for ep in matched_epochs:
        s_b0 = score_checkpoint_on_trials(
            b0_dir, b0_ckpts[ep], args.trial_path, args.eval_root,
            out_npz=out_dir / f"b0_ep{ep}.npz", device=args.device,
        )
        s_ca = score_checkpoint_on_trials(
            cand_dir, cand_ckpts[ep], args.trial_path, args.eval_root,
            out_npz=out_dir / f"cand_ep{ep}.npz", device=args.device,
        )
        b_npz = np.load(s_b0["scores_npz"])
        c_npz = np.load(s_ca["scores_npz"])
        boot = paired_bootstrap_eer(
            b_npz["labels"],
            b_npz["scores"],
            c_npz["scores"],
            cross_video_mask=b_npz["cross_video_mask"],
            tau_a=float(b_npz["tau_eer"][0]),
            tau_b=float(c_npz["tau_eer"][0]),
            n_resamples=args.resamples,
            seed=42,
        )
        mcn = mcnemar_test(
            b_npz["labels"], b_npz["scores"], float(b_npz["tau_eer"][0]),
            c_npz["scores"], float(c_npz["tau_eer"][0]),
        )
        if 55 <= ep <= 59:
            b0_last5_eers.append(float(s_b0["eer_pct"]))
            cand_last5_eers.append(float(s_ca["eer_pct"]))
        rows.append({"epoch": ep, "b0": s_b0, "cand": s_ca, "bootstrap": boot, "mcnemar": mcn})
        pair_tests[f"ep_{ep}"] = {"bootstrap": boot, "mcnemar": mcn}

    swa_cmp = None
    b0_swa = b0_dir / "checkpoints" / "swa_last_5.ckpt"
    ca_swa = cand_dir / "checkpoints" / "swa_last_5.ckpt"
    if b0_swa.is_file() and ca_swa.is_file():
        s_b0_swa = score_checkpoint_on_trials(
            b0_dir, b0_swa, args.trial_path, args.eval_root,
            out_npz=out_dir / "b0_swa5.npz", device=args.device,
        )
        s_ca_swa = score_checkpoint_on_trials(
            cand_dir, ca_swa, args.trial_path, args.eval_root,
            out_npz=out_dir / "cand_swa5.npz", device=args.device,
        )
        b_npz = np.load(s_b0_swa["scores_npz"])
        c_npz = np.load(s_ca_swa["scores_npz"])
        swa_cmp = {
            "b0": s_b0_swa,
            "cand": s_ca_swa,
            "bootstrap": paired_bootstrap_eer(
                b_npz["labels"],
                b_npz["scores"],
                c_npz["scores"],
                cross_video_mask=b_npz["cross_video_mask"],
                tau_a=float(b_npz["tau_eer"][0]),
                tau_b=float(c_npz["tau_eer"][0]),
                n_resamples=args.resamples,
                seed=42,
            ),
            "mcnemar": mcnemar_test(
                b_npz["labels"], b_npz["scores"], float(b_npz["tau_eer"][0]),
                c_npz["scores"], float(c_npz["tau_eer"][0]),
            ),
        }

    payload = {
        "matched_epochs": matched_epochs,
        "rows": rows,
        "matched_last5_mean_eer": {
            "epochs": [ep for ep in matched_epochs if 55 <= ep <= 59],
            "b0": None if not b0_last5_eers else round(sum(b0_last5_eers) / len(b0_last5_eers), 4),
            "cand": None if not cand_last5_eers else round(sum(cand_last5_eers) / len(cand_last5_eers), 4),
        },
        "swa_last_5": swa_cmp,
    }
    (out_dir / "fair_eval_2v.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("FAIR_EVAL_2V " + json.dumps(payload))


# ---------------------------------------------------------------------------
# Subcommand 2: Frozen Checkpoint Layer-by-Layer Variance & Geometry Diag
# ---------------------------------------------------------------------------
def _extract_layer_vectors(
    features: torch.nn.Module,
    encoder: torch.nn.Module,
    paths: Sequence[str],
    sample_rate: int,
    device: torch.device,
    *,
    batch_size: int = 64,
) -> dict[str, np.ndarray]:
    import torchaudio

    conf = encoder.net.conformer
    n_blocks = len(conf.encoders)
    layer_lists: dict[str, list[np.ndarray]] = {f"block_{i + 1}": [] for i in range(n_blocks)}
    layer_lists["asp"] = []
    layer_lists["final_192d"] = []

    with torch.no_grad():
        for start in range(0, len(paths), batch_size):
            batch_paths = paths[start : start + batch_size]
            wavs = []
            max_len = 0
            for p in batch_paths:
                w, sr = torchaudio.load(p)
                if w.shape[0] > 1:
                    w = w.mean(dim=0, keepdim=True)
                if sr != sample_rate:
                    w = torchaudio.functional.resample(w, sr, sample_rate)
                wavs.append(w.squeeze(0))
                max_len = max(max_len, int(w.shape[-1]))
            padded = torch.zeros((len(wavs), max_len), dtype=torch.float32)
            for idx, w in enumerate(wavs):
                padded[idx, : w.shape[-1]] = w
            feats = features(padded.to(device))
            _, prefix_out, _, _, _ = encoder._run_prefix(feats, n_blocks - 1)
            for idx, h in enumerate(prefix_out):
                layer_lists[f"block_{idx + 1}"].append(h.float().mean(dim=1).cpu().numpy())
            cat = torch.cat(prefix_out, dim=-1)
            if conf.normalize_before:
                cat = conf.after_norm(cat)
            asp = encoder.net.pooling(cat.permute(0, 2, 1))
            layer_lists["asp"].append(asp.squeeze(-1).float().cpu().numpy())
            normed = encoder.net.bn(asp)
            final = encoder.net.fc(normed.permute(0, 2, 1)).squeeze(1)
            layer_lists["final_192d"].append(final.float().cpu().numpy())

    return {k: np.concatenate(v, axis=0) for k, v in layer_lists.items()}


def run_layer_diag(args: argparse.Namespace) -> None:
    import caarma.components  # noqa: F401
    from caarma.config import load_config
    from caarma.registry import build

    cfg = load_config(args.config)
    dev = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    feat = build("features", cfg.features.name, cfg.features.params).to(dev).eval()
    enc = build("encoder", cfg.encoder.name, cfg.encoder.params).to(dev).eval()
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    enc.load_state_dict({k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")}, strict=True)
    feat_sd = {k[len("features."):]: v for k, v in sd.items() if k.startswith("features.")}
    if feat_sd:
        feat.load_state_dict(feat_sd, strict=True)

    # Pass A: 2-video training manifest -> absolute session vs speaker variance
    train_paths: list[str] = []
    train_spks: list[int] = []
    train_vids: list[int] = []
    spk_map: dict[str, int] = {}
    with Path(args.train_manifest).open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            p = row["utt_paths"]
            s_raw = row.get("speaker") or Path(p).parent.parent.name
            if s_raw not in spk_map:
                spk_map[s_raw] = len(spk_map)
            train_paths.append(p)
            train_spks.append(spk_map[s_raw])
            train_vids.append(extract_video_hash(p))

    sr = int(cfg.dataset.params.get("sample_rate", 16000))
    # Use batch_size=1 so zero-padding never distorts temporal mean / ASP variances across variable-length WAVs
    train_vecs = _extract_layer_vectors(feat, enc, train_paths, sr, dev, batch_size=1)

    # Pass B: Vox1-O trials -> genuine / impostor / P99 / erank
    trials = load_trials(args.trial_path)
    unique_rels = sorted({p for _, p1, p2 in trials for p in (p1, p2)})
    full_eval_paths = [os.path.normpath(os.path.join(str(args.eval_root), r.lstrip("/\\"))) for r in unique_rels]
    idx_map = {p: i for i, p in enumerate(full_eval_paths)}
    eval_vecs = _extract_layer_vectors(feat, enc, full_eval_paths, sr, dev, batch_size=1)

    report: dict[str, Any] = {
        "checkpoint": str(args.checkpoint),
        "config": str(args.config),
        "layers": {},
    }
    for lname in train_vecs:
        var_stats = compute_variance_decomposition(train_vecs[lname], train_spks, train_vids)
        geo_stats = compute_layer_trial_geometry(eval_vecs[lname], idx_map, trials, Path(args.eval_root))
        report["layers"][lname] = {**var_stats, **geo_stats}

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("LAYER_DIAG " + json.dumps(report))


# ---------------------------------------------------------------------------
# Subcommand 3: Shared Encoder Gradient Diagnostics
# ---------------------------------------------------------------------------
def run_grad_diag(args: argparse.Namespace) -> None:
    import caarma.components  # noqa: F401
    from caarma.config import load_config
    from caarma.train import CaarmaTask, count_speakers

    cfg = load_config(args.config, validate_components=True)
    dev = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    n_spk = count_speakers(cfg.data.train_manifest)
    task = CaarmaTask(cfg, num_speakers=n_spk).to(dev)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    task.load_state_dict(ckpt["state_dict"], strict=True)
    gen_state = ckpt.get("generator_state")
    if gen_state is not None:
        task.generator.restore_checkpoint_state(gen_state, dev)
    epoch_idx = int(ckpt.get("epoch", 56))
    task.generator.on_epoch_start(epoch_idx, task.loss.W)

    from caarma.registry import build
    ds = build("dataset", cfg.dataset.name, cfg.dataset.params)
    dl = ds.train_dataloader(cfg.data, seed=cfg.optim.seed)
    enc_params = [p for p in task.encoder.parameters() if p.requires_grad]
    groups = partition_encoder_param_groups(task.encoder)

    task.features.eval()
    task.encoder.train()
    task.loss.train()

    batch_reports: list[dict[str, Any]] = []
    for b_idx, batch in enumerate(dl):
        if b_idx >= int(args.num_batches):
            break
        wav = batch["waveform"].to(dev)
        lbl = batch["mapped_id"].to(dev)
        task.generator.begin_batch(epoch_idx, b_idx, 0, batch)
        feat = task.features(wav)
        embedding, shifted_embedding = task.encoder.forward_with_mid_shift(
            feat, task.generator.layer_idx, task.generator.make_mid_shift
        )
        if shifted_embedding is None:
            raise RuntimeError("Generator inactive at gradient diagnostic checkpoint/epoch")
        decouple = bool(cfg.synthetic.decoupled_real_softmax)
        if getattr(task.generator, "virtual_speakers", False):
            virt_batch, inv_loss = task.generator.build_virtual_batch(shifted_embedding, task.loss.W)
            if isinstance(virt_batch, (list, tuple)):
                real_loss, syn_0, _ = task.loss.shared(embedding, lbl, virt_batch[0], decouple_real=decouple)
                syn_losses = [syn_0] + [
                    task.loss.shared(embedding, lbl, vb, decouple_real=decouple)[1] for vb in virt_batch[1:]
                ]
                syn_loss = sum(syn_losses) / float(len(syn_losses))
            else:
                real_loss, syn_loss, _ = task.loss.shared(embedding, lbl, virt_batch, decouple_real=decouple)
        else:
            real_loss, _ = task.loss.real(embedding, lbl)
            syn_loss, _ = task.loss.real(shifted_embedding, lbl)
            inv_loss = task.generator.invariance_loss(embedding, shifted_embedding)

        weighted_syn = task.synthetic_weight * syn_loss + inv_loss
        g_real = torch.autograd.grad(real_loss, enc_params, retain_graph=True, allow_unused=True)
        g_syn = torch.autograd.grad(weighted_syn, enc_params, retain_graph=False, allow_unused=True)
        rep = summarize_gradient_pair(g_real, g_syn, enc_params, groups)
        rep["real_loss"] = float(real_loss.item())
        rep["weighted_syn_loss"] = float(weighted_syn.item())
        batch_reports.append(rep)
        task.generator.end_batch(main_update=False)

    # Aggregate mean across batches
    agg_global: dict[str, float] = {}
    for k in batch_reports[0]["global"]:
        agg_global[k] = float(np.mean([r["global"][k] for r in batch_reports]))
    agg_layers: dict[str, dict[str, float]] = {}
    for lname in batch_reports[0]["layers"]:
        agg_layers[lname] = {
            k: float(np.mean([r["layers"][lname][k] for r in batch_reports]))
            for k in batch_reports[0]["layers"][lname]
        }
    out = {
        "checkpoint": str(args.checkpoint),
        "epoch": epoch_idx,
        "num_batches": len(batch_reports),
        "global": agg_global,
        "layers": agg_layers,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("GRAD_DIAG " + json.dumps(out))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_fe = sub.add_parser("fair-eval")
    p_fe.add_argument("--b0-run", required=True, type=Path)
    p_fe.add_argument("--cand-run", required=True, type=Path)
    p_fe.add_argument("--trial-path", required=True, type=Path)
    p_fe.add_argument("--eval-root", required=True, type=Path)
    p_fe.add_argument("--out-dir", required=True, type=Path)
    p_fe.add_argument("--epochs", default="44,49,54,55,56,57,58,59")
    p_fe.add_argument("--resamples", type=int, default=10000)
    p_fe.add_argument("--device", default="cuda")

    p_ld = sub.add_parser("layer-diag")
    p_ld.add_argument("--config", required=True, type=Path)
    p_ld.add_argument("--checkpoint", required=True, type=Path)
    p_ld.add_argument("--train-manifest", required=True, type=Path)
    p_ld.add_argument("--trial-path", required=True, type=Path)
    p_ld.add_argument("--eval-root", required=True, type=Path)
    p_ld.add_argument("--out-json", required=True, type=Path)
    p_ld.add_argument("--device", default="cuda")

    p_gd = sub.add_parser("grad-diag")
    p_gd.add_argument("--config", required=True, type=Path)
    p_gd.add_argument("--checkpoint", required=True, type=Path)
    p_gd.add_argument("--num-batches", type=int, default=5)
    p_gd.add_argument("--out-json", required=True, type=Path)
    p_gd.add_argument("--device", default="cuda")

    args = parser.parse_args(argv)
    if args.cmd == "fair-eval":
        run_fair_eval(args)
    elif args.cmd == "layer-diag":
        run_layer_diag(args)
    elif args.cmd == "grad-diag":
        run_grad_diag(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
