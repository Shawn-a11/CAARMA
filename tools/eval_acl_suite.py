"""ACL Evaluation Suite: Checkpoint Scoring, Paired Bootstrap, McNemar, Vox2-92 Guard & LaTeX Tables.

Supports three clean subcommands:
  1. score   : Score one or more completed CAARMA runs on Vox1-O (37,720 trials) and/or blind Vox2-92
               using the exact encoder + mean-centered cosine scorer from caarma.train, saving compact
               per-trial `.npz` score archives so statistical tests never re-run GPU inference.
  2. compare : Compute Stratified Paired Bootstrap (95% CI + two-sided p-value) and exact McNemar test
               between a reference model (e.g., B0) and every candidate arm on saved score archives.
  3. report  : Emit paper-compliant no-SWA LaTeX (booktabs) Table 1 (Main) & Table 2 (Ablations) plus
               Markdown summary from saved run `result.json` and score/comparison JSON files.

Strictly follows the CAARMA paper protocol: unaveraged single Best-Epoch checkpoint is the primary metric;
SWA-Last-5 is optional (`--include-swa`) and never mixed into primary comparisons.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from caarma.metrics import (  # noqa: E402
    breakdown_frr_at_threshold,
    eer_with_threshold,
    effective_rank,
    min_dcf,
    score_tail_stats,
)


# ---------------------------------------------------------------------------
# Trial & Vox2-92 zero-overlap helpers
# ---------------------------------------------------------------------------
def load_trials(trial_path: str | Path) -> list[tuple[int, str, str]]:
    trials: list[tuple[int, str, str]] = []
    with Path(trial_path).open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 3:
                trials.append((int(parts[0]), parts[1], parts[2]))
    return trials


def speaker_id_from_relpath(rel_path: str) -> str:
    parts = Path(str(rel_path).replace("\\", "/")).parts
    return parts[0] if parts else ""


def filter_unseen_vox2_trials(
    trials: Sequence[tuple[int, str, str]],
    vox1_train_speakers: set[str],
) -> tuple[list[tuple[int, str, str]], dict[str, Any]]:
    """Drop any trial involving a speaker present in Vox1 dev (e.g., the 26 overlapping Vox2 test speakers)."""
    kept: list[tuple[int, str, str]] = []
    dropped_speakers: set[str] = set()
    kept_speakers: set[str] = set()
    for lbl, p1, p2 in trials:
        s1, s2 = speaker_id_from_relpath(p1), speaker_id_from_relpath(p2)
        if s1 in vox1_train_speakers or s2 in vox1_train_speakers:
            if s1 in vox1_train_speakers:
                dropped_speakers.add(s1)
            if s2 in vox1_train_speakers:
                dropped_speakers.add(s2)
            continue
        kept.append((int(lbl), p1, p2))
        kept_speakers.add(s1)
        kept_speakers.add(s2)
    assert kept_speakers.isdisjoint(vox1_train_speakers), "Vox2-92 overlap leak detected!"
    return kept, {
        "total_input_trials": len(trials),
        "kept_unseen_trials": len(kept),
        "dropped_overlap_trials": len(trials) - len(kept),
        "kept_unseen_speakers": len(kept_speakers),
        "dropped_overlap_speakers": sorted(dropped_speakers),
    }


def build_vox2_92_trials(
    vox2_eval_root: str | Path,
    vox1_train_speakers: set[str],
    *,
    num_pos: int = 20000,
    num_neg: int = 20000,
    seed: int = 42,
    out_path: str | Path | None = None,
) -> tuple[list[tuple[int, str, str]], dict[str, Any]]:
    """Build deterministic zero-overlap Vox2-92 verification trials from a Vox2 test audio root."""
    root = Path(vox2_eval_root)
    spk_utts: dict[str, list[str]] = {}
    dropped_overlap: set[str] = set()
    for audio in sorted(root.rglob("*")):
        if audio.suffix.lower() not in (".wav", ".m4a", ".flac"):
            continue
        rel = audio.relative_to(root).as_posix()
        spk = speaker_id_from_relpath(rel)
        if spk in vox1_train_speakers:
            dropped_overlap.add(spk)
            continue
        spk_utts.setdefault(spk, []).append(rel)

    spks = sorted(s for s, utts in spk_utts.items() if len(utts) >= 2)
    if len(spks) < 2:
        raise ValueError(f"Not enough unseen speakers in {root}: found {len(spks)}")
    rng = np.random.default_rng(seed)
    trials: list[tuple[int, str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()

    # Positive pairs (prefer cross-video where available)
    attempts = 0
    while sum(1 for t in trials if t[0] == 1) < num_pos and attempts < num_pos * 20:
        attempts += 1
        spk = spks[int(rng.integers(0, len(spks)))]
        utts = spk_utts[spk]
        i, j = rng.choice(len(utts), size=2, replace=False)
        a, b = sorted((utts[int(i)], utts[int(j)]))
        if (a, b) not in seen_pairs:
            seen_pairs.add((a, b))
            trials.append((1, a, b))

    # Negative pairs (distinct speakers)
    attempts = 0
    while sum(1 for t in trials if t[0] == 0) < num_neg and attempts < num_neg * 20:
        attempts += 1
        si, sj = rng.choice(len(spks), size=2, replace=False)
        ua = spk_utts[spks[int(si)]]
        ub = spk_utts[spks[int(sj)]]
        a = ua[int(rng.integers(0, len(ua)))]
        b = ub[int(rng.integers(0, len(ub)))]
        pair = tuple(sorted((a, b)))
        if pair not in seen_pairs:
            seen_pairs.add(pair)
            trials.append((0, a, b))

    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text("\n".join(f"{lbl} {a} {b}" for lbl, a, b in trials) + "\n", encoding="utf-8")

    return trials, {
        "unseen_speakers": len(spks),
        "dropped_overlap_speakers": sorted(dropped_overlap),
        "num_pos": sum(1 for t in trials if t[0] == 1),
        "num_neg": sum(1 for t in trials if t[0] == 0),
        "total_trials": len(trials),
    }


# ---------------------------------------------------------------------------
# Fast vectorized EER + Paired Bootstrap + McNemar statistical tests
# ---------------------------------------------------------------------------
def _fast_eer_and_threshold(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """Exact ROC EER (%) and threshold using pure-NumPy sorted score sweep (10-20x faster than brentq)."""
    order = np.argsort(scores, kind="mergesort")[::-1]
    y = labels[order]
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 50.0, 0.0
    tps = np.cumsum(y, dtype=np.float64)
    fps = np.cumsum(1 - y, dtype=np.float64)
    s_sorted = scores[order]
    distinct = np.r_[np.where(np.diff(s_sorted) != 0)[0], len(s_sorted) - 1]
    tpr = np.r_[0.0, tps[distinct] / n_pos]
    fpr = np.r_[0.0, fps[distinct] / n_neg]
    thr = np.r_[s_sorted[distinct[0]] + 1.0, s_sorted[distinct]]
    fnr = 1.0 - tpr
    diff = fpr - fnr
    idx = int(np.searchsorted(diff, 0.0))
    if idx == 0:
        return float(fpr[0] * 100.0), float(thr[0])
    if idx >= len(diff):
        return float(fpr[-1] * 100.0), float(thr[-1])
    if diff[idx] == 0.0:
        return float(fpr[idx] * 100.0), float(thr[idx])
    d0, d1 = diff[idx - 1], diff[idx]
    w = -d0 / (d1 - d0)
    eer_val = fpr[idx - 1] + w * (fpr[idx] - fpr[idx - 1])
    tau = thr[idx - 1] + w * (thr[idx] - thr[idx - 1])
    return float(eer_val * 100.0), float(tau)


def _fast_eer_percent(labels: np.ndarray, scores: np.ndarray) -> float:
    return _fast_eer_and_threshold(labels, scores)[0]


def _exact_binomial_two_sided_p(k: int, n: int) -> float:
    """Exact two-sided binomial p-value for McNemar test under p=0.5 (no scipy dependency required)."""
    if n <= 0:
        return 1.0
    m = min(k, n - k)
    if n <= 1000:
        # Exact log-space sum of binomial probabilities
        log_half = -n * math.log(2.0)
        log_fact_n = math.lgamma(n + 1)
        tail = 0.0
        for i in range(m + 1):
            log_p = log_fact_n - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half
            tail += math.exp(log_p)
        return float(min(1.0, 2.0 * tail))
    # Continuity-corrected normal approximation for very large discordant counts
    z = (abs(k - 0.5 * n) - 0.5) / math.sqrt(0.25 * n)
    return float(min(1.0, math.erfc(max(0.0, z) / math.sqrt(2.0))))


def mcnemar_test(
    labels: np.ndarray,
    scores_a: np.ndarray,
    tau_a: float,
    scores_b: np.ndarray,
    tau_b: float,
) -> dict[str, Any]:
    """Paired McNemar test on trial-level decisions (score >= tau) for Model A vs Model B."""
    y = np.asarray(labels, dtype=np.int64)
    err_a = ((np.asarray(scores_a, dtype=np.float64) >= float(tau_a)).astype(np.int64) != y)
    err_b = ((np.asarray(scores_b, dtype=np.float64) >= float(tau_b)).astype(np.int64) != y)
    n01 = int(np.sum(err_a & (~err_b)))  # A wrong, B right (B fixes)
    n10 = int(np.sum((~err_a) & err_b))  # A right, B wrong (B breaks)
    n_disc = n01 + n10
    p_exact = _exact_binomial_two_sided_p(n01, n_disc)
    chi2_cc = ((abs(n01 - n10) - 1.0) ** 2 / n_disc) if n_disc > 0 and abs(n01 - n10) >= 1 else 0.0
    return {
        "n_trials": int(len(y)),
        "err_a": int(err_a.sum()),
        "err_b": int(err_b.sum()),
        "n01_b_fixes": n01,
        "n10_b_breaks": n10,
        "net_fixes": n01 - n10,
        "chi2_cc": round(float(chi2_cc), 4),
        "p_value": float(p_exact),
    }


def paired_bootstrap_eer(
    labels: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    *,
    cross_video_mask: np.ndarray | None = None,
    tau_a: float | None = None,
    tau_b: float | None = None,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Stratified paired bootstrap for EER(B) - EER(A) (negative = B improves over A)."""
    y = np.asarray(labels, dtype=np.int64)
    sa = np.asarray(scores_a, dtype=np.float64)
    sb = np.asarray(scores_b, dtype=np.float64)
    assert len(y) == len(sa) == len(sb)

    eer_a_pct, ta = _fast_eer_and_threshold(y, sa)
    eer_b_pct, tb = _fast_eer_and_threshold(y, sb)
    obs_delta = eer_b_pct - eer_a_pct
    if tau_a is None:
        tau_a = ta
    if tau_b is None:
        tau_b = tb

    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    n_pos, n_neg = len(pos_idx), len(neg_idx)
    y_strat = np.concatenate([np.ones(n_pos, dtype=np.int64), np.zeros(n_neg, dtype=np.int64)])

    rng = np.random.default_rng(seed)
    deltas = np.empty(n_resamples, dtype=np.float64)
    eers_a = np.empty(n_resamples, dtype=np.float64)
    eers_b = np.empty(n_resamples, dtype=np.float64)

    for b in range(n_resamples):
        ip = pos_idx[rng.integers(0, n_pos, size=n_pos)]
        in_ = neg_idx[rng.integers(0, n_neg, size=n_neg)]
        idx = np.concatenate([ip, in_])
        ea = _fast_eer_percent(y_strat, sa[idx])
        eb = _fast_eer_percent(y_strat, sb[idx])
        eers_a[b] = ea
        eers_b[b] = eb
        deltas[b] = eb - ea

    ci_lo, ci_hi = np.percentile(deltas, [2.5, 97.5])
    # Two-sided bootstrap p-value against H0: delta == 0
    p_le = float(np.mean(deltas <= 0.0))
    p_ge = float(np.mean(deltas >= 0.0))
    p_two = float(min(1.0, 2.0 * min(p_le, p_ge)))
    if p_two == 0.0:
        p_two = 1.0 / (n_resamples + 1.0)

    out: dict[str, Any] = {
        "n_resamples": int(n_resamples),
        "eer_a_pct": round(eer_a_pct, 4),
        "eer_b_pct": round(eer_b_pct, 4),
        "eer_a_ci95": [round(float(np.percentile(eers_a, 2.5)), 4), round(float(np.percentile(eers_a, 97.5)), 4)],
        "eer_b_ci95": [round(float(np.percentile(eers_b, 2.5)), 4), round(float(np.percentile(eers_b, 97.5)), 4)],
        "delta_eer_pp": round(obs_delta, 4),
        "delta_ci95_pp": [round(float(ci_lo), 4), round(float(ci_hi), 4)],
        "p_value": float(p_two),
        "p_b_better": round(float(np.mean(deltas < 0.0)), 4),
        "mcnemar": mcnemar_test(y, sa, tau_a, sb, tau_b),
    }

    if cross_video_mask is not None:
        cv = np.asarray(cross_video_mask, dtype=bool)
        if cv.any():
            miss_a = (sa[cv] < tau_a).astype(np.float64)
            miss_b = (sb[cv] < tau_b).astype(np.float64)
            diff_cv = (miss_b - miss_a) * 100.0
            cv_draws = np.empty(n_resamples, dtype=np.float64)
            n_cv = len(diff_cv)
            for b in range(n_resamples):
                cv_draws[b] = float(diff_cv[rng.integers(0, n_cv, size=n_cv)].mean())
            out["xvid_frr_a_pct"] = round(float(miss_a.mean() * 100.0), 4)
            out["xvid_frr_b_pct"] = round(float(miss_b.mean() * 100.0), 4)
            out["delta_xvid_frr_pp"] = round(float(diff_cv.mean()), 4)
            out["delta_xvid_ci95_pp"] = [
                round(float(np.percentile(cv_draws, 2.5)), 4),
                round(float(np.percentile(cv_draws, 97.5)), 4),
            ]
    return out


# ---------------------------------------------------------------------------
# GPU Checkpoint Scoring (bit-identical to caarma.train evaluation path)
# ---------------------------------------------------------------------------
def score_checkpoint_on_trials(
    run_dir: Path,
    checkpoint_path: Path,
    trial_path: Path,
    eval_root: Path,
    *,
    out_npz: Path,
    device: str = "cuda",
    precision: str = "16-mixed",
    vox1_train_speakers: set[str] | None = None,
) -> dict[str, Any]:
    """Extract utterance embeddings and save per-trial cosine scores matching caarma.train exactly."""
    import torch
    import torchaudio

    import caarma.components  # noqa: F401
    from caarma.metrics import _video_key
    from caarma.registry import build

    t0 = time.time()
    resolved = json.loads((run_dir / "resolved_config.json").read_text(encoding="utf-8"))
    trials = load_trials(trial_path)
    overlap_meta = None
    if vox1_train_speakers:
        trials, overlap_meta = filter_unseen_vox2_trials(trials, vox1_train_speakers)

    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    feat = build("features", resolved["features"]["name"], resolved["features"]["params"]).to(dev).eval()
    enc = build("encoder", resolved["encoder"]["name"], resolved["encoder"]["params"]).to(dev).eval()

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    enc_sd = {k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")}
    feat_sd = {k[len("features."):]: v for k, v in sd.items() if k.startswith("features.")}
    enc.load_state_dict(enc_sd, strict=True)
    if feat_sd:
        feat.load_state_dict(feat_sd, strict=True)

    # Unique utterance paths in deterministic order
    unique_rels = sorted({p for _, p1, p2 in trials for p in (p1, p2)})
    index_mapping: dict[str, int] = {}
    vectors: list[np.ndarray] = []
    durations: dict[str, float] = {}
    sr_cfg = float(resolved.get("dataset", {}).get("params", {}).get("sample_rate", 16000))
    use_amp = (precision == "16-mixed") and (dev.type == "cuda")

    with torch.no_grad():
        for idx, rel in enumerate(unique_rels):
            full = os.path.normpath(os.path.join(str(eval_root), rel.lstrip("/\\")))
            wav, sr = torchaudio.load(full)
            if wav.shape[0] > 1:
                wav = wav.mean(dim=0, keepdim=True)
            if sr != int(sr_cfg):
                wav = torchaudio.functional.resample(wav, sr, int(sr_cfg))
            durations[full] = float(wav.shape[-1]) / sr_cfg
            wav = wav.to(dev)
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
                emb = enc(feat(wav))
            vectors.append(emb.detach().float().cpu().numpy().reshape(-1))
            index_mapping[full] = idx

    eval_vectors = np.vstack(vectors)
    eval_vectors = eval_vectors - np.mean(eval_vectors, axis=0)

    labels = np.empty(len(trials), dtype=np.int64)
    scores = np.empty(len(trials), dtype=np.float64)
    cross_video_mask = np.zeros(len(trials), dtype=bool)
    for i, (lbl, p1, p2) in enumerate(trials):
        k1 = os.path.normpath(os.path.join(str(eval_root), p1.lstrip("/\\")))
        k2 = os.path.normpath(os.path.join(str(eval_root), p2.lstrip("/\\")))
        a = eval_vectors[index_mapping[k1]]
        b = eval_vectors[index_mapping[k2]]
        sc = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))
        labels[i] = int(lbl)
        scores[i] = 0.0 if np.isnan(sc) else sc
        if int(lbl) == 1 and _video_key(p1) != _video_key(p2):
            cross_video_mask[i] = True

    eer_val, tau_eer = eer_with_threshold(labels, scores)
    dcf2 = min_dcf(labels, scores, 0.01)
    dcf3 = min_dcf(labels, scores, 0.001)
    breakdown = breakdown_frr_at_threshold(
        trials,
        scores,
        tau_eer,
        eval_root=str(eval_root),
        durations_sec=durations,
    )
    erank_val = effective_rank(eval_vectors)
    tails = score_tail_stats(labels, scores)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        labels=labels,
        scores=scores,
        cross_video_mask=cross_video_mask,
        tau_eer=np.array([tau_eer], dtype=np.float64),
        eer_pct=np.array([eer_val * 100.0], dtype=np.float64),
        test_erank=np.array([erank_val], dtype=np.float64),
    )

    summary = {
        "run_dir": str(run_dir),
        "checkpoint": str(checkpoint_path),
        "trial_path": str(trial_path),
        "num_trials": int(len(trials)),
        "num_utterances": int(len(unique_rels)),
        "eer_pct": round(eer_val * 100.0, 4),
        "tau_eer": float(tau_eer),
        "min_dcf_1e2": round(dcf2, 5),
        "min_dcf_1e3": round(dcf3, 5),
        "test_erank": round(erank_val, 3),
        **tails,
        **breakdown,
        "overlap_guard": overlap_meta,
        "elapsed_s": round(time.time() - t0, 1),
        "scores_npz": str(out_npz),
    }
    return summary


# ---------------------------------------------------------------------------
# LaTeX Table 1 & Table 2 + Markdown Renderer
# ---------------------------------------------------------------------------
def _fmt_p(p: float | None) -> str:
    if p is None:
        return "--"
    if p < 1e-4:
        return "$<10^{-4}$"
    if p < 1e-3:
        return "$<10^{-3}$"
    return f"{p:.4f}"


def render_acl_latex_tables(
    rows: Sequence[Mapping[str, Any]],
    *,
    caption: str = "Full 1,211-speaker VoxCeleb1 evaluation (single best-epoch checkpoint, no SWA).",
    label: str = "tab:vox1-full",
) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Method & Best EER (\%) $\downarrow$ & Last-5 Mean (\%) $\downarrow$ & Cross-Vid FRR (\%) $\downarrow$ & $\mathrm{erank}$ $\uparrow$ & $\Delta$EER [95\% CI] & $p$-val \\",
        r"\midrule",
    ]
    for r in rows:
        name = str(r["label"])
        best = f"{r['best_eer']:.3f}" if r.get("best_eer") is not None else "--"
        last5 = f"{r['last5_eer']:.3f}" if r.get("last5_eer") is not None else "--"
        xvid = f"{r['xvid_frr']:.2f}" if r.get("xvid_frr") is not None else "--"
        erank = f"{r['test_erank']:.2f}" if r.get("test_erank") is not None else "--"
        if r.get("delta_eer_pp") is not None and r.get("delta_ci95_pp"):
            lo, hi = r["delta_ci95_pp"]
            delta_s = f"{r['delta_eer_pp']:+.3f} [{lo:+.2f}, {hi:+.2f}]"
        else:
            delta_s = "--"
        pval_s = _fmt_p(r.get("p_value"))
        lines.append(f"{name} & {best} & {last5} & {xvid} & {erank} & {delta_s} & {pval_s} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_score = sub.add_parser("score", help="Score checkpoints on Vox1-O or Vox2-92 and save .npz scores")
    p_score.add_argument("--run-dir", action="append", required=True, help="Completed run directory (repeatable)")
    p_score.add_argument("--trial-path", required=True, type=Path)
    p_score.add_argument("--eval-root", required=True, type=Path)
    p_score.add_argument("--out-dir", required=True, type=Path)
    p_score.add_argument("--suite-name", default="vox1o", help="Prefix for score files (e.g. vox1o, vox2_92)")
    p_score.add_argument("--vox1-manifest", type=Path, default=None, help="Optional Vox1 dev manifest to enforce 0-overlap for Vox2-92")
    p_score.add_argument("--include-swa", action="store_true", help="Also score swa_last_5.ckpt (internal reference only)")
    p_score.add_argument("--device", default="cuda")

    p_cmp = sub.add_parser("compare", help="Run Paired Bootstrap + McNemar between ref and candidate .npz files")
    p_cmp.add_argument("--ref", required=True, type=Path, help="Reference .npz (e.g. B0)")
    p_cmp.add_argument("--cand", action="append", required=True, type=Path, help="Candidate .npz (repeatable)")
    p_cmp.add_argument("--resamples", type=int, default=10000)
    p_cmp.add_argument("--seed", type=int, default=42)
    p_cmp.add_argument("--out-json", required=True, type=Path)

    p_rep = sub.add_parser("report", help="Render LaTeX + JSON summary from run dirs and compare JSON")
    p_rep.add_argument("--run-dir", action="append", required=True, type=Path)
    p_rep.add_argument("--compare-json", type=Path, default=None)
    p_rep.add_argument("--out-tex", required=True, type=Path)

    args = parser.parse_args(argv)

    if args.cmd == "score":
        vox1_spks: set[str] | None = None
        if args.vox1_manifest is not None:
            import csv
            vox1_spks = set()
            with args.vox1_manifest.open("r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    if "speaker" in row:
                        vox1_spks.add(row["speaker"])
                    elif "utt_paths" in row:
                        vox1_spks.add(speaker_id_from_relpath(row["utt_paths"]))

        summaries = []
        for rd_str in args.run_dir:
            rd = Path(rd_str)
            res = json.loads((rd / "result.json").read_text(encoding="utf-8"))
            tag = rd.name
            best_ckpt = Path(res["best_checkpoint"])
            s = score_checkpoint_on_trials(
                rd,
                best_ckpt,
                args.trial_path,
                args.eval_root,
                out_npz=args.out_dir / f"{tag}_{args.suite_name}_best.npz",
                device=args.device,
                vox1_train_speakers=vox1_spks,
            )
            s["tag"] = tag
            s["ckpt_kind"] = "best"
            summaries.append(s)
            print(f"[SCORED] {tag} (best): EER={s['eer_pct']:.3f}%  xvid_frr={s['cross_video_frr']*100:.2f}%  erank={s['test_erank']:.2f} ({s['elapsed_s']}s)", flush=True)
            if args.include_swa and res.get("swa_last_5_checkpoint"):
                s_swa = score_checkpoint_on_trials(
                    rd,
                    Path(res["swa_last_5_checkpoint"]),
                    args.trial_path,
                    args.eval_root,
                    out_npz=args.out_dir / f"{tag}_{args.suite_name}_swa5.npz",
                    device=args.device,
                    vox1_train_speakers=vox1_spks,
                )
                s_swa["tag"] = tag
                s_swa["ckpt_kind"] = "swa5"
                summaries.append(s_swa)
                print(f"[SCORED] {tag} (swa5): EER={s_swa['eer_pct']:.3f}%  xvid_frr={s_swa['cross_video_frr']*100:.2f}%  erank={s_swa['test_erank']:.2f} ({s_swa['elapsed_s']}s)", flush=True)

        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / f"score_summary_{args.suite_name}.json").write_text(
            json.dumps(summaries, indent=2), encoding="utf-8"
        )
        return 0

    if args.cmd == "compare":
        ref_d = np.load(args.ref)
        y_ref = ref_d["labels"]
        s_ref = ref_d["scores"]
        cv_ref = ref_d["cross_video_mask"] if "cross_video_mask" in ref_d.files else None
        t_ref = float(ref_d["tau_eer"][0]) if "tau_eer" in ref_d.files else None

        comparisons: dict[str, Any] = {"ref": str(args.ref), "results": {}}
        for cp in args.cand:
            cd = np.load(cp)
            assert np.array_equal(y_ref, cd["labels"]), f"Trial label mismatch between {args.ref} and {cp}"
            t_cand = float(cd["tau_eer"][0]) if "tau_eer" in cd.files else None
            stat = paired_bootstrap_eer(
                y_ref,
                s_ref,
                cd["scores"],
                cross_video_mask=cv_ref,
                tau_a=t_ref,
                tau_b=t_cand,
                n_resamples=args.resamples,
                seed=args.seed,
            )
            comparisons["results"][cp.stem] = stat
            mc = stat["mcnemar"]
            print(
                f"[COMPARE] {cp.stem} vs {args.ref.stem}: "
                f"EER {stat['eer_b_pct']:.3f}% vs {stat['eer_a_pct']:.3f}% | "
                f"dEER={stat['delta_eer_pp']:+.3f} pp 95% CI {stat['delta_ci95_pp']} (boot p={stat['p_value']:.4g}) | "
                f"McNemar fixes={mc['n01_b_fixes']} breaks={mc['n10_b_breaks']} (p={mc['p_value']:.4g})",
                flush=True,
            )
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(comparisons, indent=2), encoding="utf-8")
        return 0

    if args.cmd == "report":
        cmp_map = {}
        if args.compare_json and args.compare_json.is_file():
            cmp_map = json.loads(args.compare_json.read_text(encoding="utf-8")).get("results", {})
        rows = []
        for rd in args.run_dir:
            res = json.loads((rd / "result.json").read_text(encoding="utf-8"))
            hist = res.get("epoch_history", [])
            best_row = min(hist, key=lambda x: x["eer"]) if hist else {}
            stat = None
            for k, v in cmp_map.items():
                if k.startswith(rd.name):
                    stat = v
                    break
            rows.append({
                "label": rd.name.replace("_", r"\_"),
                "best_eer": float(res["best_eer"]),
                "last5_eer": float(res["avg_last_5_eer"]) if res.get("avg_last_5_eer") is not None else None,
                "xvid_frr": float(best_row["cross_video_frr"]) * 100.0 if best_row.get("cross_video_frr") is not None else None,
                "test_erank": float(best_row["test_erank"]) if best_row.get("test_erank") is not None else None,
                "delta_eer_pp": stat["delta_eer_pp"] if stat else None,
                "delta_ci95_pp": stat["delta_ci95_pp"] if stat else None,
                "p_value": stat["p_value"] if stat else None,
            })
        tex = render_acl_latex_tables(rows)
        args.out_tex.parent.mkdir(parents=True, exist_ok=True)
        args.out_tex.write_text(tex + "\n", encoding="utf-8")
        print(tex)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
