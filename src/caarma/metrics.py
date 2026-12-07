"""Verification metrics, same formulas as the 3.11 trainer (EER by brentq on the ROC, minDCF with c_miss = c_fa = 1).

Also provides global-threshold FRR breakdowns (cross-video, same-video, short < 4s utterances) that
strictly lock every subset to the single full-set EER threshold tau_EER (never recomputing per-subset
thresholds).
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np


def eer(labels: Sequence[int] | np.ndarray, scores: Sequence[float] | np.ndarray) -> float:
    from scipy.interpolate import interp1d
    from scipy.optimize import brentq
    from sklearn.metrics import roc_curve

    fpr, tpr, _ = roc_curve(labels, scores, pos_label=1)
    return float(brentq(lambda x: 1.0 - x - interp1d(fpr, tpr)(x), 0.0, 1.0))


def eer_with_threshold(
    labels: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
) -> tuple[float, float]:
    """Return ``(eer, tau_eer)`` where ``tau_eer`` is the global decision threshold at EER."""
    from scipy.interpolate import interp1d
    from scipy.optimize import brentq
    from sklearn.metrics import roc_curve

    fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)
    eer_val = float(brentq(lambda x: 1.0 - x - interp1d(fpr, tpr)(x), 0.0, 1.0))
    # Finite threshold interpolation at FPR == eer_val
    finite = np.isfinite(thresholds)
    if finite.sum() >= 2:
        tau = float(interp1d(fpr[finite], thresholds[finite], fill_value="extrapolate")(eer_val))
    elif finite.any():
        tau = float(thresholds[finite][0])
    else:
        idx = int(np.argmin(np.abs(fpr - (1.0 - tpr))))
        tau = float(thresholds[idx])
    return eer_val, tau


def min_dcf(
    labels: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    p_target: float = 0.01,
    c_miss: float = 1.0,
    c_fa: float = 1.0,
) -> float:
    from sklearn.metrics import roc_curve

    fpr, tpr, _ = roc_curve(np.asarray(labels), np.asarray(scores), pos_label=1)
    c_det = c_miss * (1.0 - tpr) * p_target + c_fa * fpr * (1 - p_target)
    return float(c_det.min() / min(c_miss * p_target, c_fa * (1 - p_target)))


def _video_key(rel_path: str) -> tuple[str, str]:
    """Extract (speaker_id, video_id) from a VoxCeleb-style path ``id10270/video/00001.wav``."""
    parts = Path(str(rel_path).replace("\\", "/")).parts
    if len(parts) >= 3:
        return (parts[-3], parts[-2])
    if len(parts) == 2:
        return ("", parts[0])
    return ("", "")


def breakdown_frr_at_threshold(
    trials: Sequence[Sequence[Any]] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    threshold: float,
    *,
    eval_root: str = "",
    durations_sec: Mapping[str, float] | None = None,
    short_threshold_sec: float = 4.0,
) -> dict[str, Any]:
    """Compute target False Reject Rate (FRR) subsets strictly at one frozen global threshold ``tau_EER``.

    Never recomputes per-subset thresholds. A target trial (label == 1) is a miss iff ``score < threshold``.
    """
    scores_arr = np.asarray(scores, dtype=np.float64)
    if len(trials) != len(scores_arr):
        raise ValueError(f"trials length ({len(trials)}) != scores length ({len(scores_arr)})")

    total_pos = total_miss = 0
    cross_pos = cross_miss = 0
    same_pos = same_miss = 0
    short_pos = short_miss = 0

    for item, score in zip(trials, scores_arr, strict=True):
        if int(item[0]) != 1:
            continue
        p1, p2 = str(item[1]), str(item[2])
        miss = int(float(score) < float(threshold))
        total_pos += 1
        total_miss += miss

        if _video_key(p1) == _video_key(p2):
            same_pos += 1
            same_miss += miss
        else:
            cross_pos += 1
            cross_miss += miss

        if durations_sec is not None:
            k1 = os.path.normpath(os.path.join(eval_root, p1.lstrip("/\\"))) if eval_root else p1
            k2 = os.path.normpath(os.path.join(eval_root, p2.lstrip("/\\"))) if eval_root else p2
            d1 = durations_sec.get(k1, durations_sec.get(p1))
            d2 = durations_sec.get(k2, durations_sec.get(p2))
            if d1 is not None and d2 is not None and min(float(d1), float(d2)) < float(short_threshold_sec):
                short_pos += 1
                short_miss += miss

    def _rate(miss: int, count: int) -> float | None:
        return None if count == 0 else float(miss / count)

    return {
        "threshold": float(threshold),
        "overall_frr": _rate(total_miss, total_pos),
        "overall_target_count": int(total_pos),
        "cross_video_frr": _rate(cross_miss, cross_pos),
        "cross_video_count": int(cross_pos),
        "same_video_frr": _rate(same_miss, same_pos),
        "same_video_count": int(same_pos),
        "short_lt4s_frr": _rate(short_miss, short_pos),
        "short_lt4s_count": int(short_pos),
    }


def effective_rank(vectors: np.ndarray) -> float:
    """Effective rank exp(-sum p_i log p_i) of centered evaluation embeddings."""
    arr = np.asarray(vectors, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2:
        return 0.0
    centered = arr - arr.mean(axis=0, keepdims=True)
    s = np.linalg.svd(centered, full_matrices=False, compute_uv=False)
    eig = np.maximum(s * s, 0.0)
    eig = eig[eig > 1e-12]
    if eig.size == 0:
        return 0.0
    p = eig / eig.sum()
    return float(np.exp(-np.sum(p * np.log(p))))


def score_tail_stats(
    labels: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
) -> dict[str, float | None]:
    """Target (mean / p05) and impostor (mean / p95) cosine score distribution diagnostics."""
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    return {
        "test_target_cos_mean": None if pos.size == 0 else float(np.mean(pos)),
        "test_target_cos_p05": None if pos.size == 0 else float(np.percentile(pos, 5.0)),
        "test_impostor_cos_mean": None if neg.size == 0 else float(np.mean(neg)),
        "test_impostor_cos_p95": None if neg.size == 0 else float(np.percentile(neg, 95.0)),
    }
