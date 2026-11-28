"""Verification metrics, same formulas as the 3.11 trainer (EER by brentq on the ROC, minDCF with c_miss = c_fa = 1)."""

from __future__ import annotations

import numpy as np
from scipy.interpolate import interp1d
from scipy.optimize import brentq
from sklearn.metrics import roc_curve


def eer(labels, scores) -> float:
    fpr, tpr, _ = roc_curve(labels, scores, pos_label=1)
    return float(brentq(lambda x: 1.0 - x - interp1d(fpr, tpr)(x), 0.0, 1.0))


def min_dcf(labels, scores, p_target: float = 0.01, c_miss: float = 1.0, c_fa: float = 1.0) -> float:
    fpr, tpr, _ = roc_curve(np.asarray(labels), np.asarray(scores), pos_label=1)
    c_det = c_miss * (1.0 - tpr) * p_target + c_fa * fpr * (1 - p_target)
    return float(c_det.min() / min(c_miss * p_target, c_fa * (1 - p_target)))
