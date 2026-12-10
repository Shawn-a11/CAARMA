"""Unit tests for tools/eval_acl_suite.py (Paired Bootstrap, McNemar, Vox2-92 zero-overlap guard, LaTeX tables)."""

from __future__ import annotations

import numpy as np

from tools.eval_acl_suite import (
    _fast_eer_percent,
    filter_unseen_vox2_trials,
    mcnemar_test,
    paired_bootstrap_eer,
    render_acl_latex_tables,
)


def test_fast_eer_matches_exact_eer():
    import pytest

    pytest.importorskip("scipy")
    pytest.importorskip("sklearn")
    from caarma.metrics import eer_with_threshold

    rng = np.random.default_rng(7)
    y = np.concatenate([np.ones(500, dtype=np.int64), np.zeros(500, dtype=np.int64)])
    s = np.concatenate([rng.normal(0.55, 0.18, size=500), rng.normal(0.0, 0.18, size=500)])
    exact, _ = eer_with_threshold(y, s)
    fast = _fast_eer_percent(y, s)
    assert abs(fast - exact * 100.0) < 0.15


def test_paired_bootstrap_and_mcnemar_detect_real_improvement():
    rng = np.random.default_rng(42)
    n = 1000
    y = np.concatenate([np.ones(n, dtype=np.int64), np.zeros(n, dtype=np.int64)])
    # Model A weaker, Model B clearly stronger on identical trials
    sa = np.concatenate([rng.normal(0.45, 0.22, size=n), rng.normal(0.0, 0.22, size=n)])
    sb = sa + np.where(y == 1, 0.12, -0.05)
    cv = (y == 1)

    stat = paired_bootstrap_eer(y, sa, sb, cross_video_mask=cv, n_resamples=500, seed=42)
    assert stat["delta_eer_pp"] < -1.0
    assert stat["delta_ci95_pp"][1] < 0.0
    assert stat["p_value"] < 0.01
    assert stat["mcnemar"]["n01_b_fixes"] > stat["mcnemar"]["n10_b_breaks"]
    assert stat["mcnemar"]["p_value"] < 0.01

    # Identical models must yield zero delta and p=1.0
    same = paired_bootstrap_eer(y, sa, sa, n_resamples=200, seed=42)
    assert same["delta_eer_pp"] == 0.0
    assert same["mcnemar"]["p_value"] == 1.0


def test_mcnemar_exact_values():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    sa = np.array([0.1, 0.1, 0.8, 0.8, 0.9, 0.1, 0.1, 0.1])  # 3 errors (idx 0,1,4)
    sb = np.array([0.8, 0.8, 0.8, 0.8, 0.1, 0.1, 0.1, 0.1])  # 0 errors
    res = mcnemar_test(y, sa, 0.5, sb, 0.5)
    assert res["n01_b_fixes"] == 3
    assert res["n10_b_breaks"] == 0
    assert res["net_fixes"] == 3


def test_vox2_92_zero_overlap_guard():
    vox1_train = {f"id{i:05d}" for i in range(10001, 10027)}  # 26 overlapping speakers
    trials = [
        (1, "id10005/v1/01.wav", "id10005/v2/02.wav"),  # overlap -> drop
        (0, "id10005/v1/01.wav", "id99001/v1/01.wav"),  # overlap -> drop
        (1, "id99001/v1/01.wav", "id99001/v2/02.wav"),  # unseen -> keep
        (0, "id99001/v1/01.wav", "id99002/v1/01.wav"),  # unseen -> keep
    ]
    kept, meta = filter_unseen_vox2_trials(trials, vox1_train)
    assert len(kept) == 2
    assert meta["dropped_overlap_trials"] == 2
    assert meta["kept_unseen_speakers"] == 2
    assert meta["dropped_overlap_speakers"] == ["id10005"]


def test_render_acl_latex_tables():
    tex = render_acl_latex_tables([
        {
            "label": "B0 Pure MFA",
            "best_eer": 3.111,
            "last5_eer": 3.375,
            "xvid_frr": 3.43,
            "test_erank": 76.91,
            "delta_eer_pp": None,
            "delta_ci95_pp": None,
            "p_value": None,
        },
        {
            "label": "B3\\_decoupled",
            "best_eer": 2.910,
            "last5_eer": 3.050,
            "xvid_frr": 3.12,
            "test_erank": 78.20,
            "delta_eer_pp": -0.201,
            "delta_ci95_pp": [-0.34, -0.06],
            "p_value": 0.0021,
        },
    ])
    assert r"\toprule" in tex
    assert "3.111" in tex
    assert "-0.201 [-0.34, -0.06]" in tex
