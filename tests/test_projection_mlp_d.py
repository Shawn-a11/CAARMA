"""Regression & proof-of-learning tests for Fixed Projection-MLP-D + CRP-SLERP (3.028 recipe)."""

from __future__ import annotations

from pathlib import Path

import pytest

from caarma.config import load_config, run_hash

ROOT = Path(__file__).resolve().parents[1]
CFG_PATH = ROOT / "configs/experiments/vox1_full_crp_slerp_proj_mlp_d.yaml"

_DUMMY_ENV = {
    "CAARMA_TRAIN_MANIFEST": "/tmp/a",
    "CAARMA_TRIAL_PATH": "/tmp/b",
    "CAARMA_VOX1_EVAL_ROOT": "/tmp/c",
    "CAARMA_HUBERT_CACHE": "/tmp/d",
    "CAARMA_RUN_ROOT": "/tmp/e",
}


def test_crp_slerp_proj_mlp_d_config_loads_and_preserves_crp_hash(monkeypatch):
    for k, v in _DUMMY_ENV.items():
        monkeypatch.setenv(k, v)
    cfg = load_config(CFG_PATH, validate_components=False)
    assert cfg.generator.name == "crp"
    assert cfg.generator.params["interpolation"] == "slerp"
    assert cfg.generator.params["refresh_in_g_step"] is True
    assert cfg.critic.name == "projection_mlp_d"
    assert cfg.compute.sync_batchnorm is False
    crp_cfg = load_config(ROOT / "configs/experiments/crp.yaml", validate_components=False)
    assert run_hash(cfg) != run_hash(crp_cfg)


def test_projection_mlp_d_actually_learns_unlike_dead_2ln2_baseline():
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    import caarma.components  # noqa: F401
    from caarma.registry import build

    torch.manual_seed(42)
    dim, n_spk = 192, 64
    W = F.normalize(torch.randn(n_spk, dim), dim=1)

    # Real embeddings sit at cos ~0.70 around their prototype; SLERP fakes sit between two speakers
    critic = build("critic", "projection_mlp_d", {"hidden": 128, "lr": 2e-3}, embedding_dim=dim)
    opt = critic.optimizer(weight_decay=1e-7)

    losses = []
    for _ in range(80):
        idx_a = torch.randint(0, n_spk, (64,))
        idx_b = (idx_a + torch.randint(1, n_spk, (64,))) % n_spk
        real_e = F.normalize(W[idx_a] + 0.45 * torch.randn(64, dim), dim=1)
        fake_e = F.normalize(0.5 * W[idx_a] + 0.5 * W[idx_b] + 0.25 * torch.randn(64, dim), dim=1)
        real_q = W[idx_a]
        fake_q = F.normalize(W[idx_a] + W[idx_b], dim=1)

        opt.zero_grad(set_to_none=True)
        critic.set_conditions(real_q, fake_q)
        loss = critic.d_loss(real_e, fake_e)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    stats = critic.stats()
    assert stats is not None
    assert losses[-1] < 0.45, f"Fixed Projection-MLP-D failed to learn: final d_loss={losses[-1]:.4f}"
    assert stats["real_correct"] > 0.75 and stats["fake_correct"] > 0.75, f"Low D accuracy: {stats}"
    assert stats["logit_gap"] > 1.5, f"Collapsed logit gap: {stats}"


def test_crp_slerp_proj_mlp_d_d_and_g_gradient_flow(monkeypatch):
    for k, v in _DUMMY_ENV.items():
        monkeypatch.setenv(k, v)
    torch = pytest.importorskip("torch")
    import caarma.components  # noqa: F401
    from caarma.registry import build

    cfg = load_config(CFG_PATH, validate_components=True)
    dim, n_spk = 192, 32
    loss_fn = build("loss", cfg.loss.name, cfg.loss.params, embedding_dim=dim, num_speakers=n_spk)
    gen = build("generator", cfg.generator.name, cfg.generator.params, embedding_dim=dim, num_speakers=n_spk)
    critic = build("critic", cfg.critic.name, cfg.critic.params, embedding_dim=dim)
    opt_d = critic.optimizer(weight_decay=1e-7)

    # Run 2 epochs (ep 0 bootstrap + ep 1 fresh_both CRP SLERP)
    for ep in (0, 1):
        gen.on_epoch_start(ep, loss_fn.W)
        for step in range(3):
            paths = [f"spk{i % n_spk}/v{ep}_{step}_{i}.wav" for i in range(16)]
            lbl = torch.tensor([i % n_spk for i in range(16)], dtype=torch.long)
            gen.begin_batch(ep, step, 0, batch={"path": paths})
            # D step
            with torch.no_grad():
                emb_d = torch.randn(16, dim)
                syn_d = gen.generate(emb_d, lbl, loss_fn.W)
            assert syn_d is not None
            opt_d.zero_grad(set_to_none=True)
            critic.set_conditions(loss_fn.W[:, lbl].detach().t(), syn_d.class_weights[:, syn_d.labels].detach().t())
            d_loss = critic.d_loss(emb_d, syn_d.embeddings)
            assert torch.isfinite(d_loss)
            d_loss.backward()
            opt_d.step()

            # G step with live encoder grad
            emb_g = torch.randn(16, dim, requires_grad=True)
            syn_g = gen.generate(emb_g, lbl, loss_fn.W)
            assert syn_g is not None
            real_l, _ = loss_fn.real(emb_g, lbl)
            syn_l, _ = loss_fn.synthetic(syn_g)
            critic.set_conditions(loss_fn.W[:, lbl].detach().t(), syn_g.class_weights[:, syn_g.labels].detach().t())
            g_loss = critic.g_loss(emb_g, syn_g.embeddings)
            total = real_l + (1.0 / n_spk) * syn_l + 0.05 * g_loss
            assert torch.isfinite(total)
            total.backward()
            assert emb_g.grad is not None and torch.isfinite(emb_g.grad).all()
            gen.end_batch(True)
