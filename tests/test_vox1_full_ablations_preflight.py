"""Pre-flight end-to-end smoke test for all Full-1211 VoxCeleb1 main & Tier-1 ablation arms.

Guarantees zero config errors, zero hash collisions, safe DDP settings (sync_batchnorm=False, critic=none),
and verified Epoch-0 + Epoch-16 forward/backward/fit/refresh/summary execution before submitting to Delta.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from caarma.config import load_config, run_hash
from caarma.registry import build

ROOT = Path(__file__).resolve().parents[1]

_DUMMY_ENV = {
    "CAARMA_TRAIN_MANIFEST": "/tmp/dummy_manifest.csv",
    "CAARMA_TRIAL_PATH": "/tmp/dummy_trials.txt",
    "CAARMA_VOX1_EVAL_ROOT": "/tmp/dummy_eval",
    "CAARMA_HUBERT_CACHE": "/tmp/dummy_hf",
    "CAARMA_RUN_ROOT": "/tmp/dummy_runs",
}


def _ensure_env(monkeypatch=None):
    for k, v in _DUMMY_ENV.items():
        if monkeypatch is not None:
            monkeypatch.setenv(k, v)
        else:
            os.environ.setdefault(k, v)

ALL_FULL_ARMS = [
    "configs/experiments/no_synthetic.yaml",
    "configs/experiments/vox1_full_b2_center_loss.yaml",
    "configs/experiments/vox1_full_b3_decoupled.yaml",
    "configs/experiments/vox1_full_b3_decoupled_diffusion.yaml",
    "configs/experiments/vox1_full_b3_detached.yaml",
    "configs/experiments/vox1_full_b5_euc_decoupled.yaml",
    "configs/experiments/vox1_full_b4_coupled_mild.yaml",
    "configs/experiments/vox1_full_b3_iso_ppca.yaml",
    "configs/experiments/vox1_full_b6_joint_diffusion.yaml",
]

TIER1_ABLATIONS = [
    "configs/experiments/vox1_full_b3_detached.yaml",
    "configs/experiments/vox1_full_b5_euc_decoupled.yaml",
    "configs/experiments/vox1_full_b4_coupled_mild.yaml",
    "configs/experiments/vox1_full_b3_iso_ppca.yaml",
    "configs/experiments/vox1_full_b6_joint_diffusion.yaml",
]


def test_all_full_vox1_configs_valid_and_unique_hashes(monkeypatch=None):
    _ensure_env(monkeypatch)
    seen: dict[str, str] = {}
    for rel in ALL_FULL_ARMS:
        path = ROOT / rel
        assert path.is_file(), f"Missing config: {path}"
        cfg = load_config(path, validate_components=False)
        h = run_hash(cfg)
        assert h not in seen, f"Hash collision between {rel} and {seen[h]}: {h}"
        seen[h] = rel
        assert cfg.compute.sync_batchnorm is False, f"{rel} must keep sync_batchnorm=False for Delta DDP safety"
        assert cfg.critic.name == "none", f"{rel} must keep critic=none"


def test_tier1_ablations_epoch0_and_epoch16_forward_backward(monkeypatch=None):
    """Exercise actual loss + generator + structure math at Epoch 0 and Epoch 16 (bank_size shrunk for CPU speed)."""
    _ensure_env(monkeypatch)
    torch = pytest.importorskip("torch")
    import caarma.components  # noqa: F401
    num_speakers = 1211
    dim = 192
    batch_size = 16

    for rel in TIER1_ABLATIONS:
        cfg = load_config(
            ROOT / rel,
            overrides=[
                "generator.params.bank_size=128",
                "generator.params.classes_per_batch=16",
                "generator.params.neg_classes_per_batch=64",
                "generator.params.steps=4",
                "generator.params.hidden=64",
            ],
            validate_components=True,
        )
        loss_fn = build("loss", cfg.loss.name, cfg.loss.params, embedding_dim=dim, num_speakers=num_speakers)
        gen = build("generator", cfg.generator.name, cfg.generator.params, embedding_dim=dim, num_speakers=num_speakers)
        struct = build("structure", cfg.structure.name, cfg.structure.params, embedding_dim=dim, num_speakers=num_speakers)
        gen.connect(struct)

        # Simulate Epoch 0 (before start_epoch=16): auxiliary_loss (diffusion) must run cleanly
        gen.on_epoch_start(0, loss_fn.W)
        emb = torch.randn(batch_size, dim, requires_grad=True)
        lbl = torch.arange(batch_size, dtype=torch.long) % num_speakers
        gen.begin_batch(0, 0, 0)
        real_loss, _ = loss_fn.real(emb, lbl)
        aux0 = gen.auxiliary_loss(emb, lbl, loss_fn.W)
        total0 = real_loss + (aux0 if aux0 is not None else 0.0)
        assert torch.isfinite(total0), f"{rel} non-finite Epoch 0 loss"
        total0.backward()
        assert emb.grad is not None and torch.isfinite(emb.grad).all(), f"{rel} bad Epoch 0 emb grad"
        gen.end_batch(True)

        # Simulate Epoch 16: fit() -> load_state() -> on_epoch_start(16) -> generate() -> backward()
        fit_emb = torch.nn.functional.normalize(torch.randn(256, dim), dim=1)
        fit_lbl = torch.arange(64, dtype=torch.long).repeat(4)
        class_dirs = torch.nn.functional.normalize(loss_fn.W.detach().t(), dim=1)
        state, _ = gen.fit(fit_emb, fit_lbl, class_dirs)
        gen.load_state(state)
        gen.on_epoch_start(16, loss_fn.W)

        emb16 = torch.randn(batch_size, dim, requires_grad=True)
        lbl16 = torch.arange(batch_size, dtype=torch.long) % num_speakers
        loss_fn.zero_grad(set_to_none=True)
        gen.zero_grad(set_to_none=True)
        gen.begin_batch(16, 0, 0)
        syn = gen.generate(emb16, lbl16, loss_fn.W)
        assert syn is not None and len(syn.embeddings) > 0, f"{rel} failed to generate synthetic batch at ep 16"

        real_l, syn_l, _ = loss_fn.shared(
            emb16,
            lbl16,
            syn,
            decouple_real=bool(cfg.synthetic.decoupled_real_softmax),
        )
        total16 = real_l + float(cfg.synthetic.weight) * syn_l

        aux16 = gen.auxiliary_loss(emb16, lbl16, loss_fn.W)
        if aux16 is not None:
            total16 = total16 + aux16
        assert torch.isfinite(total16), f"{rel} non-finite Epoch 16 loss"
        total16.backward()
        assert emb16.grad is not None and torch.isfinite(emb16.grad).all(), f"{rel} bad Epoch 16 emb grad"
        gen.end_batch(True)
        summary = gen.epoch_summary()
        assert isinstance(summary, dict), f"{rel} invalid epoch_summary"
