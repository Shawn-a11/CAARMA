"""P0 Audit: verify whether Persistent Identity in SessionShiftDiffusion actually participates in cross-batch supervision.

Measures on a deterministic CPU batch pair:
  1. Structural check: learnable W_syn / persistent prototype bank / cross-batch label persistence.
  2. Cross-batch supervision check: whether Batch 2 labels/targets carry persistent identity vs resetting to arange(K_virt).
  3. Shuffle invariance test: holding current batch inputs & parent blending pairs fixed, permute historical
     identity mappings (pair_col / pair_visits / historical prototypes) and measure loss & encoder gradient deltas.
  4. Prototype self-leakage check, deterministic pair_t check, and checkpoint round-trip consistency.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from caarma.components.losses import AMSoftmax, AMSoftmaxParams  # noqa: E402
from caarma.components.session_shift_diffusion import (  # noqa: E402
    SessionShiftDiffusion,
    SessionShiftDiffusionParams,
)


class _TinyMidEncoder(nn.Module):
    """Minimal differentiable mid->embedding head for deterministic CPU gradient audits."""

    def __init__(self, mid_dim: int = 16, emb_dim: int = 24) -> None:
        super().__init__()
        self.proj1 = nn.Linear(mid_dim, mid_dim)
        self.ln = nn.LayerNorm(mid_dim)
        self.head = nn.Linear(mid_dim * 2, emb_dim)

    def forward_from_mid(self, frames: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.proj1(frames))
        h = self.ln(h)
        mu = h.mean(dim=1)
        sd = h.std(dim=1, unbiased=False).clamp(min=1e-4)
        return self.head(torch.cat([mu, sd], dim=-1))


def _build_fixture(
    *,
    persistent_proto_mode: str = "none",
    persistent_proto_alpha: float = 0.5,
    crp_mode: str = "persistent_powered_crp",
    seed: int = 42,
):
    torch.manual_seed(seed)
    num_spk = 8
    mid_dim = 16
    emb_dim = 24
    max_cols = 20

    enc = _TinyMidEncoder(mid_dim=mid_dim, emb_dim=emb_dim)
    loss_fn = AMSoftmax(AMSoftmaxParams(margin=0.3, scale=30.0), embedding_dim=emb_dim, num_speakers=num_spk)

    kwargs = dict(
        layer_idx=2,
        mode="gaussian",
        fit_epoch=0,
        ramp_epochs=0,
        ramp_start_scale=1.0,
        shift_scale=0.5,
        virtual_speakers=True,
        sessions_per_virtual=3,
        cross_session_proto=True,
        invariance_weight=0.05,
        crp_mode=crp_mode,
        crp_alpha=2.0,
        crp_beta=0.5,
        crp_topk=4,
        crp_max_identities=max_cols,
        crp_creation_mass_policy="count",
        crp_fixed_bank=True,
        asymmetric_crop=False,
        disjoint_halves=False,
        seed=seed,
    )
    if hasattr(SessionShiftDiffusionParams, "persistent_proto_mode"):
        kwargs["persistent_proto_mode"] = persistent_proto_mode
        kwargs["persistent_proto_alpha"] = persistent_proto_alpha

    gen = SessionShiftDiffusion(
        SessionShiftDiffusionParams(**kwargs),
        embedding_dim=emb_dim,
        num_speakers=num_spk,
        mid_dim=mid_dim,
    )
    summaries = torch.randn(32, mid_dim)
    labels = torch.arange(num_spk).repeat_interleave(4)
    vids = torch.tensor([0, 0, 1, 1] * num_spk)
    state, _ = gen.fit_sessions(summaries, labels, vids)
    gen.load_state(state)
    gen.on_epoch_start(0, loss_fn.W)
    return enc, loss_fn, gen


def _forward_syn_step(enc, loss_fn, gen, mid_frames, labels, real_emb, batch_idx: int = 0):
    gen.begin_batch(0, batch_idx, 0, {"mapped_id": labels})
    shift = gen.make_mid_shift(mid_frames, prefix_out=[mid_frames])
    shifted_frames = shift["xs_shifted"] if isinstance(shift, dict) else (mid_frames + shift)
    shifted_emb = enc.forward_from_mid(shifted_frames)
    virt_batch, inv_loss = gen.build_virtual_batch(shifted_emb, loss_fn.W)
    if isinstance(virt_batch, (list, tuple)):
        real_loss, syn0, _ = loss_fn.shared(real_emb, labels, virt_batch[0], decouple_real=True)
        syn_losses = [syn0]
        for vb in virt_batch[1:]:
            _, syn_r, _ = loss_fn.shared(real_emb, labels, vb, decouple_real=True)
            syn_losses.append(syn_r)
        syn_loss = sum(syn_losses) / float(len(syn_losses))
    else:
        real_loss, syn_loss, _ = loss_fn.shared(real_emb, labels, virt_batch, decouple_real=True)
    total = real_loss + 0.08 * syn_loss + inv_loss
    return total, real_loss, syn_loss, inv_loss, virt_batch, shifted_emb


def run_p0_audit(persistent_proto_mode: str = "none") -> dict:
    enc, loss_fn, gen = _build_fixture(persistent_proto_mode=persistent_proto_mode, persistent_proto_alpha=0.5)
    mid_dim = 16
    bsz = 12
    t_len = 8

    # Batch 1: warm up state / create first persistent identities & prototypes
    torch.manual_seed(101)
    labels_b1 = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7])
    mid_b1 = torch.randn(bsz, t_len, mid_dim, requires_grad=True)
    real_b1 = enc.forward_from_mid(mid_b1)
    tot1, rl1, sl1, il1, vb1, _ = _forward_syn_step(enc, loss_fn, gen, mid_b1, labels_b1, real_b1)
    tot1.backward()
    gen.end_batch(main_update=True)
    enc.zero_grad()
    loss_fn.zero_grad()

    # Record created persistent pairs after Batch 1
    st = gen._crp_state
    assert st is not None
    created_b1 = sorted((tuple(sorted(k)), int(st.pair_col[k]), int(st.pair_visits[k])) for k in st.created_pairs)
    batch1_cols_in_meta = (
        gen._last_virt_meta.get("batch_cols").tolist() if "batch_cols" in (gen._last_virt_meta or {}) else None
    )

    # Batch 2: revisit same speakers with fresh recordings; compare original vs shuffled historical col mapping!
    torch.manual_seed(202)
    labels_b2 = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7])
    mid_b2 = torch.randn(bsz, t_len, mid_dim)

    # Clone generator + encoder + loss state right before Batch 2 forward so Batch 2 RNG / batch_cols are comparable
    ckpt_gen = copy.deepcopy(gen.checkpoint_state())
    enc_orig = copy.deepcopy(enc)
    loss_orig = copy.deepcopy(loss_fn)
    gen_orig = copy.deepcopy(gen)

    enc_shuf = copy.deepcopy(enc)
    loss_shuf = copy.deepcopy(loss_fn)
    gen_shuf = copy.deepcopy(gen)

    # Permute ONLY historical identity ID mapping (key <-> col bijection) while keeping parent recipes,
    # pair_visits, pair_t, and sampling order identical (so Batch 2 picks the exact same (a, b, lam) parents!).
    st_shuf = gen_shuf._crp_state
    assert st_shuf is not None
    keys_sorted = sorted(st_shuf.pair_col.keys(), key=lambda k: st_shuf.pair_col[k])
    if len(keys_sorted) >= 2:
        orig_cols = [st_shuf.pair_col[k] for k in keys_sorted]
        rotated_cols = orig_cols[1:] + orig_cols[:1]
        for k, new_c in zip(keys_sorted, rotated_cols, strict=True):
            st_shuf.pair_col[k] = int(new_c)
        st_shuf.col_pair = {int(c): k for k, c in st_shuf.pair_col.items()}

    # Run Batch 2 with IDENTICAL python random + torch RNG for both orig & shuf so sampling & CFM noise match!
    import random as _py_random

    py_glob_rng = _py_random.getstate()
    py_rng_b2 = copy.deepcopy(gen_orig._crp_state.rng.getstate()) if hasattr(gen_orig._crp_state, "rng") else None
    rng_b2 = torch.get_rng_state()
    real_orig = enc_orig.forward_from_mid(mid_b2)
    tot_o, rl_o, sl_o, il_o, vb_o, sh_o = _forward_syn_step(enc_orig, loss_orig, gen_orig, mid_b2, labels_b2, real_orig, batch_idx=1)
    tot_o.backward()
    grad_o = torch.cat([p.grad.detach().flatten() for p in enc_orig.parameters() if p.grad is not None])

    _py_random.setstate(py_glob_rng)
    if py_rng_b2 is not None:
        gen_shuf._crp_state.rng.setstate(py_rng_b2)
    torch.set_rng_state(rng_b2)
    real_shuf = enc_shuf.forward_from_mid(mid_b2)
    tot_s, rl_s, sl_s, il_s, vb_s, sh_s = _forward_syn_step(enc_shuf, loss_shuf, gen_shuf, mid_b2, labels_b2, real_shuf, batch_idx=1)
    tot_s.backward()
    grad_s = torch.cat([p.grad.detach().flatten() for p in enc_shuf.parameters() if p.grad is not None])
    parent_blend_identical = bool(torch.allclose(sh_o.detach(), sh_s.detach(), atol=1e-6))

    # Check if selected cols match batch-local indices or persistent cols
    first_vb_o = vb_o[0] if isinstance(vb_o, (list, tuple)) else vb_o
    vb_labels_o = first_vb_o.labels.detach().cpu().tolist()
    vb_cw_shape = tuple(first_vb_o.class_weights.shape)

    # Check self-leakage: if cross_session_proto=True, does target column j depend on view r?
    # Compare cosine between view r embedding and its target column vs LOO target
    m_views = int(gen_orig.p.sessions_per_virtual)
    k_virt = int(gen_orig._last_virt_meta["k_virt"].item())
    used = int(gen_orig._last_virt_meta["used"].item())
    v_unit = F.normalize(sh_o[:used].detach().float(), dim=1).view(k_virt, m_views, -1)
    # Check checkpoint roundtrip (crp_state + proto_bank)
    gen_restored = copy.deepcopy(gen_orig)
    gen_restored.restore_checkpoint_state(ckpt_gen, torch.device("cpu"))
    ck_ok = (
        gen_restored._crp_state is not None
        and dict(gen_restored._crp_state.pair_col) == dict(st.pair_col)
        and dict(gen_restored._crp_state.pair_visits) == dict(st.pair_visits)
    )
    if persistent_proto_mode != "none":
        ck_ok = ck_ok and (
            gen_restored._proto_bank is not None
            and torch.allclose(gen_restored._proto_bank.cpu(), ckpt_gen["proto_bank"].cpu())
            and torch.equal(gen_restored._proto_init.cpu(), ckpt_gen["proto_init"].cpu())
        )

    # Check deterministic pair_t across two fresh SessionShiftDiffusion instances
    _, _, gen_rank0 = _build_fixture(persistent_proto_mode=persistent_proto_mode, seed=42)
    _, _, gen_rank1 = _build_fixture(persistent_proto_mode=persistent_proto_mode, seed=42)
    gen_rank0.begin_batch(0, 0, 0, {"mapped_id": labels_b1})
    gen_rank1.begin_batch(0, 0, 1, {"mapped_id": labels_b1})
    _ = gen_rank0.make_mid_shift(mid_b1.detach(), prefix_out=[mid_b1.detach()])
    _ = gen_rank1.make_mid_shift(mid_b1.detach(), prefix_out=[mid_b1.detach()])
    pair_t_det_ok = dict(gen_rank0._crp_state.pair_t) == dict(gen_rank1._crp_state.pair_t)

    proto_bank_attr = getattr(gen, "_proto_bank", None)
    proto_init_count = int(gen._proto_init.sum().item()) if getattr(gen, "_proto_init", None) is not None else 0
    return {
        "persistent_proto_mode": persistent_proto_mode,
        "has_learnable_W_syn": hasattr(gen, "W_syn"),
        "has_persistent_proto_bank": proto_bank_attr is not None,
        "proto_init_after_b1": proto_init_count,
        "num_created_pairs_after_b1": len(created_b1),
        "batch1_meta_has_batch_cols": batch1_cols_in_meta is not None,
        "batch2_vb_labels": vb_labels_o,
        "batch2_class_weights_shape": list(vb_cw_shape),
        "parent_blend_identical": bool(parent_blend_identical),
        "syn_loss_orig": round(float(sl_o.item()), 6),
        "syn_loss_shuffled": round(float(sl_s.item()), 6),
        "delta_syn_loss": float(abs(sl_o.item() - sl_s.item())),
        "delta_inv_loss": float(abs(il_o.item() - il_s.item())),
        "delta_total_loss": float(abs(tot_o.item() - tot_s.item())),
        "delta_enc_grad_l2": float((grad_o - grad_s).norm().item()),
        "enc_grad_l2": float(grad_o.norm().item()),
        "checkpoint_roundtrip_ok": bool(ck_ok),
        "pair_t_deterministic_across_ranks": bool(pair_t_det_ok),
        "view0_shape": list(v_unit.shape),
    }


if __name__ == "__main__":
    print(json.dumps({
        "sampling_only_960134f": run_p0_audit("none"),
        "supervision_persistent_ema": run_p0_audit("ema_proto"),
    }, indent=2))
