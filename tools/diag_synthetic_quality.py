"""P3 Frozen Model Diagnostic: 400 virtual identities x 8 recordings quality & leakage suite.

Evaluates a frozen CAARMA / MFA-Conformer checkpoint on 400 virtual identities x 8 recordings:
  - genuine / impostor cosine
  - parent leakage (cosine to parents vs non-parents, 1-NN parent rate)
  - shared-parent confusion (shared-parent vs disjoint-parent impostor cosine & FAR@EER)
  - synthetic verification EER & minDCF(1e-2)
  - within / between-speaker variance
  - effective speaker count (embedding effective rank + CRP exposure perplexity)
  - singleton count, Gini coefficient, and identity occupancy (from checkpoint crp_state)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from caarma.metrics import eer_with_threshold, effective_rank, min_dcf  # noqa: E402


def _gini(values: list[int] | np.ndarray) -> float:
    arr = np.sort(np.asarray(values, dtype=np.float64))
    n = int(arr.size)
    tot = float(arr.sum())
    if n <= 1 or tot <= 0.0:
        return 0.0
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float(((2.0 * idx - n - 1.0) * arr).sum() / (float(n) * tot))


def _exposure_metrics(visits: list[int], allocated: int, created: int) -> dict[str, float]:
    pos = sorted(int(v) for v in visits if int(v) > 0)
    total = float(sum(pos))
    n_pos = len(pos)
    if n_pos > 1 and total > 0.0:
        probs = np.asarray(pos, dtype=np.float64) / total
        ent = float(-(probs * np.log(probs + 1e-12)).sum())
        eff_spk = float(math.exp(ent))
    elif n_pos == 1 and total > 0.0:
        eff_spk = 1.0
    else:
        eff_spk = 0.0
    singletons = int(sum(1 for v in visits if int(v) == 1))
    zeros = int(sum(1 for v in visits if int(v) == 0))
    return {
        "crp_num_allocated": float(allocated),
        "crp_num_created": float(created),
        "crp_occupancy": float(created) / float(max(1, allocated)),
        "crp_singleton_count": float(singletons),
        "crp_zero_visit_count": float(zeros),
        "crp_exposure_gini": float(_gini(pos)) if n_pos > 0 else 0.0,
        "crp_effective_speaker_count": float(eff_spk),
    }


def evaluate_synthetic_quality_from_embeddings(
    syn_embs: torch.Tensor,
    pairs: list[tuple[int, int, float]],
    real_protos: torch.Tensor,
    *,
    crp_stats: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Compute exact P3 diagnostic metrics from (K, M, D) synthetic embeddings & real prototypes."""
    if syn_embs.ndim != 3:
        raise ValueError(f"Expected (K, M, D) syn_embs, got {tuple(syn_embs.shape)}")
    k_virt, m_views, dim = int(syn_embs.shape[0]), int(syn_embs.shape[1]), int(syn_embs.shape[2])
    if len(pairs) != k_virt:
        raise ValueError(f"pairs length {len(pairs)} != K={k_virt}")
    if m_views < 2:
        raise ValueError("Need at least M >= 2 recordings per virtual identity")

    embs = F.normalize(syn_embs.detach().float().cpu(), dim=-1)  # (K, M, D)
    protos_real = F.normalize(real_protos.detach().float().cpu(), dim=-1)  # (R, D)
    flat = embs.reshape(k_virt * m_views, dim)  # (N, D)
    n_tot = k_virt * m_views

    # Exact pairwise cosine matrix (N, N)
    sim = (flat @ flat.t()).numpy()
    spk_ids = np.repeat(np.arange(k_virt, dtype=np.int64), m_views)

    tri_i, tri_j = np.triu_indices(n_tot, k=1)
    pair_scores = sim[tri_i, tri_j]
    pair_same = spk_ids[tri_i] == spk_ids[tri_j]

    gen_scores = pair_scores[pair_same]
    imp_scores = pair_scores[~pair_same]

    eer_pct, tau_eer = eer_with_threshold(pair_same.astype(np.int32).tolist(), pair_scores.tolist())
    dcf2 = min_dcf(pair_same.astype(np.int32).tolist(), pair_scores.tolist(), p_target=0.01)

    # Partition impostor pairs by shared-parent vs disjoint-parent virtual pairs
    pa = np.asarray([int(p[0]) for p in pairs], dtype=np.int64)
    pb = np.asarray([int(p[1]) for p in pairs], dtype=np.int64)
    k_mat_a1 = pa[spk_ids[tri_i[~pair_same]]]
    k_mat_b1 = pb[spk_ids[tri_i[~pair_same]]]
    k_mat_a2 = pa[spk_ids[tri_j[~pair_same]]]
    k_mat_b2 = pb[spk_ids[tri_j[~pair_same]]]
    shared_mask = (
        (k_mat_a1 == k_mat_a2)
        | (k_mat_a1 == k_mat_b2)
        | (k_mat_b1 == k_mat_a2)
        | (k_mat_b1 == k_mat_b2)
    )
    shared_imp = imp_scores[shared_mask]
    disjoint_imp = imp_scores[~shared_mask]

    # Parent leakage metrics
    real_sim = (flat @ protos_real.t()).numpy()  # (N, R)
    idx_n = np.arange(n_tot, dtype=np.int64)
    utt_pa = pa[spk_ids]
    utt_pb = pb[spk_ids]
    cos_a = real_sim[idx_n, utt_pa]
    cos_b = real_sim[idx_n, utt_pb]
    parent_max = np.maximum(cos_a, cos_b)
    parent_mean = 0.5 * (cos_a + cos_b)

    real_sim_masked = real_sim.copy()
    real_sim_masked[idx_n, utt_pa] = -2.0
    real_sim_masked[idx_n, utt_pb] = -2.0
    non_parent_max = real_sim_masked.max(axis=1)
    nn_real = real_sim.argmax(axis=1)
    parent_1nn_rate = float(((nn_real == utt_pa) | (nn_real == utt_pb)).mean())

    lam_arr = np.asarray([float(p[2]) for p in pairs], dtype=np.float32)[:, None]
    blend_proto = F.normalize(
        torch.from_numpy(lam_arr) * protos_real[pa] + torch.from_numpy(1.0 - lam_arr) * protos_real[pb],
        dim=-1,
    )
    centroids = F.normalize(embs.mean(dim=1), dim=-1)  # (K, D)
    centroid_real_sim = (centroids @ protos_real.t()).numpy()
    c_nn = centroid_real_sim.argmax(axis=1)
    centroid_parent_1nn_rate = float(((c_nn == pa) | (c_nn == pb)).mean())
    centroid_blend_cos = float((centroids * blend_proto).sum(dim=-1).mean().item())

    # Within-speaker and between-speaker variance across normalized embeddings
    spk_mu = embs.mean(dim=1, keepdim=True)  # (K, 1, D)
    within_var = float((embs - spk_mu).pow(2).sum(dim=-1).mean().item())
    grand_mu = spk_mu.mean(dim=0, keepdim=True)
    between_var = float(
        (spk_mu - grand_mu).pow(2).sum(dim=-1).sum().item() / float(max(1, k_virt - 1))
    )
    emb_erank = float(effective_rank(centroids.numpy()))

    out: dict[str, Any] = {
        "num_virtual_speakers": k_virt,
        "recordings_per_speaker": m_views,
        "total_synthetic_utterances": n_tot,
        "genuine_cos_mean": round(float(gen_scores.mean()), 5),
        "genuine_cos_std": round(float(gen_scores.std()), 5),
        "impostor_cos_mean": round(float(imp_scores.mean()), 5),
        "impostor_cos_std": round(float(imp_scores.std()), 5),
        "impostor_cos_p99": round(float(np.quantile(imp_scores, 0.99)), 5),
        "synthetic_verification_eer": round(float(eer_pct), 4),
        "synthetic_tau_eer": round(float(tau_eer), 5),
        "synthetic_min_dcf_1e2": round(float(dcf2), 5),
        "parent_max_cos_mean": round(float(parent_max.mean()), 5),
        "parent_mean_cos_mean": round(float(parent_mean.mean()), 5),
        "parent_blend_centroid_cos": round(centroid_blend_cos, 5),
        "non_parent_max_cos_mean": round(float(non_parent_max.mean()), 5),
        "parent_leakage_margin": round(float((parent_max - non_parent_max).mean()), 5),
        "parent_1nn_leakage_rate": round(parent_1nn_rate, 5),
        "parent_centroid_1nn_leakage_rate": round(centroid_parent_1nn_rate, 5),
        "shared_parent_impostor_cos_mean": round(float(shared_imp.mean()), 5) if shared_imp.size else None,
        "shared_parent_impostor_cos_p99": round(float(np.quantile(shared_imp, 0.99)), 5) if shared_imp.size else None,
        "shared_parent_far_at_eer": round(float((shared_imp >= tau_eer).mean()), 5) if shared_imp.size else None,
        "disjoint_parent_impostor_cos_mean": round(float(disjoint_imp.mean()), 5) if disjoint_imp.size else None,
        "disjoint_parent_impostor_cos_p99": round(float(np.quantile(disjoint_imp, 0.99)), 5) if disjoint_imp.size else None,
        "disjoint_parent_far_at_eer": round(float((disjoint_imp >= tau_eer).mean()), 5) if disjoint_imp.size else None,
        "shared_vs_disjoint_cos_gap": (
            round(float(shared_imp.mean() - disjoint_imp.mean()), 5)
            if (shared_imp.size and disjoint_imp.size)
            else None
        ),
        "shared_parent_pair_count": int(shared_imp.size),
        "disjoint_parent_pair_count": int(disjoint_imp.size),
        "within_spk_var": round(within_var, 6),
        "between_spk_var": round(between_var, 6),
        "within_to_between_ratio": round(within_var / max(between_var, 1e-8), 5),
        "emb_effective_rank": round(emb_erank, 3),
    }
    if crp_stats:
        for k, v in crp_stats.items():
            out[k] = round(float(v), 5)
    return out


def _deterministic_lam(spk_a: int, spk_b: int, *, seed: int = 42, low: float = 0.3, high: float = 0.7) -> float:
    lo, hi = (spk_a, spk_b) if spk_a <= spk_b else (spk_b, spk_a)
    digest = hashlib.blake2b(f"{seed}:({lo}, {hi})".encode("utf-8"), digest_size=8).digest()
    u = float(int.from_bytes(digest, "little")) / float(1 << 64)
    lam = float(low + (high - low) * u)
    return lam if spk_a <= spk_b else (1.0 - lam)


def _select_virtual_pairs(
    task, num_identities: int, *, seed: int = 42, topk: int = 8
) -> tuple[list[tuple[int, int, float]], dict[str, float]]:
    gen = task.generator
    crp_state = getattr(gen, "_crp_state", None)
    real_w = F.normalize(task.loss.W.detach().float().t().cpu(), dim=1)
    num_real = int(real_w.shape[0])

    if crp_state is not None and getattr(crp_state, "created_pairs", None):
        created = sorted(crp_state.created_pairs, key=lambda k: crp_state.pair_col.get(k, 10**9))
        pairs: list[tuple[int, int, float]] = []
        for k in created[:num_identities]:
            a, b = crp_state._members(k)
            lam = float(crp_state.pair_t.get(k, _deterministic_lam(a, b, seed=seed)))
            if a > b:
                lam = 1.0 - lam
            pairs.append((int(a), int(b), lam))
        visits = [int(crp_state.pair_visits[k]) for k in crp_state.created_pairs]
        crp_stats = _exposure_metrics(
            visits,
            allocated=len(crp_state.pair_col),
            created=len(crp_state.created_pairs),
        )
    else:
        sim = real_w @ real_w.t()
        sim.fill_diagonal_(-2.0)
        k_top = min(int(topk), num_real - 1)
        _, nbrs = torch.topk(sim, k=k_top, dim=1)
        seen: set[frozenset[int]] = set()
        pairs = []
        for rank in range(k_top):
            for s in range(num_real):
                j = int(nbrs[s, rank].item())
                key = frozenset((s, j))
                if key in seen:
                    continue
                seen.add(key)
                a, b = min(s, j), max(s, j)
                pairs.append((a, b, _deterministic_lam(a, b, seed=seed)))
                if len(pairs) >= num_identities:
                    break
            if len(pairs) >= num_identities:
                break
        crp_stats = _exposure_metrics(
            [1] * len(pairs), allocated=len(pairs), created=len(pairs)
        )

    # If fewer than num_identities pairs existed (e.g. tiny manifest), cycle deterministically
    if not pairs:
        raise RuntimeError("No parent speaker pairs could be constructed")
    base_pairs = list(pairs)
    while len(pairs) < num_identities:
        pairs.append(base_pairs[len(pairs) % len(base_pairs)])
    return pairs[:num_identities], crp_stats


def _load_manifest_by_speaker(manifest_path: str | Path, *, max_per_speaker: int = 16) -> dict[int, list[str]]:
    by_spk: dict[int, list[str]] = {}
    with Path(manifest_path).open() as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            spk = int(row["utt_spk_int_labels"])
            bucket = by_spk.setdefault(spk, [])
            if len(bucket) < max_per_speaker:
                bucket.append(str(row["utt_paths"]))
    return by_spk


def _load_fixed_waveforms(paths: list[str], *, sample_rate: int = 16000, duration_sec: float = 3.0) -> torch.Tensor:
    import soundfile as sf

    target_len = int(round(sample_rate * duration_sec))
    wavs: list[torch.Tensor] = []
    for p in paths:
        audio, sr = sf.read(p, dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        t = torch.from_numpy(np.asarray(audio, dtype=np.float32))
        if sr != sample_rate and len(t) > 1:
            t = F.interpolate(t.view(1, 1, -1), size=int(round(len(t) * sample_rate / sr)), mode="linear", align_corners=False).view(-1)
        if len(t) >= target_len:
            t = t[:target_len]
        else:
            reps = (target_len + len(t) - 1) // max(1, len(t))
            t = t.repeat(reps)[:target_len]
        wavs.append(t)
    return torch.stack(wavs, dim=0)


def generate_virtual_cohort_from_checkpoint(
    config_path: str | Path,
    checkpoint_path: str | Path,
    *,
    manifest_path: str | Path | None = None,
    num_identities: int = 400,
    recordings_per_identity: int = 8,
    chunk_identities: int = 16,
    device_str: str = "cuda" if torch.cuda.is_available() else "cpu",
    seed: int = 42,
) -> dict[str, Any]:
    from caarma.config import load_config
    from caarma.train import CaarmaTask, count_speakers

    overrides = [f"data.train_manifest={manifest_path}"] if manifest_path is not None else []
    cfg = load_config(config_path, overrides=overrides, validate_components=True)
    num_spk = count_speakers(cfg.data.train_manifest)
    task = CaarmaTask(cfg, num_spk)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    task.load_state_dict(ckpt["state_dict"], strict=True)
    device = torch.device(device_str)
    task = task.to(device)
    task.on_load_checkpoint(ckpt)
    task.eval()

    by_spk = _load_manifest_by_speaker(cfg.data.train_manifest, max_per_speaker=max(16, recordings_per_identity))
    pairs, crp_stats = _select_virtual_pairs(task, num_identities, seed=seed)
    sr = int(cfg.dataset.params.get("sample_rate", 16000))
    dur = float(cfg.dataset.params.get("duration", 3.0))

    gen = task.generator
    is_prepool_sess = getattr(gen, "pre_pooling", False) and (gen.state_tensors() is not None)
    layer_idx = int(getattr(gen, "layer_idx", 2))
    all_syn_embs: list[torch.Tensor] = []

    torch.manual_seed(seed)
    with torch.no_grad():
        for start in range(0, len(pairs), chunk_identities):
            chunk = pairs[start : start + chunk_identities]
            k_c = len(chunk)
            paths_a: list[str] = []
            paths_b: list[str] = []
            lams: list[float] = []
            for spk_a, spk_b, lam in chunk:
                pool_a = by_spk[spk_a]
                pool_b = by_spk[spk_b]
                for r in range(recordings_per_identity):
                    paths_a.append(pool_a[r % len(pool_a)])
                    paths_b.append(pool_b[r % len(pool_b)])
                lams.append(lam)
            wav_a = _load_fixed_waveforms(paths_a, sample_rate=sr, duration_sec=dur).to(device)
            wav_b = _load_fixed_waveforms(paths_b, sample_rate=sr, duration_sec=dur).to(device)
            feat = task.features(torch.cat([wav_a, wav_b], dim=0))
            n_views = k_c * recordings_per_identity
            lam_vec = torch.tensor(lams, device=device, dtype=torch.float32).repeat_interleave(
                recordings_per_identity
            ).view(n_views, 1, 1)

            def _shift_fn(
                xs: torch.Tensor,
                prefix_out: list[torch.Tensor] | None = None,
                _lam: torch.Tensor = lam_vec,
                _nv: int = n_views,
            ):
                src = prefix_out if prefix_out else [xs]
                blended = [
                    (_lam.to(dtype=h.dtype) * h[:_nv] + (1.0 - _lam.to(dtype=h.dtype)) * h[_nv:])
                    for h in src
                ]
                xs_b = blended[-1]
                pref_b = blended[:-1]
                if is_prepool_sess:
                    # Apply checkpoint's learned conditional CFM / AdaIN session shift directly on blended mid-frames
                    st = gen._ensure_device(xs_b.device)
                    f_fp32 = xs_b.detach().float()
                    mu_c = f_fp32.mean(dim=1)
                    if gen.affine_film:
                        log_std_c = f_fp32.std(dim=1, unbiased=False).clamp(min=1e-4).log()
                        cond_s = torch.cat([mu_c, log_std_c], dim=-1)
                    else:
                        cond_s = mu_c
                    if gen.p.mode == "cfm":
                        mlp = gen._runtime["cfm"]
                        s_norm = (cond_s - st["s_mean"]) / st["s_std"]
                        delta_sess = gen._integrate_cfm(mlp, s_norm, st["d_std"], xs_b.device)
                    elif gen.p.mode == "gaussian":
                        delta_sess = torch.randn(_nv, gen.stat_dim, device=xs_b.device) @ st["cov_chol"].t()
                    else:
                        bank = st["real_bank"]
                        delta_sess = bank[torch.randint(0, len(bank), (_nv,), device=xs_b.device)]
                    delta_sess = delta_sess * float(gen.p.shift_scale)
                    if gen.affine_film:
                        d_ch = xs_b.shape[2]
                        d_mu = delta_sess[:, :d_ch]
                        d_ls = delta_sess[:, d_ch:].clamp(-float(gen.p.log_std_clamp), float(gen.p.log_std_clamp))
                        mu_live = xs_b.mean(dim=1, keepdim=True)
                        xs_s = torch.exp(d_ls).unsqueeze(1).to(xs_b.dtype) * (xs_b - mu_live) + mu_live + d_mu.unsqueeze(1).to(xs_b.dtype)
                    else:
                        xs_s = xs_b + delta_sess.unsqueeze(1).to(xs_b.dtype)
                    out_s = torch.cat([xs_s, xs_s], dim=0)
                    pref_s = [torch.cat([h, h], dim=0) for h in pref_b]
                    return {"xs_shifted": out_s, "prefix_shifted": pref_s}
                return {"xs_shifted": torch.cat([xs_b, xs_b], dim=0), "prefix_shifted": [torch.cat([h, h], dim=0) for h in pref_b]}

            _, shifted = task.encoder.forward_with_mid_shift(feat, layer_idx, _shift_fn)
            all_syn_embs.append(shifted[:n_views].detach().cpu().view(k_c, recordings_per_identity, -1))

    syn_embs = torch.cat(all_syn_embs, dim=0)
    real_protos = F.normalize(task.loss.W.detach().float().t().cpu(), dim=1)
    report = evaluate_synthetic_quality_from_embeddings(syn_embs, pairs, real_protos, crp_stats=crp_stats)
    report["checkpoint_path"] = str(checkpoint_path)
    report["config_path"] = str(config_path)
    report["generator_name"] = str(cfg.generator.name)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="P3 Frozen Checkpoint Synthetic Speaker Quality Diagnostic")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--num-identities", type=int, default=400)
    parser.add_argument("--recordings-per-identity", type=int, default=8)
    parser.add_argument("--chunk-identities", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    res = generate_virtual_cohort_from_checkpoint(
        args.config,
        args.checkpoint,
        manifest_path=args.manifest,
        num_identities=args.num_identities,
        recordings_per_identity=args.recordings_per_identity,
        chunk_identities=args.chunk_identities,
        seed=args.seed,
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
