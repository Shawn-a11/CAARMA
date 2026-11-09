"""Offline check of the repulsor_diffusion generator on the frozen 3.11 space (GPU: Kaggle or PSC, never the local CPU).

Inputs: results_psc/train_embeddings_20261027_49937140 (Job 49937140: 60 training utterances per speaker, 3 s
training crops, eval mode, fp16, from the 3.11 epoch-17 checkpoint; prototypes.npy = its AM-Softmax W, 192 x 1211).

1. Diffusion, speaker-level hold-out: fit on the residuals unit(x) - unit(W_k) of 1171 speakers with the production
   settings (pipeline/arms.py), then for the 40 held-out speakers compare 20 generated samples per speaker,
   unit(unit(W_k) + r), with 20 real utterances: cosine to the speaker direction, mean pairwise cosine within the
   speaker, residual norm, per-dimension spread.
2. Placement in source-shaped batches: 300 random batches of 50 utterances through the generator (production steps,
   lr), as the training run calls it. Per synthetic speaker: cosine to the nearer parent, to the nearest other
   training speaker, and the profile (rank 1, 8, 32) against all 1211 speakers, for the source midpoint direction p0
   and the placed p; real speakers' leave-one-out profile from W as the reference. Batch-local synthetic accuracy
   (nearest synthetic class weight is the sample's own) for the source and the new generator.
3. PaCMAP (the 4 Nov meeting's check): one 2-D layout of the 1211 speaker directions with 300 p0 and their p.

  python tools/source_generator_offline_check.py --data DIR --out OUT
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from criterion.repulsor_diffusion_generator import fit_diffusion  # noqa: E402
from helper.mixup_avg import mixup_data_euc_avg  # noqa: E402
from pipeline import arms  # noqa: E402

HELD_SPEAKERS, PER_GROUP, BATCHES, BATCH = 40, 20, 300, 50


def q(v):
    v = np.asarray(v, dtype=np.float64)
    return {"p25": float(np.percentile(v, 25)), "median": float(np.median(v)), "p75": float(np.percentile(v, 75))}


def profile(points, U, exclude=None, ranks=(1, 8, 32)):
    sims = points @ U.t()
    if exclude is not None:
        sims.scatter_(1, exclude, -2.0)
    top = sims.topk(max(ranks), dim=1).values
    return {str(r): q(top[:, r - 1].cpu()) for r in ranks}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("GPU required (Kaggle or PSC); never the local CPU")
    device = torch.device("cuda")
    args.out.mkdir(parents=True, exist_ok=True)
    params = arms.SOURCE_ARMS["repulsor_diffusion"]["params"]
    emb = torch.tensor(np.load(args.data / "embeddings.npy"), dtype=torch.float32, device=device)
    labels = torch.tensor(np.loadtxt(args.data / "meta.csv", delimiter=",", skiprows=1, usecols=2, dtype=np.int64),
                          device=device)
    W = torch.tensor(np.load(args.data / "prototypes.npy"), dtype=torch.float32, device=device)  # (192, 1211)
    U = F.normalize(W.t(), dim=1)
    if emb.shape[0] != labels.shape[0] or W.shape != (192, 1211):
        raise RuntimeError(f"Unexpected shapes {tuple(emb.shape)}, {tuple(labels.shape)}, {tuple(W.shape)}")
    rng = np.random.default_rng(0)
    report = {"inputs": {"utterances": int(emb.shape[0]), "speakers": int(labels.unique().numel())},
              "params": params}

    # 1. Diffusion with 40 speakers held out.
    held = torch.tensor(rng.choice(1211, HELD_SPEAKERS, replace=False), device=device)
    is_held = torch.isin(labels, held)
    z = F.normalize(emb, dim=1)
    residual, cond = z - U[labels], U[labels]
    d = params["diffusion"]
    model, curve = fit_diffusion(residual[~is_held], cond[~is_held], d["iterations"], d["batch"], d["lr"], d["seed"],
                                 d["hidden"])
    real_cos, fake_cos, real_pair, fake_pair, real_norm, fake_norm, real_std, fake_std = ([] for _ in range(8))
    g = torch.Generator(device=device).manual_seed(1)
    for k in held.tolist():
        rows = torch.nonzero(labels == k).squeeze(1)[:PER_GROUP]
        real = z[rows]
        r = model.sample(U[k].expand(PER_GROUP, -1), g, params["ddim_steps"])
        fake = F.normalize(U[k] + r, dim=1)
        for out, pair, vecs in ((real_cos, real_pair, real), (fake_cos, fake_pair, fake)):
            out.extend((vecs @ U[k]).tolist())
            sim = vecs @ vecs.t()
            pair.append(float((sim.sum() - sim.diagonal().sum()) / (len(vecs) * (len(vecs) - 1))))
        real_norm.extend((real - U[k]).norm(dim=1).tolist())
        fake_norm.extend(r.norm(dim=1).tolist())
        real_std.append(real.std(0).mean().item())
        fake_std.append(fake.std(0).mean().item())
    report["diffusion"] = {"loss_curve": curve, "held_out_speakers": HELD_SPEAKERS, "per_speaker": PER_GROUP,
                           "cos_to_speaker_real": q(real_cos), "cos_to_speaker_generated": q(fake_cos),
                           "within_speaker_pairwise_cos_real": q(real_pair),
                           "within_speaker_pairwise_cos_generated": q(fake_pair),
                           "residual_norm_real": q(real_norm), "residual_norm_generated": q(fake_norm),
                           "dim_std_real": q(real_std), "dim_std_generated": q(fake_std)}
    print("OFFLINE_DIFFUSION " + json.dumps(report["diffusion"]), flush=True)

    # 2. Placement in source-shaped batches.
    gen = arms.source_generator("repulsor_diffusion")
    gen.activate(model)
    p0s, ps, parents_all, acc = [], [], [], {"source": [], "new": []}
    for b in range(BATCHES):
        idx = torch.tensor(rng.choice(len(emb), BATCH, replace=False), device=device)
        x, y = emb[idx], labels[idx]
        gen.seed_batch(16, b, 0)
        src = mixup_data_euc_avg(x, W, y)
        new = gen(x, W, y)
        for name, (xs, ys, ws) in (("source", src), ("new", new)):
            pred = (F.normalize(xs.float(), dim=1) @ F.normalize(ws.float(), dim=0)).argmax(1)
            acc[name].append(float((pred == ys.to(device)).float().mean()))
        p0 = F.normalize(src[2].t().float(), dim=1)
        p = F.normalize(new[2].t().float(), dim=1)
        last = torch.full((p.shape[0],), -1, dtype=torch.long, device=device)
        last.scatter_reduce_(0, src[1].long(), torch.arange(BATCH, device=device), reduce="amax", include_self=False)
        a = y[last]
        target = 2 * src[2].t() - W.t()[a]
        speakers = y.unique()
        b_par = speakers[torch.cdist(target, W.t()[speakers]).argmin(1)]
        p0s.append(p0)
        ps.append(p)
        parents_all.append(torch.stack([a, b_par], 1))
    p0, p, parents = torch.cat(p0s), torch.cat(ps), torch.cat(parents_all)
    loo = U @ U.t()
    loo.fill_diagonal_(-2.0)
    loo_top = loo.topk(32, dim=1).values
    report["placement"] = {
        "synthetic_speakers": int(p.shape[0]), "generator_summary": gen.summary(),
        "cos_p0_to_p": q((p * p0).sum(1).cpu()),
        "cos_nearer_parent": {"p0": q((p0[:, None] * U[parents]).sum(-1).max(1).values.cpu()),
                              "p": q((p[:, None] * U[parents]).sum(-1).max(1).values.cpu())},
        "profile_excluding_parents": {"p0": profile(p0, U, parents), "p": profile(p, U, parents)},
        "real_speaker_loo_profile": {str(r): q(loo_top[:, r - 1].cpu()) for r in (1, 8, 32)},
        "batch_synthetic_accuracy": {k: q(v) for k, v in acc.items()},
    }
    print("OFFLINE_PLACEMENT " + json.dumps(report["placement"]), flush=True)

    # 3. PaCMAP layout.
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import pacmap

        pick = torch.tensor(rng.choice(p.shape[0], 300, replace=False), device=device)
        stack = torch.cat([U, p0[pick], p[pick]]).cpu().numpy()
        xy = pacmap.PaCMAP(n_components=2, n_neighbors=10, random_state=0).fit_transform(stack, init="pca")
        n = U.shape[0]
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.scatter(xy[:n, 0], xy[:n, 1], s=4, c="0.75", label="training speakers (W)")
        ax.scatter(xy[n:n + 300, 0], xy[n:n + 300, 1], s=8, c="tab:blue", label="source midpoint p0")
        ax.scatter(xy[n + 300:, 0], xy[n + 300:, 1], s=8, c="tab:orange", label="placed p")
        for i in range(60):
            ax.annotate("", xy[n + 300 + i], xy[n + i], arrowprops={"arrowstyle": "->", "lw": 0.5, "color": "0.3"})
        ax.legend(loc="best", fontsize=8)
        ax.set_title("PaCMAP of 3.11 speaker directions: source midpoints and ParamRepulsor placements")
        fig.tight_layout()
        fig.savefig(args.out / "pacmap_placement.png", dpi=150)
        report["pacmap"] = "pacmap_placement.png"
    except Exception as error:  # the figure is a view, not a check
        report["pacmap"] = f"not drawn: {error!r}"
    (args.out / "offline_check.json").write_text(json.dumps(report, indent=1) + "\n")
    print("OFFLINE_DONE", flush=True)


if __name__ == "__main__":
    main()
