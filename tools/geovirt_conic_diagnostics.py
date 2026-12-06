"""Offline geometric diagnostics on hyperspherical embeddings (pure NumPy, torch-free & scipy-free).

1. Exact Spherical Conic Extrapolation Angle (phi_ext global and local k-NN phi_ext^(k))
   via Lawson-Hanson NNLS in BOTH empirical speaker mean (mu_y) and classifier weight (W) spaces,
   across N_train in {100, 300, 1011}, comparing SLERP midpoints, held-out real speakers,
   PPCA (k=32, iso), Full Anisotropic Gaussian, Active-Spectrum Tempered Gaussian, and Uniform random.
2. Real-data replication of Balestriero & LeCun Fig. 5 on 2-D PaCMAP projections.
3. Intra-class nuisance subspace alignment A_nuis after exact spherical parallel transport to global mean.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_EMBED_DIR = Path("/Users/shawn/CAARMA/results_psc/train_embeddings_20261027_49937140")
DEFAULT_PACMAP_DIR = Path("/Users/shawn/CAARMA/results_psc/param_map_20261105")


def unit_rows(x: np.ndarray) -> np.ndarray:
    """L2-normalize each row of a 2-D array in float64."""
    arr = np.asarray(x, dtype=np.float64)
    return arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12)


def effective_rank_and_d95(x: np.ndarray, center: bool = True) -> dict[str, Any]:
    """Compute effective rank (exp Shannon entropy of eigenvalues) and variance-cutoff dimensions."""
    arr = np.asarray(x, dtype=np.float64)
    if center:
        arr = arr - arr.mean(axis=0, keepdims=True)
    _, s, _ = np.linalg.svd(arr, full_matrices=False)
    eig = s**2
    eig = eig[eig > 1e-15]
    p = eig / eig.sum()
    erank = float(np.exp(-np.sum(p * np.log(p))))
    cum = np.cumsum(p)
    return {
        "erank": round(erank, 2),
        "d90": int(np.searchsorted(cum, 0.90) + 1),
        "d95": int(np.searchsorted(cum, 0.95) + 1),
        "d99": int(np.searchsorted(cum, 0.99) + 1),
        "top5_pct": round(float(cum[min(4, len(cum) - 1)] * 100), 2),
        "top32_pct": round(float(cum[min(31, len(cum) - 1)] * 100), 2),
    }


def nnls_exact(
    A: np.ndarray,
    b: np.ndarray,
    tol: float = 1e-10,
    max_iter: int | None = None,
) -> tuple[np.ndarray, float]:
    """Exact Lawson-Hanson active-set NNLS: min_{x >= 0} ||A x - b||_2."""
    _, n = A.shape
    if max_iter is None:
        max_iter = 5 * n
    x = np.zeros(n, dtype=np.float64)
    passive = np.zeros(n, dtype=bool)
    At = A.T
    w = At @ b
    it = 0
    while np.any(~passive) and np.max(w[~passive]) > tol and it < max_iter:
        j = int(np.argmax(np.where(~passive, w, -np.inf)))
        passive[j] = True
        while it < max_iter:
            it += 1
            idx = np.flatnonzero(passive)
            s_sub, *_ = np.linalg.lstsq(A[:, idx], b, rcond=None)
            if np.all(s_sub > 0.0):
                x[:] = 0.0
                x[idx] = s_sub
                break
            neg = s_sub <= 0.0
            x_sub = x[idx]
            denom = x_sub[neg] - s_sub[neg]
            ratios = np.where(denom > 0.0, x_sub[neg] / denom, np.inf)
            alpha = float(np.min(ratios))
            x[idx] = x_sub + alpha * (s_sub - x_sub)
            zeroed = idx[x[idx] <= tol]
            x[zeroed] = 0.0
            passive[zeroed] = False
        w = At @ (b - A @ x)
    return x, float(np.linalg.norm(b - A @ x))


def conic_angles_deg(
    train_W: np.ndarray,
    queries: np.ndarray,
    k_nn: int | None = None,
) -> np.ndarray:
    """Exact spherical conic extrapolation angle phi_ext (in degrees) on S^{d-1}.

    When k_nn is None, projects onto Cone(train_W). Otherwise projects onto the
    local cone of the k_nn nearest prototypes (by cosine) for each query.
    """
    angles = np.empty(len(queries), dtype=np.float64)
    if k_nn is None:
        W_T = train_W.T
        for i, q in enumerate(queries):
            alpha, res = nnls_exact(W_T, q)
            p_norm = float(np.linalg.norm(W_T @ alpha))
            angles[i] = 90.0 if p_norm < 1e-12 else float(np.degrees(np.arcsin(np.clip(res, 0.0, 1.0))))
    else:
        k_use = min(int(k_nn), len(train_W))
        sims = queries @ train_W.T
        for i, q in enumerate(queries):
            top_idx = np.argpartition(-sims[i], k_use - 1)[:k_use]
            W_T = train_W[top_idx].T
            alpha, res = nnls_exact(W_T, q)
            p_norm = float(np.linalg.norm(W_T @ alpha))
            angles[i] = 90.0 if p_norm < 1e-12 else float(np.degrees(np.arcsin(np.clip(res, 0.0, 1.0))))
    return angles


def sample_ppca_isotropic(
    train_W: np.ndarray,
    n_samples: int,
    k: int = 32,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Sample PPCA prototypes with top-k principal axes and isotropic orthogonal residual."""
    if rng is None:
        rng = np.random.default_rng(42)
    N, D = train_W.shape
    mu = train_W.mean(axis=0)
    _, s, Vt = np.linalg.svd(train_W - mu, full_matrices=False)
    eigs = (s**2) / max(N - 1, 1)
    k_eff = min(k, len(eigs) - 1, max(1, N // 4))
    Uk = Vt[:k_eff].T
    lam_k = eigs[:k_eff]
    rem_var = float(np.sum(eigs[k_eff:])) / max(D - k_eff, 1)
    z_sub = rng.standard_normal((n_samples, k_eff)) * np.sqrt(np.maximum(lam_k, 0.0))
    eps = rng.standard_normal((n_samples, D))
    eps_perp = eps - (eps @ Uk) @ Uk.T
    return unit_rows(mu + z_sub @ Uk.T + np.sqrt(max(rem_var, 0.0)) * eps_perp)


def sample_full_aniso(
    train_W: np.ndarray,
    n_samples: int,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Sample full-rank anisotropic Gaussian prototypes in the empirical span of train_W."""
    if rng is None:
        rng = np.random.default_rng(42)
    N, _ = train_W.shape
    mu = train_W.mean(axis=0)
    _, s, Vt = np.linalg.svd(train_W - mu, full_matrices=False)
    eigs = (s**2) / max(N - 1, 1)
    z = rng.standard_normal((n_samples, len(eigs))) * np.sqrt(np.maximum(eigs, 0.0))
    return unit_rows(mu + z @ Vt)


def sample_active_tempered(
    train_W: np.ndarray,
    n_samples: int,
    active_var_cutoff: float = 0.99,
    spectrum_alpha: float = 0.7,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, int]:
    """Sample Spectrum-Tempered prototypes restricted to the active cumulative-variance rank r_act."""
    if rng is None:
        rng = np.random.default_rng(42)
    N, _ = train_W.shape
    mu = train_W.mean(axis=0)
    _, s, Vt = np.linalg.svd(train_W - mu, full_matrices=False)
    eigs = (s**2) / max(N - 1, 1)
    total = float(eigs.sum())
    if total <= 1e-15:
        return np.repeat(unit_rows(mu[None, :]), n_samples, axis=0), 1
    cum = np.cumsum(eigs) / total
    d_cut = int(np.searchsorted(cum, active_var_cutoff)) + 1
    r_act = min(d_cut, len(eigs), max(1, N - 1))
    eigs_act = np.maximum(eigs[:r_act], 0.0)
    if spectrum_alpha != 1.0:
        raw_trace = float(eigs_act.sum())
        lam_act = np.where(eigs_act > 0.0, eigs_act**spectrum_alpha, 0.0)
        lam_act = lam_act * (raw_trace / max(float(lam_act.sum()), 1e-12))
    else:
        lam_act = eigs_act
    z = rng.standard_normal((n_samples, r_act)) * np.sqrt(np.maximum(lam_act, 0.0))
    return unit_rows(mu + z @ Vt[:r_act]), r_act


def convex_hull_2d(pts: np.ndarray) -> np.ndarray:
    """Andrew's monotone chain 2-D convex hull (returned in CCW order)."""
    ordered = sorted({(float(x), float(y)) for x, y in pts})
    if len(ordered) <= 2:
        return np.array(ordered, dtype=np.float64)

    def cross(o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for p in ordered:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0.0:
            lower.pop()
        lower.append(p)
    upper: list[tuple[float, float]] = []
    for p in reversed(ordered):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0.0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1], dtype=np.float64)


def in_hull_2d(hull: np.ndarray, queries: np.ndarray) -> np.ndarray:
    """Exact CCW edge half-plane check against a 2-D convex hull."""
    n = len(hull)
    inside = np.ones(len(queries), dtype=bool)
    for i in range(n):
        a, b = hull[i], hull[(i + 1) % n]
        e = b - a
        v = queries - a
        cross = e[0] * v[:, 1] - e[1] * v[:, 0]
        inside &= cross >= -1e-12
    return inside


def log_map_sphere(mu: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Exact spherical log map Log_mu(x) in T_mu S^{d-1} for unit mu [D] and unit rows x [M, D]."""
    dot = np.clip(x @ mu, -1.0, 1.0)
    proj = x - dot[:, None] * mu[None, :]
    proj_norm = np.linalg.norm(proj, axis=1, keepdims=True)
    theta = np.arccos(dot)[:, None]
    scale = np.where(proj_norm > 1e-12, theta / np.maximum(proj_norm, 1e-12), 0.0)
    return proj * scale


def parallel_transport_sphere(v: np.ndarray, src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Exact spherical parallel transport of tangent vectors v [M, D] from T_src to T_dst."""
    c = float(np.dot(src, dst))
    if c < -1.0 + 1e-9:
        return -v
    coeff = (v @ dst) / (1.0 + c)
    return v - coeff[:, None] * (src + dst)[None, :]


def _summarize_angles(arr: np.ndarray) -> dict[str, float]:
    return {
        "median": round(float(np.median(arr)), 2),
        "p10": round(float(np.percentile(arr, 10)), 2),
        "p90": round(float(np.percentile(arr, 90)), 2),
        "zero_pct": round(float(np.mean(arr <= 1e-4) * 100.0), 1),
    }


def _run_conic_suite_for_space(
    space_name: str,
    prototypes: np.ndarray,
    pool_idx: np.ndarray,
    held_idx: np.ndarray,
    *,
    k_nn: int,
    active_var_cutoff: float,
    temper_alpha: float,
    n_global_queries: int,
    n_local_queries: int,
    seed: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    D = prototypes.shape[1]
    val_real = prototypes[held_idx]
    out: dict[str, Any] = {}
    print(f"\n=== Conic Suite [{space_name}] ===")
    for N_train in (100, 300, len(pool_idx)):
        train_W = prototypes[pool_idx[:N_train]]
        i1 = rng.integers(0, N_train, size=len(val_real))
        i2 = (i1 + rng.integers(1, N_train, size=len(val_real))) % N_train
        slerp_mid = unit_rows(train_W[i1] + train_W[i2])
        q_ppca = sample_ppca_isotropic(train_W, len(val_real), k=32, rng=rng)
        q_aniso = sample_full_aniso(train_W, len(val_real), rng=rng)
        q_temp, r_act = sample_active_tempered(
            train_W,
            len(val_real),
            active_var_cutoff=active_var_cutoff,
            spectrum_alpha=temper_alpha,
            rng=rng,
        )
        q_unif = unit_rows(rng.standard_normal((len(val_real), D)))

        print(f"\n--- {space_name} | N_train = {N_train} (D={D}, r_act@{active_var_cutoff}={r_act}) ---")
        print(
            f"{'Query Group':<36} | {'Global phi_ext (med, p10-p90)':<30} | "
            f"{f'k={k_nn} Local phi_ext (med, p10-p90)':<32} | {'NN ang'}"
        )
        n_glob = min(n_global_queries, len(val_real)) if N_train <= 300 else min(max(15, n_global_queries // 2), len(val_real))
        n_loc = min(n_local_queries, len(val_real))
        rows: list[dict[str, Any]] = []
        for gname, Q in [
            ("SLERP midpoints", slerp_mid),
            ("Held-out real speakers", val_real),
            ("PPCA (k=32, iso, a=1.0)", q_ppca),
            ("Full Aniso Gaussian", q_aniso),
            (f"Active Tempered (c={active_var_cutoff},a={temper_alpha})", q_temp),
            ("Uniform random S^191", q_unif),
        ]:
            ag = conic_angles_deg(train_W, Q[:n_glob], k_nn=None)
            ak = conic_angles_deg(train_W, Q[:n_loc], k_nn=k_nn)
            nn_a = np.degrees(np.arccos(np.clip(np.max(Q @ train_W.T, axis=1), -1.0, 1.0)))
            sg, sk = _summarize_angles(ag), _summarize_angles(ak)
            nn_med = round(float(np.median(nn_a)), 2)
            rows.append({"group": gname, "global": sg, "local": sk, "nn_angle_med": nn_med})
            print(
                f"{gname:<36} | {sg['median']:5.2f} ({sg['p10']:5.2f}-{sg['p90']:5.2f})           | "
                f"{sk['median']:5.2f} ({sk['p10']:5.2f}-{sk['p90']:5.2f})              | {nn_med:5.2f}"
            )
        out[str(N_train)] = {"r_act": r_act, "groups": rows}
    return out


def format_markdown_report(report: dict[str, Any]) -> str:
    lines = ["# GeoVirt Conic Extrapolation & Nuisance Alignment Report", ""]
    p0 = report["part0_real_geometry"]
    lines.append("## Part 0: Real VoxCeleb1 3.11 Geometry")
    lines.append(f"- Classifier W: `mean_norm={p0['classifier_W_mean_norm']}`, `spec={p0['classifier_W_spec']}`")
    lines.append(f"- Empirical means mu_y: `mean_norm={p0['emp_means_mean_norm']}`, `spec={p0['emp_means_spec']}`")
    lines.append(f"- Median `cos(W_y, mu_y)`: `{p0['cos_W_mu_median']}`")
    lines.append("")
    for space in ("emp_means", "classifier_W"):
        lines.append(f"## Part 1 ({space}): Conic Extrapolation Angle")
        for n_str, entry in report["part1_conic"][space].items():
            lines.append(f"### N_train = {n_str} (`r_act={entry['r_act']}`)")
            lines.append("| Query Group | Global phi_ext (p10-p90) | k-NN phi_ext (p10-p90) | NN angle |")
            lines.append("|---|---|---|---|")
            for row in entry["groups"]:
                g, loc = row["global"], row["local"]
                lines.append(
                    f"| {row['group']} | {g['median']:.2f} ({g['p10']:.2f}-{g['p90']:.2f}) | "
                    f"{loc['median']:.2f} ({loc['p10']:.2f}-{loc['p90']:.2f}) | {row['nn_angle_med']:.2f} |"
                )
            lines.append("")
    if report.get("part2_pacmap_fig5"):
        lines.append("## Part 2: 2-D PaCMAP Fig. 5 Replication")
        lines.append("| File | Hull Vertices | Vox1-O Unseen In Hull | Midpoints In Hull |")
        lines.append("|---|---:|---:|---:|")
        for row in report["part2_pacmap_fig5"]:
            lines.append(
                f"| `{row['file']}` | {row['hull_vertices']} | "
                f"{row['vox1o_in_hull_pct']:.1f}% ({row['vox1o_in_hull']}) | "
                f"{row['midpoints_in_hull_pct']:.1f}% ({row['midpoints_in_hull']}) |"
            )
        lines.append("")
    p3 = report["part3_nuisance_alignment"]
    lines.append("## Part 3: Intra-Class Nuisance Subspace Alignment")
    lines.append("| Rank r | Random r/(D-1) | Cross-Spk PT | Cross-Spk Euc | Within-Spk Video-Split | PT / Random |")
    lines.append("|---:|---:|---:|---:|---:|---:|")
    for row in p3["grassmann_alignment"]:
        lines.append(
            f"| {row['r']} | {row['random']:.4f} | {row['cross_spk_pt']:.4f} | "
            f"{row['cross_spk_euc']:.4f} | {row['within_spk_video_split']:.4f} | {row['pt_over_random']:.2f}x |"
        )
    return "\n".join(lines) + "\n"


def run_diagnostics(
    embed_dir: Path,
    pacmap_dir: Path | None,
    *,
    seed: int = 42,
    k_nn: int = 32,
    active_var_cutoff: float = 0.99,
    temper_alpha: float = 0.7,
    n_global_queries: int = 40,
    n_local_queries: int = 100,
) -> dict[str, Any]:
    t0 = time.time()
    rng = np.random.default_rng(seed)

    emb = unit_rows(np.load(embed_dir / "embeddings.npy"))
    raw_proto = np.load(embed_dir / "prototypes.npy")
    proto = unit_rows(raw_proto.T if raw_proto.shape[0] == emb.shape[1] and raw_proto.shape[1] != emb.shape[1] else raw_proto)

    labels = np.empty(len(emb), dtype=np.int64)
    videos: list[str] = []
    with (embed_dir / "meta.csv").open() as f:
        for i, row in enumerate(csv.DictReader(f)):
            labels[i] = int(row["label"])
            videos.append(row["video"])

    N_spk, D = proto.shape
    emp_means = np.zeros((N_spk, D), dtype=np.float64)
    spk_indices: list[np.ndarray] = []
    for c in range(N_spk):
        idx = np.flatnonzero(labels == c)
        spk_indices.append(idx)
        emp_means[c] = emb[idx].mean(axis=0)
    emp_means = unit_rows(emp_means)

    w_spec = effective_rank_and_d95(proto)
    mu_spec = effective_rank_and_d95(emp_means)
    w_mean_norm = round(float(np.linalg.norm(proto.mean(0))), 4)
    mu_mean_norm = round(float(np.linalg.norm(emp_means.mean(0))), 4)
    cos_w_mu = round(float(np.median(np.sum(proto * emp_means, axis=1))), 4)

    print("=== PART 0: Real Geometry (N=1,211, D=192) ===")
    print(f"Classifier W: mean_norm={w_mean_norm}, spec={w_spec}")
    print(f"Emp means mu: mean_norm={mu_mean_norm}, spec={mu_spec}")
    print(f"Cos(W_y, mu_y) med={cos_w_mu}")

    perm = rng.permutation(N_spk)
    held_idx, pool_idx = perm[:200], perm[200:]

    conic_mu = _run_conic_suite_for_space(
        "emp_means",
        emp_means,
        pool_idx,
        held_idx,
        k_nn=k_nn,
        active_var_cutoff=active_var_cutoff,
        temper_alpha=temper_alpha,
        n_global_queries=n_global_queries,
        n_local_queries=n_local_queries,
        seed=seed,
    )
    conic_w = _run_conic_suite_for_space(
        "classifier_W",
        proto,
        pool_idx,
        held_idx,
        k_nn=k_nn,
        active_var_cutoff=active_var_cutoff,
        temper_alpha=temper_alpha,
        n_global_queries=n_global_queries,
        n_local_queries=n_local_queries,
        seed=seed,
    )

    pacmap_rows: list[dict[str, Any]] = []
    if pacmap_dir is not None and pacmap_dir.is_dir():
        print("\n=== PART 2: Real-Data Fig. 5 on 2-D PaCMAP ===")
        for fn in ["param_map_points_centres_b1024.npz", "param_map_points_centres_b64.npz", "param_map_points_utterances_b1024.npz"]:
            fpath = pacmap_dir / fn
            if not fpath.is_file():
                continue
            d = np.load(fpath)
            tr, v1o, mid = d["train"], d["vox1o"], d["midpoints"]
            hull = convex_hull_2d(tr)
            m_v1o = in_hull_2d(hull, v1o)
            m_mid = in_hull_2d(hull, mid)
            v_pct = round(float(m_v1o.mean() * 100.0), 1)
            m_pct = round(float(m_mid.mean() * 100.0), 1)
            print(
                f"{fn:<40} | verts={len(hull):2d} | Vox1-O IN 2D hull: {v_pct:5.1f}% ({int(m_v1o.sum())}/{len(v1o)}) "
                f"| Midpoints IN 2D hull: {m_pct:5.1f}% ({int(m_mid.sum())}/{len(mid)})"
            )
            pacmap_rows.append(
                {
                    "file": fn,
                    "hull_vertices": int(len(hull)),
                    "vox1o_in_hull_pct": v_pct,
                    "vox1o_in_hull": f"{int(m_v1o.sum())}/{len(v1o)}",
                    "midpoints_in_hull_pct": m_pct,
                    "midpoints_in_hull": f"{int(m_mid.sum())}/{len(mid)}",
                }
            )

    print("\n=== PART 3: Intra-Class Nuisance Subspace Alignment A_nuis ===")
    global_mu = emp_means.mean(axis=0)
    global_mu = global_mu / np.linalg.norm(global_mu)

    trans_by_spk, euc_by_spk = [], []
    max_orth, max_ndiff = 0.0, 0.0
    for c in range(N_spk):
        xc = emb[spk_indices[c]]
        mc = emp_means[c]
        vt = log_map_sphere(mc, xc)
        vp = parallel_transport_sphere(vt, mc, global_mu)
        max_orth = max(max_orth, float(np.max(np.abs(vp @ global_mu))))
        max_ndiff = max(max_ndiff, float(np.max(np.abs(np.linalg.norm(vp, axis=1) - np.linalg.norm(vt, axis=1)))))
        trans_by_spk.append(vp)
        euc_by_spk.append(xc - mc[None, :])

    all_pt = np.vstack(trans_by_spk)
    all_eu = np.vstack(euc_by_spk)
    pt_spec = effective_rank_and_d95(all_pt, center=True)
    eu_spec = effective_rank_and_d95(all_eu, center=True)
    print(f"PT sanity: max|<PT(v),g_mu>|={max_orth:.2e}, max|norm_diff|={max_ndiff:.2e}")
    print(f"Pooled PT tangent spectrum: {pt_spec}")
    print(f"Pooled raw Euc spectrum:    {eu_spec}")

    eligible = [c for c in range(N_spk) if len(spk_indices[c]) >= 55]
    eval_spks = rng.choice(eligible, size=min(200, len(eligible)), replace=False)
    Vt_pt, Vt_eu, split_pairs = [], [], []
    for c in eval_spks:
        vp = trans_by_spk[c]
        _, _, vt1 = np.linalg.svd(vp - vp.mean(0, keepdims=True), full_matrices=False)
        Vt_pt.append(vt1[:20].T)
        ve = euc_by_spk[c]
        _, _, vt2 = np.linalg.svd(ve - ve.mean(0, keepdims=True), full_matrices=False)
        Vt_eu.append(vt2[:20].T)
        idx = spk_indices[c]
        vids = sorted({videos[i] for i in idx})
        if len(vids) >= 4:
            half = set(vids[: len(vids) // 2])
            ma = np.array([videos[i] in half for i in idx])
            if ma.sum() >= 22 and (~ma).sum() >= 22:
                va, vb = vp[ma], vp[~ma]
                _, _, vta = np.linalg.svd(va - va.mean(0, keepdims=True), full_matrices=False)
                _, _, vtb = np.linalg.svd(vb - vb.mean(0, keepdims=True), full_matrices=False)
                split_pairs.append((vta[:20].T, vtb[:20].T))

    n_ev = len(eval_spks)
    p1 = rng.integers(0, n_ev, size=2000)
    p2 = (p1 + rng.integers(1, n_ev, size=2000)) % n_ev
    grass_rows: list[dict[str, Any]] = []
    print(f"\nA_nuis(r) (eval_spks={n_ev}, video_split_spks={len(split_pairs)}):")
    print(f"{'r':<4} | {'Rand':<8} | {'Cross PT':<10} | {'Cross Euc':<10} | {'Within Split':<12} | {'PT/Rand'}")
    for r in (1, 3, 5, 10, 20):
        rb = r / (D - 1)
        pt_m = float(
            np.mean([np.sum((Vt_pt[a][:, :r].T @ Vt_pt[b][:, :r]) ** 2) / r for a, b in zip(p1, p2, strict=True)])
        )
        eu_m = float(
            np.mean([np.sum((Vt_eu[a][:, :r].T @ Vt_eu[b][:, :r]) ** 2) / r for a, b in zip(p1, p2, strict=True)])
        )
        ws_m = float(np.mean([np.sum((va[:, :r].T @ vb[:, :r]) ** 2) / r for va, vb in split_pairs]))
        ratio = pt_m / rb
        print(f"{r:<4} | {rb:<8.4f} | {pt_m:<10.4f} | {eu_m:<10.4f} | {ws_m:<12.4f} | {ratio:.2f}x")
        grass_rows.append(
            {
                "r": r,
                "random": round(rb, 4),
                "cross_spk_pt": round(pt_m, 4),
                "cross_spk_euc": round(eu_m, 4),
                "within_spk_video_split": round(ws_m, 4),
                "pt_over_random": round(ratio, 2),
            }
        )

    _, _, Vt_glob = np.linalg.svd(all_pt - all_pt.mean(0, keepdims=True), full_matrices=False)
    global_cap_rows: list[dict[str, Any]] = []
    print("\nIndividual speaker tangent variance captured by global shared top-m PCs:")
    for m in (10, 32, 64, 96, 128):
        Um = Vt_glob[:m].T
        fracs = [
            float(np.sum(((trans_by_spk[c] - trans_by_spk[c].mean(0, keepdims=True)) @ Um) ** 2))
            / max(float(np.sum((trans_by_spk[c] - trans_by_spk[c].mean(0, keepdims=True)) ** 2)), 1e-12)
            for c in eval_spks
        ]
        cap_pct = float(np.mean(fracs) * 100.0)
        rand_pct = m / (D - 1) * 100.0
        print(f"  top-{m:<3d}: {cap_pct:5.2f}% (random={rand_pct:5.2f}%, ratio={cap_pct / rand_pct:.2f}x)")
        global_cap_rows.append(
            {
                "m": m,
                "captured_pct": round(cap_pct, 2),
                "random_pct": round(rand_pct, 2),
                "ratio": round(cap_pct / rand_pct, 2),
            }
        )

    elapsed = round(time.time() - t0, 1)
    print(f"\nElapsed: {elapsed:.1f}s")
    return {
        "embed_dir": str(embed_dir),
        "elapsed_seconds": elapsed,
        "part0_real_geometry": {
            "num_speakers": int(N_spk),
            "dim": int(D),
            "classifier_W_mean_norm": w_mean_norm,
            "classifier_W_spec": w_spec,
            "emp_means_mean_norm": mu_mean_norm,
            "emp_means_spec": mu_spec,
            "cos_W_mu_median": cos_w_mu,
        },
        "part1_conic": {
            "emp_means": conic_mu,
            "classifier_W": conic_w,
        },
        "part2_pacmap_fig5": pacmap_rows,
        "part3_nuisance_alignment": {
            "pt_max_orth_err": max_orth,
            "pt_max_norm_diff": max_ndiff,
            "pooled_pt_spec": pt_spec,
            "pooled_euc_spec": eu_spec,
            "grassmann_alignment": grass_rows,
            "global_shared_pc_capture": global_cap_rows,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Conic Extrapolation Angle & Nuisance Subspace Diagnostics")
    parser.add_argument("--embed-dir", type=Path, default=DEFAULT_EMBED_DIR)
    parser.add_argument("--pacmap-dir", type=Path, default=DEFAULT_PACMAP_DIR)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--out-md", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--k-nn", type=int, default=32)
    parser.add_argument("--active-var-cutoff", type=float, default=0.99)
    parser.add_argument("--temper-alpha", type=float, default=0.7)
    parser.add_argument("--n-global-queries", type=int, default=30)
    parser.add_argument("--n-local-queries", type=int, default=100)
    args = parser.parse_args()

    pacmap_dir = args.pacmap_dir if args.pacmap_dir and args.pacmap_dir.is_dir() else None
    report = run_diagnostics(
        args.embed_dir,
        pacmap_dir,
        seed=args.seed,
        k_nn=args.k_nn,
        active_var_cutoff=args.active_var_cutoff,
        temper_alpha=args.temper_alpha,
        n_global_queries=args.n_global_queries,
        n_local_queries=args.n_local_queries,
    )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2))
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(format_markdown_report(report))


if __name__ == "__main__":
    main()
