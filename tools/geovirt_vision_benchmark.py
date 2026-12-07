"""Stage 2 Fine-Grained Vision Benchmark for GeoVirt (Table 2: CUB-200-2011 / Stanford Cars-196).

Designed for 0-Delta-SU execution on Kaggle T4 (or any single CUDA GPU).
Tests the exact same GeoVirt mathematical primitives (PPCA subspace placement k=32, non-singular when N < D;
online EMA empirical class mean mu_y warmed up from epoch 1; smooth Riemannian parallel transport; decoupled
Partial Virtual FC) on standard zero-shot fine-grained metric learning splits:
  - CUB-200-2011: classes 1..100 train (N=100 < D=512), classes 101..200 unseen test
  - Cars-196    : classes 1..98  train (N=98  < D=512), classes 99..196  unseen test

Supported arms (--arms, comma-separated):
  - base             : Pure AM-Softmax
  - center_loss      : Sniper Point 1 control (pure spherical contraction toward EMA mu_y, no virtual classes)
  - memvir           : Shared AM-Softmax with Goldilocks PPCA virtual prototypes as extra negatives only
  - feature_transfer : CVPR 2019 Euclidean residual shift unit(w_c + (x - mu_y)), detached
  - geovirt_euc_grad : Euclidean residual shift WITH encoder gradient (isolates Riemannian vs Euclidean geometry)
  - geovirt_detached : GeoVirt PPCA + Riemannian Parallel Transport, gradient cut
  - geovirt          : Full GeoVirt (PPCA k=32 + EMA mu_y + Differentiable Riemannian Parallel Transport + Partial Virtual FC)

Example (Kaggle T4, ~15-25 min per arm on CUB-200):
  python tools/geovirt_vision_benchmark.py \
      --dataset cub200 --data-root /kaggle/input/cub2002011/CUB_200_2011 \
      --arms base,center_loss,memvir,feature_transfer,geovirt_detached,geovirt \
      --seeds 42,43,44 --epochs 40 --start-epoch 10 --out /kaggle/working/geovirt_cub200
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

# Reuse production GeoVirt geometry if running inside the CAARMA repo; self-contained fallback for standalone Kaggle upload.
ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT):
    if (_p / "caarma").is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

EPS = 1e-7


def log_map(base: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    c = (y * base).sum(1, keepdim=True)
    t = y - c * base
    n = torch.sqrt((t * t).sum(1, keepdim=True) + EPS * EPS)
    return t * (torch.atan2(n, c) / n)


def exp_map(base: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    n = torch.sqrt((v * v).sum(1, keepdim=True) + EPS * EPS)
    return torch.cos(n) * base + torch.sin(n) * (v / n)


def transport(v: torch.Tensor, p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    return v - ((v * q).sum(1, keepdim=True) / (1.0 + (p * q).sum(1, keepdim=True)).clamp(min=EPS)) * (p + q)


@torch.no_grad()
def fit_ppca_subspace(real: torch.Tensor, k: int) -> Dict[str, torch.Tensor]:
    """Top-k PCA + isotropic PPCA orthogonal residual (strictly non-singular even when N < D, e.g., 100 < 512)."""
    real = real.detach().float()
    n, dim = real.shape
    k = min(int(k), max(1, n // 4) if n >= 8 else max(1, n - 1), dim - 1)
    mean = real.mean(0)
    centered = real - mean
    cov = centered.t() @ centered / max(1, n - 1)
    cov = 0.5 * (cov + cov.t())
    eigvals, eigvecs = torch.linalg.eigh(cov)
    eigvals = eigvals.flip(0).clamp(min=0.0)
    eigvecs = eigvecs.flip(1)
    basis = eigvecs[:, :k]
    pc_std = eigvals[:k].clamp(min=1e-6).sqrt()
    resid_iso_std = eigvals[k:].mean().clamp(min=1e-6).sqrt()
    return {"mean": mean, "basis": basis, "pc_std": pc_std, "resid_iso_std": resid_iso_std}


@torch.no_grad()
def draw_goldilocks_bank(real: torch.Tensor, k: int, bank_size: int, band: Tuple[float, float],
                         seed: int, max_mult: int = 20) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Draw virtual prototypes inside real training classes' LOO nearest-neighbor Goldilocks annulus."""
    device = real.device
    real = F.normalize(real.detach().float(), dim=1)
    sub = fit_ppca_subspace(real, k)
    sim = real @ real.t()
    sim.fill_diagonal_(-2.0)
    loo_near = sim.max(1).values
    low, high = torch.quantile(loo_near, torch.tensor(band, device=device)).tolist()
    g = torch.Generator(device=device).manual_seed(seed)
    kept = []
    drawn = 0
    chunk = max(1024, min(4096, bank_size))
    while sum(len(x) for x in kept) < bank_size and drawn < bank_size * max_mult:
        z_k = torch.randn((chunk, sub["basis"].shape[1]), device=device, generator=g)
        principal = sub["mean"] + (z_k * sub["pc_std"]) @ sub["basis"].t()
        eps = torch.randn((chunk, real.shape[1]), device=device, generator=g)
        eps_perp = eps - (eps @ sub["basis"]) @ sub["basis"].t()
        cand = F.normalize(principal + sub["resid_iso_std"] * eps_perp, dim=1)
        drawn += chunk
        near = (cand @ real.t()).max(1).values
        ok = cand[(near >= low) & (near <= high)]
        if len(ok):
            kept.append(ok)
    bank = torch.cat(kept, dim=0)[:bank_size] if kept else real.new_zeros((0, real.shape[1]))
    stats = {
        "bank_accepted": int(len(bank)),
        "bank_drawn": int(drawn),
        "accept_rate": float(len(bank) / max(1, drawn)),
        "loo_low": float(low),
        "loo_high": float(high),
        "loo_median": float(loo_near.median().item()),
    }
    return bank, stats


# ------------------------------------------------------------------ Datasets (CUB-200-2011 / Stanford Cars-196)
class ListDataset(Dataset):
    def __init__(self, items: List[Tuple[Path, int]], transform):
        self.items = items
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        path, label = self.items[idx]
        with Image.open(path) as img:
            img = img.convert("RGB")
        return self.transform(img), label


def load_cub200(root: Path) -> Tuple[List[Tuple[Path, int]], List[Tuple[Path, int]], int]:
    """Standard zero-shot split: classes 1..100 train (labels 0..99), classes 101..200 unseen test (labels 0..99)."""
    if (root / "CUB_200_2011").is_dir():
        root = root / "CUB_200_2011"
    img_dir = root / "images"
    images_txt = root / "images.txt"
    labels_txt = root / "image_class_labels.txt"
    if images_txt.is_file() and labels_txt.is_file():
        id_to_rel = {}
        for line in images_txt.read_text().splitlines():
            idx_s, rel = line.strip().split(maxsplit=1)
            id_to_rel[int(idx_s)] = rel
        train_items, test_items = [], []
        for line in labels_txt.read_text().splitlines():
            idx_s, cls_s = line.strip().split()
            cls = int(cls_s)
            path = img_dir / id_to_rel[int(idx_s)]
            if cls <= 100:
                train_items.append((path, cls - 1))
            else:
                test_items.append((path, cls - 101))
        return train_items, test_items, 100
    # Fallback: sorted class directories under root/images or root
    base = img_dir if img_dir.is_dir() else root
    class_dirs = sorted([d for d in base.iterdir() if d.is_dir()])
    if len(class_dirs) != 200:
        raise FileNotFoundError(f"Could not find CUB-200-2011 files under {root}")
    train_items, test_items = [], []
    for c_idx, c_dir in enumerate(class_dirs):
        imgs = sorted([p for p in c_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
        for p in imgs:
            if c_idx < 100:
                train_items.append((p, c_idx))
            else:
                test_items.append((p, c_idx - 100))
    return train_items, test_items, 100


def load_cars196(root: Path) -> Tuple[List[Tuple[Path, int]], List[Tuple[Path, int]], int]:
    """Standard zero-shot open-set split: classes 1..98 train (labels 0..97), classes 99..196 unseen test.

    Always reads from a local mounted directory (never triggers the broken Stanford web download).
    Supports both official ``cars_annos.mat`` layout and Kaggle folder layouts (``car_data/car_data/{train,test}``).
    """
    annos = root / "cars_annos.mat"
    if not annos.is_file() and (root / "devkit" / "cars_annos.mat").is_file():
        annos = root / "devkit" / "cars_annos.mat"
    if annos.is_file():
        from scipy.io import loadmat

        mat = loadmat(str(annos))["annotations"][0]
        train_items, test_items = [], []
        for entry in mat:
            rel = str(entry[0][0])
            cls = int(entry[5][0][0])  # 1..196
            path = root / rel
            if cls <= 98:
                train_items.append((path, cls - 1))
            else:
                test_items.append((path, cls - 99))
        return train_items, test_items, 98

    # Fallback for Kaggle Stanford Cars mirrors unpacked as train/<class_name> + test/<class_name>
    base = root / "car_data" / "car_data" if (root / "car_data" / "car_data").is_dir() else root
    if (base / "train").is_dir() and (base / "test").is_dir():
        class_names = sorted({d.name for d in (base / "train").iterdir() if d.is_dir()})
        if len(class_names) != 196:
            raise FileNotFoundError(f"Expected 196 class folders under {base}/train, found {len(class_names)}")
        train_items, test_items = [], []
        for c_idx, cname in enumerate(class_names):
            for split in ("train", "test"):
                cdir = base / split / cname
                if not cdir.is_dir():
                    continue
                for p in sorted(cdir.iterdir()):
                    if p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                        continue
                    if c_idx < 98:
                        train_items.append((p, c_idx))
                    else:
                        test_items.append((p, c_idx - 98))
        return train_items, test_items, 98

    raise FileNotFoundError(
        f"Expected cars_annos.mat or car_data/{{train,test}} under {root}. "
        "Mount a local/Kaggle Stanford Cars dataset rather than using torchvision download."
    )


# ------------------------------------------------------------------ Model & AM-Softmax
class ResNet50Embedding(nn.Module):
    def __init__(self, emb_dim: int = 512, freeze_bn: bool = True):
        super().__init__()
        backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        in_features = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.head = nn.Linear(in_features, emb_dim)
        nn.init.kaiming_normal_(self.head.weight, mode="fan_out")
        nn.init.zeros_(self.head.bias)
        self.freeze_bn = freeze_bn

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and self.freeze_bn:
            for m in self.backbone.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.head(self.backbone(x)), dim=1)


def am_softmax_logits(x: torch.Tensor, w: torch.Tensor, labels: torch.Tensor,
                      margin: float, scale: float) -> torch.Tensor:
    x_n = F.normalize(x.float(), dim=1)
    w_n = F.normalize(w.float(), dim=0)
    cos = x_n @ w_n
    delta = torch.zeros_like(cos).scatter_(1, labels.view(-1, 1), margin)
    return scale * (cos - delta)


@torch.no_grad()
def evaluate_retrieval(model: nn.Module, loader: DataLoader, device: torch.device,
                       compute_nmi: bool = False) -> Dict[str, float]:
    model.eval()
    embs, lbls = [], []
    for imgs, y in loader:
        embs.append(model(imgs.to(device, non_blocking=True)).float())
        lbls.append(y.to(device))
    X = F.normalize(torch.cat(embs, dim=0), dim=1)
    Y = torch.cat(lbls, dim=0)
    sim = X @ X.t()
    sim.fill_diagonal_(-2.0)
    top8 = sim.topk(8, dim=1).indices
    top8_y = Y[top8]
    matches = top8_y == Y[:, None]
    metrics = {f"R@{k}": float(matches[:, :k].any(dim=1).float().mean().item() * 100.0) for k in (1, 2, 4, 8)}
    # Also measure test unseen intra-class cosine (diagnostic)
    uniq, inv = Y.unique(return_inverse=True)
    sums = torch.zeros(len(uniq), X.shape[1], device=device)
    sums.index_add_(0, inv, X)
    means = F.normalize(sums, dim=1)
    metrics["test_intra_cos"] = float((X * means[inv]).sum(1).mean().item())
    # Unseen test effective rank (open-set collapse diagnostic)
    Xc = X - X.mean(dim=0, keepdim=True)
    svals = torch.linalg.svdvals(Xc)
    eig = (svals * svals).clamp(min=0.0)
    eig = eig[eig > 1e-12]
    p = eig / eig.sum()
    metrics["test_erank"] = float(torch.exp(-(p * torch.log(p)).sum()).item())
    if compute_nmi:
        try:
            from sklearn.cluster import KMeans
            from sklearn.metrics.cluster import normalized_mutual_info_score

            pred = KMeans(n_clusters=int(len(uniq)), n_init=5, random_state=0).fit_predict(X.cpu().numpy())
            metrics["NMI"] = float(normalized_mutual_info_score(Y.cpu().numpy(), pred) * 100.0)
        except Exception:
            pass
    return metrics


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_one(arm: str, seed: int, train_items, test_items, num_classes: int, args, device: torch.device) -> dict:
    seed_all(seed)
    tf_train = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.16, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    tf_eval = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    train_loader = DataLoader(ListDataset(train_items, tf_train), batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=True, drop_last=True)
    test_loader = DataLoader(ListDataset(test_items, tf_eval), batch_size=args.batch_size, shuffle=False,
                             num_workers=args.workers, pin_memory=True)

    model = ResNet50Embedding(emb_dim=args.emb_dim, freeze_bn=not args.unfreeze_bn).to(device)
    W = nn.Parameter(torch.randn(args.emb_dim, num_classes, device=device))
    nn.init.xavier_normal_(W)
    opt = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": args.lr},
        {"params": model.head.parameters(), "lr": args.lr * 10.0},
        {"params": [W], "lr": args.lr * 10.0},
    ], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)

    # Online EMA empirical class means mu_y: continuously warmed up from epoch 1 (Sniper Point 4!)
    ema_means = torch.zeros(num_classes, args.emb_dim, device=device)
    ema_seen = torch.zeros(num_classes, dtype=torch.bool, device=device)

    bank = None
    bank_stats = {}
    cur_neg_classes = int(args.neg_classes)
    history = []
    t0 = time.time()

    for epoch in range(args.epochs):
        freeze_backbone = epoch < args.warmup_freeze_epochs
        for p in model.backbone.parameters():
            p.requires_grad = not freeze_backbone
        model.train()
        active_virtual = arm in {
            "memvir",
            "feature_transfer",
            "geovirt_euc_grad",
            "geovirt_detached",
            "geovirt",
            "decoupled_euc_grad",
            "decoupled_geovirt_detached",
            "decoupled_geovirt",
        } and epoch >= args.start_epoch
        decoupled = arm.startswith("decoupled_")
        if active_virtual and (bank is None or (epoch - args.start_epoch) % args.refresh_every == 0):
            bank, bank_stats = draw_goldilocks_bank(
                W.detach().t(), k=args.subspace_dim, bank_size=args.bank_size,
                band=(0.05, 0.95), seed=seed * 1000 + epoch,
            )

        real_cos_acc, syn_cos_acc, neg_ratio_acc, k_act_acc, n_steps = 0.0, 0.0, 0.0, 0.0, 0
        g_epoch = torch.Generator(device=device).manual_seed(seed * 10007 + epoch)

        for imgs, labels in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                x = model(imgs)
            x_f = F.normalize(x.float(), dim=1)

            if active_virtual and bank is not None and len(bank) >= args.pos_classes:
                perm = torch.randperm(len(bank), device=device, generator=g_epoch)
                chosen = perm[: args.pos_classes]
                n_neg_use = min(cur_neg_classes, max(0, len(bank) - args.pos_classes))
                neg = perm[args.pos_classes : args.pos_classes + n_neg_use]
                active_v = torch.cat([bank[chosen], bank[neg]], dim=0)  # (K_active, D)
                weights_all = torch.cat([W, active_v.t().to(W.dtype)], dim=1)
                if decoupled:
                    # Decoupled: real samples see ONLY real-class denominator (eliminating MemVir over-compression)
                    real_logits = am_softmax_logits(x_f, W, labels, args.margin, args.scale)
                else:
                    real_logits = am_softmax_logits(x_f, weights_all, labels, args.margin, args.scale)
                loss_real = F.cross_entropy(real_logits, labels)

                # Monitor real-sample neg/pos sum weight ratio & optionally auto-calibrate K_active into [0.15x, 0.30x]
                with torch.no_grad():
                    pos_c = (x_f * F.normalize(W.t(), dim=1)[labels]).sum(1)
                    v_cos = x_f @ active_v.t()
                    neg_ratio = torch.exp((args.scale * (v_cos - (pos_c - args.margin)[:, None])).clamp(-40, 40)).sum(1)
                    med_neg = float(neg_ratio.median().item())
                    neg_ratio_acc += med_neg
                    k_act_acc += float(len(active_v))
                    if args.auto_k_active and med_neg > 0.0:
                        w_single = med_neg / max(1, len(active_v))
                        desired = int(round(args.target_neg_pos / max(w_single, 1e-12))) - args.pos_classes
                        max_allowed = min(args.max_neg_classes, max(0, len(bank) - args.pos_classes))
                        cur_neg_classes = max(64, min(max_allowed, desired))

                if arm == "memvir":
                    loss = loss_real
                else:
                    valid_idx = torch.nonzero(ema_seen[labels], as_tuple=False).squeeze(1)
                    if len(valid_idx) >= 2:
                        n_syn = len(chosen) * args.samples_per_class
                        src_pick = valid_idx[torch.randint(0, len(valid_idx), (n_syn,), device=device, generator=g_epoch)]
                        src_y = labels[src_pick]
                        src_x = x_f[src_pick]
                        src_mu = F.normalize(ema_means[src_y].detach(), dim=1)
                        if arm in {"feature_transfer", "geovirt_detached", "decoupled_geovirt_detached"}:
                            src_x = src_x.detach()
                        syn_labels = torch.arange(len(chosen), device=device).repeat_interleave(args.samples_per_class)
                        dst_w = bank[chosen][syn_labels]
                        if arm in {"feature_transfer", "geovirt_euc_grad", "decoupled_euc_grad"}:
                            syn_x = F.normalize(dst_w + (src_x - src_mu), dim=1)
                        else:
                            v = log_map(src_mu, src_x)
                            syn_x = exp_map(dst_w, transport(v, src_mu, dst_w))
                        syn_logits = am_softmax_logits(syn_x, weights_all, syn_labels + num_classes, args.margin, args.scale)
                        loss_syn = F.cross_entropy(syn_logits, syn_labels + num_classes)
                        loss = loss_real + args.syn_weight * loss_syn
                        with torch.no_grad():
                            syn_cos_acc += float((syn_x.detach() * dst_w).sum(1).mean().item())
                    else:
                        loss = loss_real
            else:
                real_logits = am_softmax_logits(x_f, W, labels, args.margin, args.scale)
                loss = F.cross_entropy(real_logits, labels)
                if arm in {"center_loss", "center_loss_low", "center_loss_high"} and epoch >= args.start_epoch:
                    valid = ema_seen[labels]
                    if valid.any():
                        if arm == "center_loss_low":
                            c_w = args.center_low_weight
                        elif arm == "center_loss_high":
                            c_w = args.center_high_weight
                        else:
                            c_w = args.syn_weight
                        c_loss = (1.0 - (x_f[valid] * ema_means[labels[valid]].detach()).sum(1)).mean()
                        loss = loss + c_w * c_loss

            with torch.no_grad():
                valid_cos = ema_seen[labels]
                if valid_cos.any():
                    real_cos_acc += float((x_f.detach()[valid_cos] * ema_means[labels[valid_cos]]).sum(1).mean().item())

            loss.backward()
            opt.step()

            # Continuous EMA update of empirical class means mu_y from epoch 0 onward
            with torch.no_grad():
                uniq, inv = labels.unique(return_inverse=True)
                sums = torch.zeros(len(uniq), args.emb_dim, device=device)
                sums.index_add_(0, inv, x_f.detach())
                b_means = F.normalize(sums, dim=1)
                m = args.ema_momentum
                updated = torch.where(
                    ema_seen[uniq][:, None],
                    F.normalize(m * ema_means[uniq] + (1.0 - m) * b_means, dim=1),
                    b_means,
                )
                ema_means[uniq] = updated
                ema_seen[uniq] = True
            n_steps += 1

        sched.step()
        if (epoch + 1) % args.eval_every == 0 or (epoch + 1) >= args.epochs - 2:
            ev = evaluate_retrieval(model, test_loader, device, compute_nmi=(epoch + 1 == args.epochs and args.eval_nmi))
            row = {
                "epoch": epoch + 1,
                **ev,
                "train_real_intra_cos": real_cos_acc / max(1, n_steps),
                "train_syn_intra_cos": syn_cos_acc / max(1, n_steps),
                "train_neg_pos_sum_median": neg_ratio_acc / max(1, n_steps),
                "train_k_active_mean": k_act_acc / max(1, n_steps),
                **({k: v for k, v in bank_stats.items()} if bank_stats else {}),
            }
            history.append(row)
            print(
                f"[{args.dataset} | {arm:24s} | s={seed} | ep={epoch+1:02d}] "
                f"R@1={ev['R@1']:.2f} R@2={ev['R@2']:.2f} erank={ev['test_erank']:.1f} "
                f"test_intra={ev['test_intra_cos']:.3f} "
                f"train_intra(r/s)={row['train_real_intra_cos']:.3f}/{row['train_syn_intra_cos']:.3f} "
                f"k_act={row['train_k_active_mean']:.0f} neg/pos={row['train_neg_pos_sum_median']:.3f}",
                flush=True,
            )

    last3 = [h["R@1"] for h in history[-3:]]
    best = max(history, key=lambda h: h["R@1"])
    return {
        "arm": arm,
        "seed": seed,
        "seconds": round(time.time() - t0, 1),
        "last_epoch": history[-1],
        "last3_mean_R1": float(np.mean(last3)),
        "best_epoch_R1": float(best["R@1"]),
        "best_epoch": int(best["epoch"]),
        "history": history,
    }


def main():
    parser = argparse.ArgumentParser(description="GeoVirt Stage 2 Vision Benchmark (CUB-200 / Cars-196).")
    parser.add_argument("--dataset", choices=("cub200", "cars196"), default="cub200")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arms", type=str, default="base,center_loss,memvir,feature_transfer,geovirt_detached,geovirt")
    parser.add_argument("--seeds", type=str, default="42,43,44")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--start-epoch", type=int, default=10)
    parser.add_argument("--refresh-every", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--emb-dim", type=int, default=512)
    parser.add_argument("--subspace-dim", type=int, default=32)
    parser.add_argument("--bank-size", type=int, default=4096)
    parser.add_argument("--pos-classes", type=int, default=32)
    parser.add_argument("--neg-classes", type=int, default=512)
    parser.add_argument("--auto-k-active", action="store_true",
                        help="Dynamically adjust active negative virtual classes so neg/pos stays near --target-neg-pos")
    parser.add_argument("--target-neg-pos", type=float, default=0.22)
    parser.add_argument("--max-neg-classes", type=int, default=8192)
    parser.add_argument("--warmup-freeze-epochs", type=int, default=0,
                        help="Freeze pretrained backbone for N initial epochs while head and W align")
    parser.add_argument("--samples-per-class", type=int, default=2)
    parser.add_argument("--syn-weight", type=float, default=0.1)
    parser.add_argument("--center-low-weight", type=float, default=0.5)
    parser.add_argument("--center-high-weight", type=float, default=4.0)
    parser.add_argument("--margin", type=float, default=0.2)
    parser.add_argument("--scale", type=float, default=30.0)
    parser.add_argument("--ema-momentum", type=float, default=0.9)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--eval-nmi", action="store_true")
    parser.add_argument("--unfreeze-bn", action="store_true")
    parser.add_argument("--allow-cpu", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available() and not args.allow_cpu:
        raise SystemExit("GPU required (Kaggle T4 or cluster GPU); pass --allow-cpu only for debugging")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)

    train_items, test_items, num_classes = load_cub200(args.data_root) if args.dataset == "cub200" else load_cars196(args.data_root)
    print(f"Loaded {args.dataset}: {len(train_items)} train / {len(test_items)} test images, {num_classes} train classes", flush=True)

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    runs = []
    for arm in arms:
        for seed in seeds:
            run_file = args.out / f"{args.dataset}_{arm}_seed{seed}.json"
            if run_file.is_file():
                res = json.loads(run_file.read_text())
                print(f"[RESUME] Skipping completed {args.dataset} | {arm} | seed={seed} (last R@1={res['last_epoch']['R@1']:.2f})", flush=True)
            else:
                res = run_one(arm, seed, train_items, test_items, num_classes, args, device)
                run_file.write_text(json.dumps(res, indent=2))
            runs.append(res)

    # Aggregate Mean +/- Std per arm (last-epoch R@1 and last-3-epoch mean R@1)
    summary = {}
    for arm in arms:
        sub = [r for r in runs if r["arm"] == arm]
        last_r1 = [r["last_epoch"]["R@1"] for r in sub]
        last3_r1 = [r["last3_mean_R1"] for r in sub]
        last_erank = [r["last_epoch"]["test_erank"] for r in sub]
        last_tr_ic = [r["last_epoch"]["train_real_intra_cos"] for r in sub]
        last_te_ic = [r["last_epoch"]["test_intra_cos"] for r in sub]
        summary[arm] = {
            "seeds": seeds,
            "last_R1_mean": float(np.mean(last_r1)),
            "last_R1_std": float(np.std(last_r1)),
            "last3_R1_mean": float(np.mean(last3_r1)),
            "last3_R1_std": float(np.std(last3_r1)),
            "test_erank_mean": float(np.mean(last_erank)),
            "train_intra_cos_mean": float(np.mean(last_tr_ic)),
            "test_intra_cos_mean": float(np.mean(last_te_ic)),
        }
    report = {"dataset": args.dataset, "args": {k: str(v) for k, v in vars(args).items()}, "summary": summary, "runs": runs}
    (args.out / f"{args.dataset}_summary.json").write_text(json.dumps(report, indent=2))
    print("\n=== TABLE 2 SUMMARY (Last-Epoch R@1 Mean +/- Std | erank | intra_cos) ===")
    for arm, s in summary.items():
        print(
            f"{arm:24s} | last R@1 = {s['last_R1_mean']:.2f} +/- {s['last_R1_std']:.2f} "
            f"| last3 = {s['last3_R1_mean']:.2f} | erank = {s['test_erank_mean']:.1f} "
            f"| tr_ic = {s['train_intra_cos_mean']:.3f} | te_ic = {s['test_intra_cos_mean']:.3f}"
        )


if __name__ == "__main__":
    main()
