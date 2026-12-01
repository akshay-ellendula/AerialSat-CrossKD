"""K-Means anchor optimization over NWPU VHR-10 ground-truth bounding boxes."""

import os
import torch

NWPU_ANCHOR_SIZES = ((45,), (72,), (109,), (199,), (287,))
NWPU_ANCHOR_RATIOS = ((0.9, 1.54, 2.9),) * 5


def kmeans_1d(data, k, max_iters=300, seed=42):
    """Run quantile-initialized 1D K-means clustering and return sorted centers."""
    torch.manual_seed(seed)
    sorted_d, _ = torch.sort(data)
    quantiles = torch.linspace(0.05, 0.95, k)
    centers = torch.tensor([sorted_d[int(q * len(sorted_d))].item() for q in quantiles])
    for _ in range(max_iters):
        dists = (data.unsqueeze(1) - centers.unsqueeze(0)).abs()
        labels = dists.argmin(dim=1)
        new_centers = torch.stack([
            data[labels == i].mean() if (labels == i).any() else centers[i]
            for i in range(k)
        ])
        if (new_centers - centers).abs().max() < 1e-4:
            break
        centers = new_centers
    order = centers.argsort()
    return centers[order], labels


def compute_kmeans_anchors(ann_dir, k_scales=5, k_ratios=3):
    """Compute optimal anchor sizes and aspect ratios from NWPU .txt annotations."""
    scales, ratios = [], []
    for fname in sorted(f for f in os.listdir(ann_dir) if f.endswith(".txt")):
        with open(os.path.join(ann_dir, fname), "r", encoding="utf-8") as f:
            for line in f:
                parts = line.replace("(", "").replace(")", "").strip().split(",")
                if len(parts) < 5:
                    continue
                x1, y1, x2, y2 = (float(v) for v in parts[:4])
                w, h = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
                scales.append((w * h) ** 0.5)
                ratios.append(h / w)
    scale_centers, _ = kmeans_1d(torch.tensor(scales), k=k_scales)
    ratio_centers, _ = kmeans_1d(torch.tensor(ratios), k=k_ratios)
    return tuple((round(s.item()),) for s in scale_centers), tuple(round(r.item(), 2) for r in ratio_centers)
