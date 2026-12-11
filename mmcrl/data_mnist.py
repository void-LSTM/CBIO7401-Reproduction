"""Variant MNIST (two image modalities linked by a sparse cross-modal edge).

Modality 1: coloured MNIST digit on a 3x32x32 canvas.
Modality 2: Fashion-MNIST item on a 1x32x32 canvas.

Latent SCM (index order h, a, v, g):
    h ~ U(-1, 1)                                 digit horizontal position
    a = 0.3 + 0.7 * sigmoid(2.5 h + 0.75 e_a)    digit opacity          (h -> a)
    v = tanh(1.5 h + 0.6 e_v)                    item vertical position (h -> v, cross-modal)
    g = 0.3 + 0.7 * sigmoid(-2.5 v + 0.75 e_g)   item grey level        (v -> g)
Modality-specific factors (eta): digit image and colour (R, G or B) for
modality 1, item image for modality 2.  Images are 16x16 crops placed on the
canvas with sub-pixel translations of up to +-8 pixels.
"""
from __future__ import annotations

import os

import numpy as np
import torch
from torch.nn import functional as F

TRUE_GRAPH = np.zeros((4, 4), dtype=bool)
TRUE_GRAPH[1, 0] = TRUE_GRAPH[2, 0] = TRUE_GRAPH[3, 2] = True
LATENT_NAMES = ["digit_x", "digit_opacity", "item_y", "item_grey"]


def _load(root):
    from torchvision import datasets
    mn = datasets.MNIST(root, train=True, download=True)
    fm = datasets.FashionMNIST(root, train=True, download=True)
    return mn.data.float() / 255.0, fm.data.float() / 255.0


def _place(img16, dx, dy, size=32):
    """Put 16x16 images at the canvas centre and translate by (dx, dy) pixels."""
    n = img16.shape[0]
    canvas = torch.zeros(n, img16.shape[1], size, size, device=img16.device)
    o = (size - 16) // 2
    canvas[:, :, o:o + 16, o:o + 16] = img16
    theta = torch.zeros(n, 2, 3, device=img16.device)
    theta[:, 0, 0] = theta[:, 1, 1] = 1.0
    theta[:, 0, 2] = -2.0 * dx / size
    theta[:, 1, 2] = -2.0 * dy / size
    grid = F.affine_grid(theta, canvas.shape, align_corners=False)
    return F.grid_sample(canvas, grid, align_corners=False, padding_mode="zeros")


def make_variant_mnist(root, seed=0, n=20000, device="cpu", cache_dir=None):
    path = None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        path = os.path.join(cache_dir, f"vmnist_seed{seed}_n{n}.pt")
        if os.path.exists(path):
            return torch.load(path, weights_only=False)
    rng = np.random.default_rng(2000 + seed)
    mn, fm = _load(root)
    di = rng.choice(len(mn), n, replace=False)
    fi = rng.choice(len(fm), n, replace=False)
    color = rng.integers(0, 3, n)
    e = rng.normal(size=(n, 3))
    h = rng.uniform(-1, 1, n)
    a = 0.3 + 0.7 / (1 + np.exp(-(2.5 * h + 0.75 * e[:, 0])))
    v = np.tanh(1.5 * h + 0.6 * e[:, 1])
    g = 0.3 + 0.7 / (1 + np.exp(-(-2.5 * v + 0.75 * e[:, 2])))
    z = np.stack([h, a, v, g], 1).astype(np.float32)

    def small(x):
        return F.interpolate(x[:, None], size=(16, 16), mode="area")

    out1, out2 = [], []
    for k in range(0, n, 2000):
        sl = slice(k, k + 2000)
        d16 = small(mn[di[sl]]).to(device)  # area downsampling on CPU (MPS lacks it)
        f16 = small(fm[fi[sl]]).to(device)
        hh = torch.as_tensor(h[sl], dtype=torch.float32, device=device)
        vv = torch.as_tensor(v[sl], dtype=torch.float32, device=device)
        d = _place(d16, 8 * hh, torch.zeros_like(hh)) * torch.as_tensor(a[sl], dtype=torch.float32, device=device)[:, None, None, None]
        rgb = torch.zeros(d.shape[0], 3, 32, 32, device=device)
        rgb[torch.arange(d.shape[0]), torch.as_tensor(color[sl], device=device)] = d[:, 0]
        f = _place(f16, torch.zeros_like(vv), 8 * vv) * torch.as_tensor(g[sl], dtype=torch.float32, device=device)[:, None, None, None]
        out1.append(rgb.cpu())
        out2.append(f.cpu())
    x1, x2 = torch.cat(out1), torch.cat(out2)
    perm = rng.permutation(n)
    n_tr, n_va = int(0.8 * n), int(0.1 * n)
    data = {"xs": [x1, x2], "z": z, "color": color, "digit_idx": di, "item_idx": fi,
            "split": {"train": perm[:n_tr], "val": perm[n_tr:n_tr + n_va], "test": perm[n_tr + n_va:]}}
    if path:
        torch.save(data, path)
    return data
