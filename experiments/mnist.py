"""E2: variant MNIST.

Usage:
    python -m experiments.mnist --data-root data/torchvision --cache data/cache \
        --out results/e2.jsonl --methods ours,ours_synw,betavae,causalvae,mcl --seeds 0,1,2,3,4
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mmcrl.baselines import MCL, BetaVAE, CausalVAE, JointDecoder, JointEncoder  # noqa: E402
from mmcrl.data_mnist import TRUE_GRAPH, make_variant_mnist  # noqa: E402
from mmcrl.graphs import lower_mask  # noqa: E402
from mmcrl.metrics import blockwise_assignment, graph_metrics, mcc, r2_matched, rotation_floor  # noqa: E402
from mmcrl.model import MultimodalCRL, SCMPrior  # noqa: E402
from mmcrl.nets import ConvDecoder, ConvEncoder  # noqa: E402
from mmcrl.graphs import cross_mask  # noqa: E402
from mmcrl.train import fit  # noqa: E402

CH = [3, 1]
DZ, DETA = [2, 2], [8, 8]
WEIGHTS = {  # (a_rec, a_ind, a_sp)
    "paper": (10.0, 1e-5, 2.0),       # App. F.2, MNIST
    "synthetic": (10.0, 1e-2, 1.0),   # App. F.2, synthetic
    "kl1": (10.0, 1.0, 1.0),          # diagnostic: prior weighted like a beta=1 ELBO at sigma^2=0.05
}


def build(method, weights="paper", reduction="dataset", n_train=None):
    if method == "ours":
        a_rec, a_ind, a_sp = WEIGHTS[weights]
        enc = [ConvEncoder(CH[m], 2 * (DZ[m] + DETA[m])) for m in range(2)]
        dec = [ConvDecoder(DZ[m] + DETA[m], CH[m]) for m in range(2)]
        D = sum(DZ)
        prior = SCMPrior(D, lower_mask(D), cross=cross_mask(DZ))
        model = MultimodalCRL(enc, dec, DZ, DETA, prior, a_rec, a_ind, a_sp, reduction)
        model.n_train = n_train
        return model
    d_lat = sum(DZ) + sum(DETA)
    if method in ("betavae", "causalvae"):
        enc = JointEncoder([ConvEncoder(CH[m], 256) for m in range(2)], 512, 2 * d_lat, 256)
        dec = JointDecoder(d_lat, [ConvDecoder(d_lat, CH[m]) for m in range(2)])
        if method == "betavae":
            return BetaVAE(enc, dec, d_lat, beta=4.0)
        return CausalVAE(enc, dec, d_lat)
    if method == "mcl":
        return MCL([ConvEncoder(CH[m], DZ[m] + DETA[m]) for m in range(2)])
    raise ValueError(method)


def run(seed, method, weights, args, device):
    t0 = time.time()
    data = make_variant_mnist(args.data_root, seed=seed, n=args.n, device=device, cache_dir=args.cache)
    xs = [x.to(device) for x in data["xs"]]
    tr, va, te = (data["split"][k] for k in ("train", "val", "test"))
    best = None
    vals = []
    for r in range(args.restarts):
        torch.manual_seed(seed * 100 + r)
        model = build(method, weights, args.reduction, len(tr)).to(device)
        model, hist = fit(model, xs, tr, va, lr=args.lr, batch_size=args.batch_size,
                          max_epochs=args.max_epochs, patience=args.patience,
                          warmup=args.warmup if method == "ours" else 0, step_size=50,
                          seed=seed * 100 + r)
        vals.append(hist["best_val"])
        if best is None or hist["best_val"] < best[1]["best_val"]:
            best = (model, hist)
    model, hist = best
    z_true = data["z"][te]
    xte = [x[te] for x in xs]
    res = {"seed": seed, "method": method, "weights": weights if method == "ours" else None,
           "reduction": args.reduction, "restart_val": vals,
           "hist": {k: hist[k] for k in ("best_val", "epochs", "epoch_best", "seconds")}}
    with torch.no_grad():
        if method == "ours":
            z_hat = np.concatenate([model.embed([x[b:b + 500] for x in xte])[0] for b in range(0, len(te), 500)])
            eta_hat = np.concatenate([model.embed([x[b:b + 500] for x in xte])[1] for b in range(0, len(te), 500)])
            res["mcc_z"], assign = mcc(z_true, z_hat)
            res["r2_z"], _ = r2_matched(z_true, z_hat, assign)
            res["mcc_pos_z"], ap = mcc(z_true[:, [0, 2]], z_hat)
            res["r2_pos_z"], _ = r2_matched(z_true[:, [0, 2]], z_hat, ap)
            codes = np.concatenate([z_hat, eta_hat], 1)
            res["mcc_rot_est"] = rotation_floor(z_true, z_hat, DZ)
            ba = blockwise_assignment(z_true, z_hat, [2, 2], DZ)
            res.update(graph_metrics(TRUE_GRAPH, model.prior.graph(), ba, [2, 2]))
            res["edge_probs"] = model.prior.edge_probs().detach().cpu().numpy().round(3).tolist()
        else:
            codes = np.concatenate([model.codes([x[b:b + 500] for x in xte]) for b in range(0, len(te), 500)])
        res["mcc_all"], assign = mcc(z_true, codes)
        res["r2_all"], _ = r2_matched(z_true, codes, assign)
        res["mcc_pos_all"], ap = mcc(z_true[:, [0, 2]], codes)
        res["r2_pos_all"], _ = r2_matched(z_true[:, [0, 2]], codes, ap)
    res["mcc_floor_true"] = rotation_floor(z_true, z_true, [2, 2])
    res["seconds"] = time.time() - t0
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data/torchvision")
    ap.add_argument("--cache", default="data/cache")
    ap.add_argument("--out", default="results/e2.jsonl")
    ap.add_argument("--methods", default="ours,ours_synw,betavae,causalvae,mcl")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--restarts", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--max-epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--reduction", default="dataset")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    for seed in map(int, args.seeds.split(",")):
        for m in args.methods.split(","):
            if m == "ours_synw":
                method, weights = "ours", "synthetic"
            elif m.startswith("ours_"):
                method, weights = "ours", m[len("ours_"):]
            else:
                method, weights = m, "paper"
            try:
                res = run(seed, method, weights, args, device)
            except Exception:
                res = {"seed": seed, "method": m, "error": traceback.format_exc()}
            res["tag"] = m
            with open(args.out, "a") as f:
                f.write(json.dumps(res) + "\n")
            print(m, seed, {k: round(v, 3) for k, v in res.items() if isinstance(v, float)},
                  res.get("error", "")[-300:], flush=True)


if __name__ == "__main__":
    main()
