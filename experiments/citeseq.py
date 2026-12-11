"""E3: bone-marrow CITE-seq (RNA + surface protein).

The estimator's lower-triangular mask fixes the causal order, so the edge
direction cannot be learned inside one model.  We therefore fit both orders
(RNA latents first, i.e. RNA -> protein edges only; and protein first) and
compare held-out objectives, plus a negative control in which the protein
profiles are shuffled across cells (no true cross-modal link).

Usage:
    python -m experiments.citeseq --h5ad data/citeseq/...h5ad --out results/e3
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mmcrl.data_citeseq import load_citeseq  # noqa: E402
from mmcrl.model import build_mlp_model  # noqa: E402
from mmcrl.train import evaluate_loss, fit  # noqa: E402

WEIGHTS = {"paper": (1.0, 1e-1, 1e-2)}  # (a_rec, a_ind, a_sp), App. F.2 real data


def run(cfg, data, outdir, device):
    t0 = time.time()
    rna, prot = data["rna"], data["prot"]
    if cfg["control"] == "shuffled":
        rng = np.random.default_rng(10_000 + cfg["seed"])
        prot = prot[rng.permutation(len(prot))]
    mods = [rna, prot] if cfg["order"] == "rna_first" else [prot, rna]
    xs = [torch.from_numpy(m).to(device) for m in mods]
    tr, va, te = data["train"], data["val"], data["test"]
    a_rec, a_ind, a_sp = WEIGHTS["paper"]
    a_sp *= cfg["sp_mult"]
    dz, deta = [cfg["dz"]] * 2, [cfg["deta"]] * 2
    best = None
    vals = []
    for r in range(cfg["restarts"]):
        torch.manual_seed(cfg["seed"] * 100 + r)
        model = build_mlp_model([m.shape[1] for m in mods], dz, deta, h_dim=256, a_rec=a_rec,
                                a_ind=a_ind, a_sp=a_sp, reduction=cfg["reduction"]).to(device)
        model.n_train = len(tr)
        model, hist = fit(model, xs, tr, va, lr=1e-3, batch_size=256, max_epochs=cfg["max_epochs"],
                          patience=20, warmup=20, step_size=100, seed=cfg["seed"] * 100 + r,
                          min_epochs=cfg.get("min_epochs", 0))
        vals.append(hist["best_val"])
        if best is None or hist["best_val"] < best[1]["best_val"]:
            best = (model, hist)
    model, hist = best
    test_loss = evaluate_loss(model, xs, te, 256)
    model.eval()
    with torch.no_grad():
        zs, etas = [], []
        for b in range(0, len(te), 2000):
            z, eta = model.embed([x[te[b:b + 2000]] for x in xs])
            zs.append(z)
            etas.append(eta)
        z, eta = np.concatenate(zs), np.concatenate(etas)
    if cfg["order"] == "prot_first":  # store latents as [RNA block, protein block]
        z = np.concatenate([z[:, dz[0]:], z[:, :dz[0]]], 1)
    P = model.prior.edge_probs().detach().cpu().numpy()
    tag = f"{cfg['order']}_{cfg['control']}_sp{cfg['sp_mult']}_s{cfg['seed']}"
    np.savez_compressed(os.path.join(outdir, f"{tag}.npz"), z_test=z, eta_test=eta, edge_probs=P,
                        order=cfg["order"])
    res = {**cfg, "tag": tag, "val_loss": hist["best_val"], "test_loss": test_loss,
           "restart_val": vals, "epochs": hist["epochs"], "epoch_best": hist["epoch_best"],
           "p_mean_curve": hist["p_mean"], "seconds": time.time() - t0}
    D = sum(dz)
    G = P > 0.5
    res["n_cross_edges"] = int(G[dz[0]:, :dz[0]].sum())
    res["n_intra_edges"] = int(G[:dz[0], :dz[0]].sum() + G[dz[0]:, dz[0]:].sum())
    res["n_edges_total"] = int(G.sum())
    res["D"] = D
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5ad", required=True)
    ap.add_argument("--cache", default="data/citeseq/processed.npz")
    ap.add_argument("--out", default="results/e3")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--batches", default="")
    ap.add_argument("--max-cells", type=int, default=0)
    ap.add_argument("--restarts", type=int, default=3)
    ap.add_argument("--max-epochs", type=int, default=500)
    ap.add_argument("--min-epochs", type=int, default=100,
                    help="no early stopping before this epoch (the validation loss plateaus "
                         "before the edge gates have moved from their initial value)")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--dz", type=int, default=8)
    ap.add_argument("--deta", type=int, default=8)
    ap.add_argument("--reduction", default="mean")
    ap.add_argument("--grid", default="main")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.threads:
        torch.set_num_threads(args.threads)
    os.makedirs(args.out, exist_ok=True)
    data = load_citeseq(args.h5ad, cache=args.cache,
                        batches=[b for b in args.batches.split(",") if b] or None,
                        max_cells=args.max_cells or None)
    with open(os.path.join(args.out, "features.json"), "w") as f:
        json.dump({"genes": list(map(str, data["genes"])), "proteins": list(map(str, data["proteins"])),
                   "n_cells": int(len(data["rna"]))}, f)
    np.savez_compressed(os.path.join(args.out, "test_meta.npz"), cell_type=data["cell_type"][data["test"]],
                        batch=data["batch"][data["test"]], rna=data["rna"][data["test"]],
                        prot=data["prot"][data["test"]])
    seeds = [int(s) for s in args.seeds.split(",")]
    cfgs = []
    base = dict(restarts=args.restarts, max_epochs=args.max_epochs, min_epochs=args.min_epochs,
                dz=args.dz, deta=args.deta,
                reduction=args.reduction, sp_mult=1.0, control="none")
    if args.grid in ("main", "all"):
        cfgs += [dict(base, order=o, seed=s) for o in ("rna_first", "prot_first") for s in seeds]
        cfgs += [dict(base, order="rna_first", seed=s, control="shuffled") for s in seeds]
    if args.grid == "rna_only":  # training-length check (run with --min-epochs 200)
        cfgs += [dict(base, order="rna_first", seed=s) for s in seeds]
    if args.grid in ("path", "all"):
        cfgs += [dict(base, order="rna_first", seed=s, sp_mult=m) for m in (0.1, 10.0, 100.0)
                 for s in seeds[:3]]
    done = set()
    log = os.path.join(args.out, "runs.jsonl")
    if os.path.exists(log):
        done = {json.loads(line)["tag"] for line in open(log)}
    for cfg in cfgs:
        tag = f"{cfg['order']}_{cfg['control']}_sp{cfg['sp_mult']}_s{cfg['seed']}"
        if tag in done:
            continue
        res = run(cfg, data, args.out, device)
        with open(log, "a") as f:
            f.write(json.dumps(res) + "\n")
        print(json.dumps({k: res[k] for k in ("tag", "val_loss", "test_loss", "n_cross_edges",
                                              "n_intra_edges", "epochs", "seconds")}), flush=True)


if __name__ == "__main__":
    main()
