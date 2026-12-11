"""Simulation experiments (E1 cases, sparsity ablation, diagnostics, E4).

Each run is described by a JSON-able config dict and produces one JSON line.

Usage:
    python -m experiments.sim --grid e1 --out results/e1.jsonl --workers 12
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
import traceback
from multiprocessing import Pool

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mmcrl.baselines import MCL, BetaVAE, CausalVAE, JointDecoder, JointEncoder  # noqa: E402
from mmcrl.data_synthetic import make_sim  # noqa: E402
from mmcrl.graphs import check_condition_43, realised_sparsity  # noqa: E402
from mmcrl.metrics import blockwise_assignment, graph_metrics, mcc, r2_matched, rotation_floor  # noqa: E402
from mmcrl.model import build_mlp_model  # noqa: E402
from mmcrl.nets import mlp  # noqa: E402
from mmcrl.train import fit  # noqa: E402

DEFAULTS = dict(
    exp="e1", case="case1", seed=0, method="ours", sparsity=0.5, graph="random", noise="gaussian",
    n=10000, restarts=3, a_rec=10.0, a_ind=1e-2, a_sp=1.0, reduction="dataset", warmup=30,
    gate_init=2.0, sparsity_scope="all", fixed_graph=False, dz_model=None, deta_model=None,
    lr=1e-3, batch_size=256, max_epochs=1000, patience=20, h_dim=64, beta=4.0, d_eta=1,
)


def build(cfg, data):
    dims = data.dims
    M = len(dims)
    dz = cfg["dz_model"] or list(dims)
    if isinstance(dz, int):
        dz = [dz] * M
    deta = cfg["deta_model"] or [data.d_eta] * M
    if isinstance(deta, int):
        deta = [deta] * M
    d_x = data.xs[0].shape[1]
    method = cfg["method"]
    if method == "ours":
        fg = data.G if cfg["fixed_graph"] else None
        return build_mlp_model(d_x, dz, deta, h_dim=cfg["h_dim"], a_rec=cfg["a_rec"],
                               a_ind=cfg["a_ind"], a_sp=cfg["a_sp"], reduction=cfg["reduction"],
                               fixed_graph=fg, gate_init=cfg["gate_init"],
                               sparsity_scope=cfg["sparsity_scope"])
    d_lat = sum(dz) + sum(deta)
    if method in ("betavae", "causalvae"):
        feats = [mlp(d_x, cfg["h_dim"], cfg["h_dim"], n_hidden=1) for _ in range(M)]
        enc = JointEncoder(feats, M * cfg["h_dim"], 2 * d_lat, cfg["h_dim"])
        dec = JointDecoder(d_lat, [mlp(d_lat, d_x, cfg["h_dim"]) for _ in range(M)])
        if method == "betavae":
            return BetaVAE(enc, dec, d_lat, beta=cfg["beta"], a_rec=cfg["a_rec"])
        return CausalVAE(enc, dec, d_lat, a_rec=cfg["a_rec"])
    if method == "mcl":
        if M != 2:
            return None
        k = dz[0] + deta[0]
        return MCL([mlp(d_x, k, cfg["h_dim"]) for _ in range(M)])
    raise ValueError(method)


def run_one(cfg):
    cfg = {**DEFAULTS, **cfg}
    torch.set_num_threads(1)
    t0 = time.time()
    data = make_sim(cfg["case"], seed=cfg["seed"], n=cfg["n"], sparsity=cfg["sparsity"],
                    noise=cfg["noise"], d_eta=cfg["d_eta"], graph=cfg["graph"])
    xs = [torch.from_numpy(x) for x in data.xs]
    tr, va, te = data.split["train"], data.split["val"], data.split["test"]
    res = {"cfg": cfg, "n_edges_true": int(data.G.sum())}
    res["sparsity_realised"] = float(realised_sparsity(data.G, data.dims))
    res["condition_43"] = bool(check_condition_43(data.G, data.dims)[0])
    best = None
    for r in range(cfg["restarts"]):
        torch.manual_seed(cfg["seed"] * 100 + r)
        model = build(cfg, data)
        if hasattr(model, "n_train"):
            model.n_train = len(tr)
        if model is None:
            res["skipped"] = "method not applicable"
            return res
        model, hist = fit(model, xs, tr, va, lr=cfg["lr"], batch_size=cfg["batch_size"],
                          max_epochs=cfg["max_epochs"], patience=cfg["patience"],
                          warmup=cfg["warmup"] if cfg["method"] == "ours" else 0,
                          seed=cfg["seed"] * 100 + r)
        if best is None or hist["best_val"] < best[1]["best_val"]:
            best = (model, hist)
        res.setdefault("restart_val", []).append(hist["best_val"])
    model, hist = best
    res["hist"] = {k: hist[k] for k in ("best_val", "epochs", "epoch_best", "seconds")}
    xte = [x[te] for x in xs]
    z_true = data.z[te]
    res["mcc_floor_true"] = rotation_floor(z_true, z_true, data.dims)
    if cfg["method"] == "ours":
        z_hat, eta_hat = model.embed(xte)
        res["mcc_z"], assign = mcc(z_true, z_hat)
        res["mcc_z_spearman"], _ = mcc(z_true, z_hat, "spearman")
        res["mcc_all"], assign_all = mcc(z_true, np.concatenate([z_hat, eta_hat], 1))
        res["r2_z"], _ = r2_matched(z_true, z_hat, assign)
        res["r2_all"], _ = r2_matched(z_true, np.concatenate([z_hat, eta_hat], 1), assign_all)
        dz = model.dz
        res["mcc_rot_est"] = rotation_floor(z_true, z_hat, dz)
        if list(dz) == list(data.dims):
            ba = blockwise_assignment(z_true, z_hat, data.dims, dz)
            res.update(graph_metrics(data.G, model.prior.graph(), ba, data.dims))
            res["mcc_z_blockwise"] = float(np.mean([abs(np.corrcoef(z_true[:, i], z_hat[:, j])[0, 1])
                                                    for i, j in enumerate(ba)]))
        res["edge_probs"] = model.prior.edge_probs().detach().numpy().round(3).tolist()
    else:
        codes = model.codes(xte)
        res["mcc_all"], assign = mcc(z_true, codes)
        res["mcc_all_spearman"], _ = mcc(z_true, codes, "spearman")
        res["r2_all"], _ = r2_matched(z_true, codes, assign)
    res["seconds"] = time.time() - t0
    return res


def _safe(cfg):
    try:
        return run_one(cfg)
    except Exception:  # keep the grid running; record the failure
        return {"cfg": {**DEFAULTS, **cfg}, "error": traceback.format_exc()}


SEEDS = range(5)


def grid(name):
    g = []
    if name == "e1":
        for case, seed, method in itertools.product(["case1", "case2", "case3"], SEEDS,
                                                    ["ours", "betavae", "causalvae", "mcl"]):
            g.append(dict(exp="e1", case=case, seed=seed, method=method))
    elif name == "ablation":
        for sp, seed, method in itertools.product([0.0, 0.25, 0.5, 0.75], SEEDS,
                                                  ["ours", "betavae", "causalvae", "mcl"]):
            g.append(dict(exp="ablation", case="case1", seed=seed, method=method, sparsity=sp,
                          graph="nested"))
        for sp, seed in itertools.product([0.0, 0.25, 0.5, 0.75], SEEDS):
            g.append(dict(exp="ablation", variant="no_eta", case="case1", seed=seed, method="ours",
                          sparsity=sp, graph="nested", d_eta=0))
    elif name == "diag":
        variants = {
            "fixed_true_graph": dict(fixed_graph=True),
            "no_sparsity": dict(a_sp=0.0),
            "reduction_sum": dict(reduction="sum"),
            "reduction_mean": dict(reduction="mean"),
            "sparsity_cross_only": dict(sparsity_scope="cross"),
            "kl_weight_0.1": dict(a_ind=0.1),
            "laplace_noise": dict(noise="laplace"),
            "no_eta_data": dict(d_eta=0),
            "single_restart": dict(restarts=1),
        }
        for (vname, v), case, seed in itertools.product(variants.items(), ["case1", "case2"], SEEDS):
            g.append(dict(exp="diag", variant=vname, case=case, seed=seed, method="ours", **v))
    elif name == "e4":
        for case, dz, seed in itertools.product(["case1", "case2"], [1, 2, 3, 4, 5], SEEDS):
            if case == "case1" and dz == 5:
                continue
            if case == "case2" and dz == 1:
                continue
            g.append(dict(exp="e4", case=case, seed=seed, method="ours", dz_model=dz))
    elif name == "path":
        # sparsity path: per-edge price lambda = a_sp / (a_ind * n_train) = 0.0125 * a_sp nats
        for a_sp, seed in itertools.product([1.0, 4.0, 16.0, 64.0, 256.0], SEEDS):
            g.append(dict(exp="path", variant=f"asp{a_sp:g}", case="case1", seed=seed, method="ours",
                          a_sp=a_sp))
    elif name == "diag2":
        # data without modality-specific eta: is the gain over the rotation floor due to sparsity?
        variants = {"no_eta_no_sparsity": dict(d_eta=0, a_sp=0.0),
                    "no_eta_fixed_true_graph": dict(d_eta=0, fixed_graph=True)}
        for (vname, v), case, seed in itertools.product(variants.items(), ["case1", "case2"], SEEDS):
            g.append(dict(exp="diag", variant=vname, case=case, seed=seed, method="ours", **v))
    elif name == "smoke":
        g = [dict(exp="smoke", case="case1", seed=0, method=m, restarts=1, max_epochs=40)
             for m in ["ours", "betavae", "causalvae", "mcl"]]
    else:
        raise ValueError(name)
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--shard", type=str, default=None, help="i/n: run every n-th config from i")
    args = ap.parse_args()
    cfgs = grid(args.grid)
    if args.shard:
        i, n = map(int, args.shard.split("/"))
        cfgs = cfgs[i::n]
    done = set()
    if os.path.exists(args.out):
        with open(args.out) as f:
            for line in f:
                r = json.loads(line)
                if "error" not in r:
                    done.add(json.dumps({k: r["cfg"].get(k) for k in sorted(r["cfg"])}, sort_keys=True))
    todo = [c for c in cfgs if json.dumps({k: {**DEFAULTS, **c}.get(k) for k in sorted({**DEFAULTS, **c})},
                                          sort_keys=True) not in done]
    print(f"{len(cfgs)} configs, {len(todo)} to run", flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with Pool(args.workers) as pool, open(args.out, "a") as f:
        for k, res in enumerate(pool.imap_unordered(_safe, todo)):
            f.write(json.dumps(res) + "\n")
            f.flush()
            c = res["cfg"]
            msg = res.get("error", "").splitlines()[-1] if "error" in res else \
                f"mcc_z={res.get('mcc_z', float('nan')):.3f} mcc_all={res.get('mcc_all', float('nan')):.3f}"
            print(f"[{k + 1}/{len(todo)}] {c['exp']} {c['case']} s{c['seed']} {c['method']} "
                  f"{c.get('variant', '')} {msg}", flush=True)


if __name__ == "__main__":
    main()
