"""E3 analysis: direction, marker correspondence of cross-modal edges, stability.

For every fitted model we build the cross-modal adjacency C[i, j] between RNA
latent i and protein latent j (whatever the direction allowed by the order),
and marker loadings: Spearman correlations of each RNA latent with the marker
genes and of each protein latent with the matching marker proteins (63 pairs).
The correspondence score S[i, j] = |corr_k(L_rna[i, k], L_prot[j, k])| is high
when two latents load on the same gene-protein pairs.

Usage: python -m experiments.citeseq_analysis results/e3 > results/e3_summary.json
       python -m experiments.citeseq_analysis results/e3_long results/e3 > results/e3_long_summary.json
"""
from __future__ import annotations

import glob
import itertools
import json
import os
import sys

import numpy as np
from scipy.stats import rankdata, wilcoxon

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mmcrl.data_citeseq import marker_pairs_present  # noqa: E402

NAMED = [("CD4", "CD4"), ("CD8A", "CD8"), ("CD19", "CD19"), ("CD14", "CD14"),
         ("MS4A1", "CD20"), ("FCGR3A", "CD16"), ("NCAM1", "CD56"), ("CD3E", "CD3")]


def _rank(a):
    return np.apply_along_axis(rankdata, 0, a)


def spearman_block(A, B):
    A, B = _rank(A), _rank(B)
    A = (A - A.mean(0)) / (A.std(0) + 1e-12)
    B = (B - B.mean(0)) / (B.std(0) + 1e-12)
    return A.T @ B / len(A)


def auroc(scores, labels):
    labels = np.asarray(labels, bool)
    if labels.all() or (~labels).all():
        return float("nan")
    r = rankdata(scores)
    n1 = labels.sum()
    return float((r[labels].sum() - n1 * (n1 + 1) / 2) / (n1 * (~labels).sum()))


def _nanstat(f, vals):
    vals = [v for v in vals if v == v]
    return float(f(vals)) if vals else None


def cross_adjacency(P, order, k):
    G = P > 0.5
    if order == "rna_first":      # rows = protein latents, cols = RNA latents
        return G[k:, :k].T
    return G[k:, :k]               # prot_first: rows = RNA latents, cols = protein latents


def _find(name, dirs):
    for d in dirs:
        p = os.path.join(d, name)
        if d and os.path.exists(p):
            return p
    raise FileNotFoundError(f"{name} not found in {dirs}")


def load_runs(root, meta_dir=None):
    """Runs of every subdirectory of ``root``.  The test-set matrices (test_meta.npz,
    identical for all runs) are looked up in the subdirectory, then in ``root``,
    then in ``meta_dir``."""
    runs, meta, feats = [], None, None
    for sub in sorted(glob.glob(os.path.join(root, "*"))):
        log = os.path.join(sub, "runs.jsonl")
        if not os.path.exists(log):
            continue
        if meta is None:
            meta = np.load(_find("test_meta.npz", [sub, root, meta_dir]), allow_pickle=True)
            feats = json.load(open(_find("features.json", [sub, root, meta_dir])))
        for line in open(log):
            r = json.loads(line)
            r["npz"] = os.path.join(sub, r["tag"] + ".npz")
            runs.append(r)
    return runs, meta, feats


def analyse(root, meta_dir=None):
    runs, meta, feats = load_runs(root, meta_dir)
    genes, prots = feats["genes"], feats["proteins"]
    pairs = marker_pairs_present(genes, prots)
    gi = [genes.index(g) for g, _ in pairs]
    pi = [prots.index(p) for _, p in pairs]
    rna_m = meta["rna"][:, gi]
    prot_m = meta["prot"][:, pi]
    cell_types = meta["cell_type"]
    out = {"n_pairs": len(pairs), "runs": []}
    per = {}
    for r in runs:
        d = np.load(r["npz"], allow_pickle=True)
        z, P = d["z_test"], d["edge_probs"]
        k = r["dz"]
        C = cross_adjacency(P, r["order"], k)
        Lr = spearman_block(z[:, :k], rna_m)      # k x K
        Lp = spearman_block(z[:, k:], prot_m)     # k x K
        S = np.abs(np.corrcoef(np.concatenate([Lr, Lp]))[:k, k:])
        # cell-type label of each latent (largest |point-biserial| correlation)
        cts = sorted(set(cell_types))
        onehot = np.stack([(cell_types == c).astype(float) for c in cts], 1)
        Lct = np.abs(spearman_block(z, onehot))
        lat_ct = [cts[j] for j in Lct.argmax(1)]
        pair_edges = {}
        for (g, p), kk in zip(pairs, range(len(pairs))):
            i, j = int(np.abs(Lr[:, kk]).argmax()), int(np.abs(Lp[:, kk]).argmax())
            pair_edges[f"{g}/{p}"] = bool(C[i, j])
        rec = {
            "tag": r["tag"], "order": r["order"], "control": r["control"], "sp_mult": r["sp_mult"],
            "seed": r["seed"], "val_loss": r["val_loss"], "test_loss": r["test_loss"],
            "n_cross": int(C.sum()), "density": float(C.mean()),
            "auroc_corr": auroc(S.ravel(), C.ravel()),
            "mean_S_edges": float(S[C].mean()) if C.any() else float("nan"),
            "mean_S_non": float(S[~C].mean()) if (~C).any() else float("nan"),
            "frac_pairs_linked": float(np.mean(list(pair_edges.values()))),
            # fraction of marker pairs whose latents are linked, relative to the edge density
            "lift": float(np.mean(list(pair_edges.values())) / C.mean()) if C.any() else float("nan"),
            "named": {f"{g}/{p}": pair_edges.get(f"{g}/{p}") for g, p in NAMED},
            "pair_edges": pair_edges,
            "latent_celltype": lat_ct,
            "top_gene_per_rna_latent": [pairs[int(np.abs(Lr[i]).argmax())][0] for i in range(k)],
            "top_prot_per_prot_latent": [pairs[int(np.abs(Lp[j]).argmax())][1] for j in range(k)],
            "cross_adjacency": C.astype(int).tolist(),
            "p_mean_curve": r.get("p_mean_curve"),
            "epochs": r.get("epochs"),
        }
        out["runs"].append(rec)
        per.setdefault((r["order"], r["control"], r["sp_mult"]), []).append(rec)
    summ = {}
    for key, rs in per.items():
        name = f"{key[0]}|{key[1]}|sp{key[2]}"
        sets = [frozenset(k for k, v in x["pair_edges"].items() if v) for x in rs]
        jac = [len(a & b) / max(1, len(a | b)) for a, b in itertools.combinations(sets, 2)]
        named_freq = {n: float(np.mean([x["named"][n] for x in rs])) for n in rs[0]["named"]}
        summ[name] = {
            "n_runs": len(rs),
            "test_loss": [x["test_loss"] for x in sorted(rs, key=lambda x: x["seed"])],
            "n_cross_mean": float(np.mean([x["n_cross"] for x in rs])),
            "n_cross_sd": float(np.std([x["n_cross"] for x in rs])),
            "auroc_mean": _nanstat(np.nanmean, [x["auroc_corr"] for x in rs]),
            "auroc_sd": _nanstat(np.nanstd, [x["auroc_corr"] for x in rs]),
            "frac_pairs_linked_mean": float(np.mean([x["frac_pairs_linked"] for x in rs])),
            "lift_mean": float(np.nanmean([x["lift"] for x in rs])) if any(x["lift"] == x["lift"] for x in rs) else None,
            "val_loss": [x["val_loss"] for x in sorted(rs, key=lambda x: x["seed"])],
            "density_mean": float(np.mean([x["density"] for x in rs])),
            "jaccard_pair_edges_mean": float(np.mean(jac)) if jac else float("nan"),
            "named_link_freq": named_freq,
        }
    # paired direction test (same seeds, real pairing)
    a = {x["seed"]: x["test_loss"] for x in per.get(("rna_first", "none", 1.0), [])}
    b = {x["seed"]: x["test_loss"] for x in per.get(("prot_first", "none", 1.0), [])}
    common = sorted(set(a) & set(b))
    if common:
        diff = [a[s] - b[s] for s in common]
        summ["direction_test"] = {
            "seeds": common, "rna_first_minus_prot_first": diff,
            "mean_diff": float(np.mean(diff)),
            "wilcoxon_p": float(wilcoxon(diff).pvalue) if len(common) >= 5 and any(diff) else None,
        }
    out["summary"] = summ
    return out


if __name__ == "__main__":
    res = analyse(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
    print(json.dumps(res, indent=1))
