"""Bone-marrow CITE-seq (GEO GSE194122, NeurIPS 2021 multimodal benchmark).

RNA: library-size normalised log1p counts of highly variable genes (marker
genes forced in), z-scored per gene and clipped at +-10.
Protein (ADT): the dataset's normalised ADT values, z-scored per protein;
isotype controls are dropped.
"""
from __future__ import annotations

import os

import numpy as np

# Gene symbol -> ADT name for marker pairs (gene and the protein it encodes).
MARKER_PAIRS = {
    "CD4": "CD4", "CD8A": "CD8", "CD19": "CD19", "CD14": "CD14", "FCGR3A": "CD16",
    "MS4A1": "CD20", "NCAM1": "CD56", "CD3E": "CD3", "IL7R": "CD127", "ITGAX": "CD11c",
    "CD38": "CD38", "CD34": "CD34", "HLA-DRA": "HLA-DR", "KLRB1": "CD161", "CD27": "CD27",
    "CCR7": "CD197", "SELL": "CD62L", "IL2RA": "CD25", "CD7": "CD7", "CD2": "CD2",
    "CD5": "CD5", "CD33": "CD33", "CD36": "CD36", "CD69": "CD69", "CD86": "CD86",
    "ITGAM": "CD11b", "CD1C": "CD1c", "FCER1A": "FceRIa", "CD22": "CD22", "CD24": "CD24",
    "CD44": "CD44", "CD9": "CD9", "CD28": "CD28", "CD40": "CD40", "CD58": "CD58",
    "CD81": "CD81", "CD83": "CD83", "CD95": "CD95", "FAS": "CD95", "PTPRC": "CD45",
    "TFRC": "CD71", "KIT": "CD117", "FLT3": "CD135", "CD79B": "CD79b", "ITGA2B": "CD41",
    "CD72": "CD72", "CD99": "CD99", "CD63": "CD63", "CD48": "CD48", "CD52": "CD52",
    "CD226": "CD226", "TIGIT": "TIGIT", "PDCD1": "CD279", "CTLA4": "CD152", "CD274": "CD274",
    "LAMP1": "CD107a", "ENTPD1": "CD39", "NT5E": "CD73", "CD101": "CD101", "CR2": "CD21",
    "CD200": "CD200", "IL3RA": "CD123", "CLEC4C": "CD303", "KLRD1": "CD94", "KLRG1": "KLRG1",
    "CX3CR1": "CX3CR1", "CCR4": "CD194", "CCR5": "CD195", "CCR6": "CD196", "CXCR3": "CD183",
    "CXCR4": "CD184", "CXCR5": "CD185", "CD163": "CD163", "MRC1": "CD206", "ITGB7": "integrinB7",
    "CD1D": "CD1d", "CD45RA": "CD45RA",
}


def _dense(X):
    return np.asarray(X.todense()) if hasattr(X, "todense") else np.asarray(X)


def load_citeseq(path, cache=None, batches=None, n_hvg=2000, max_cells=None, seed=0):
    if cache and os.path.exists(cache):
        d = np.load(cache, allow_pickle=True)
        return {k: d[k] for k in d.files}
    import anndata as ad

    A = ad.read_h5ad(path)
    if batches:
        A = A[A.obs["batch"].isin(batches)].copy()
    rng = np.random.default_rng(seed)
    if max_cells and A.n_obs > max_cells:
        A = A[np.sort(rng.choice(A.n_obs, max_cells, replace=False))].copy()
    ft = A.var["feature_types"].astype(str).values
    gex = A[:, ft == "GEX"]
    adt = A[:, ft == "ADT"]
    # RNA: normalise raw counts, log1p, select HVGs by variance of log expression
    counts = _dense(gex.layers["counts"]).astype(np.float32)
    lib = counts.sum(1, keepdims=True)
    logx = np.log1p(counts / np.maximum(lib, 1) * 1e4)
    genes = gex.var_names.astype(str).values
    expressed = (counts > 0).mean(0) >= 0.01
    var = logx.var(0) * expressed
    order = np.argsort(-var)
    keep = list(order[:n_hvg])
    gidx = {g: i for i, g in enumerate(genes)}
    prots_all = adt.var_names.astype(str).values
    for g, p in MARKER_PAIRS.items():
        if g in gidx and p in set(prots_all) and gidx[g] not in keep and expressed[gidx[g]]:
            keep.append(gidx[g])
    keep = np.array(sorted(keep))
    rna = logx[:, keep]
    rna = np.clip((rna - rna.mean(0)) / (rna.std(0) + 1e-6), -10, 10).astype(np.float32)
    # Protein: dataset-normalised ADT, drop isotype controls
    pmask = np.array(["sotype" not in p for p in prots_all])
    prot = _dense(adt.X)[:, pmask].astype(np.float32)
    prot = np.clip((prot - prot.mean(0)) / (prot.std(0) + 1e-6), -10, 10).astype(np.float32)
    n = A.n_obs
    perm = rng.permutation(n)
    n_tr, n_va = int(0.8 * n), int(0.1 * n)
    out = {
        "rna": rna, "prot": prot, "genes": genes[keep], "proteins": prots_all[pmask],
        "cell_type": A.obs["cell_type"].astype(str).values,
        "batch": A.obs["batch"].astype(str).values,
        "train": perm[:n_tr], "val": perm[n_tr:n_tr + n_va], "test": perm[n_tr + n_va:],
    }
    if cache:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        np.savez_compressed(cache, **out)
    return out


def marker_pairs_present(genes, proteins):
    gs, ps = set(map(str, genes)), set(map(str, proteins))
    return [(g, p) for g, p in MARKER_PAIRS.items() if g in gs and p in ps]
