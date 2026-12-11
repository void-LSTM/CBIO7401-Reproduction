"""Evaluation metrics: MCC, R^2 and graph recovery."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata

from .graphs import block_slices, cross_mask, shd


def _corr_matrix(a, b):
    a = (a - a.mean(0)) / (a.std(0) + 1e-12)
    b = (b - b.mean(0)) / (b.std(0) + 1e-12)
    return a.T @ b / a.shape[0]


def abs_corr(z_true, z_hat, method="pearson"):
    if method == "spearman":
        z_true = np.apply_along_axis(rankdata, 0, z_true)
        z_hat = np.apply_along_axis(rankdata, 0, z_hat)
    return np.abs(_corr_matrix(z_true, z_hat))


def mcc(z_true, z_hat, method="pearson"):
    """Mean of matched |correlation| after linear sum assignment.

    z_hat may have more columns than z_true (each true latent is matched to a
    distinct estimated code).  Returns (mcc, assignment) with
    assignment[i] = column of z_hat matched to true latent i.
    """
    C = abs_corr(z_true, z_hat, method)
    C = np.nan_to_num(C)
    r, c = linear_sum_assignment(-C)
    assign = np.full(z_true.shape[1], -1)
    assign[r] = c
    return float(C[r, c].sum() / z_true.shape[1]), assign


def blockwise_assignment(z_true, z_hat, dims_true, dims_hat):
    """Match latents within each modality (used to align estimated graphs)."""
    st, sh = block_slices(dims_true), block_slices(dims_hat)
    assign = np.full(sum(dims_true), -1)
    for a, b in zip(st, sh):
        C = np.nan_to_num(abs_corr(z_true[:, a], z_hat[:, b]))
        r, c = linear_sum_assignment(-C)
        assign[a.start + r] = b.start + c
    return assign


def r2_matched(z_true, z_hat, assign, degree=3, seed=0):
    """R^2 of a cubic polynomial regression of each true latent on its matched code.

    Fitted on a random half of the evaluation samples and scored on the other half.
    """
    n = z_true.shape[0]
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    fit, ev = idx[: n // 2], idx[n // 2:]
    scores = []
    for i, j in enumerate(assign):
        if j < 0:
            scores.append(0.0)
            continue
        u = z_hat[:, j]
        u = (u - u[fit].mean()) / (u[fit].std() + 1e-12)
        X = np.stack([u ** k for k in range(degree + 1)], 1)
        coef, *_ = np.linalg.lstsq(X[fit], z_true[fit, i], rcond=None)
        pred = X[ev] @ coef
        y = z_true[ev, i]
        scores.append(1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    return float(np.mean(scores)), scores


def graph_metrics(G_true, A_est, assign, dims):
    """Permute the estimated graph into the true latent order and compare.

    A_est[i, j] = True means an estimated edge z_hat_j -> z_hat_i.
    assign[i] = estimated index matched to true latent i (block-wise).
    """
    P = np.asarray(A_est, bool)[np.ix_(assign, assign)]
    cm = cross_mask(dims)
    G = np.asarray(G_true, bool)
    return {
        "shd_cross": shd(G, P, cm),
        "shd_all": shd(G, P),
        "n_edges_cross_est": int((P & cm).sum()),
        "n_edges_cross_true": int((G & cm).sum()),
        "n_edges_all_est": int(P.sum()),
    }


def _whiten(u):
    u = u - u.mean(0)
    cov = np.cov(u, rowvar=False).reshape(u.shape[1], u.shape[1])
    w, V = np.linalg.eigh(cov + 1e-9 * np.eye(len(cov)))
    return u @ V @ np.diag(w ** -0.5) @ V.T


def _haar(d, rng):
    Q, R = np.linalg.qr(rng.normal(size=(d, d)))
    return Q * np.sign(np.diag(R))


def rotation_floor(z_true, z_ref, dims_ref, n_rot=50, seed=0):
    """MCC of z_true against Haar-random rotations of the whitened blocks of z_ref.

    With z_ref = z_true this is the MCC of a representation that recovers every
    modality's latent subspace exactly but in an arbitrary orthonormal basis
    (block identifiability only).  With z_ref = z_hat it is the MCC the
    estimated subspaces would give without the learned within-block basis.
    """
    rng = np.random.default_rng(seed)
    blocks = [_whiten(z_ref[:, s]) for s in block_slices(dims_ref)]
    vals = []
    for _ in range(n_rot):
        rot = np.concatenate([b @ _haar(b.shape[1], rng) for b in blocks], 1)
        vals.append(mcc(z_true, rot)[0])
    return float(np.mean(vals))
