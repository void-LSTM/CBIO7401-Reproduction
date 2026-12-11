"""Synthetic multimodal data (E1 cases, sparsity ablation, E4).

Generative process per dataset
  z_i = f_i(Pa(z_i)) + sigma * eps_i,   eps_i ~ N(0, 1) (or Laplace)
  eta^(m) ~ N(0, I)
  x^(m) = g^(m)([z^(m), eta^(m)])  (3-layer MLP, LeakyReLU, random weights)
f_i is a random one-hidden-layer tanh MLP over the parents, rescaled to unit
variance; latents are standardised after generation.  Observations are
standardised per dimension using training-set statistics.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .graphs import block_slices, nested_ablation_graph, sample_graph

CASES = {
    # name: (latent dims per modality, observed dim per modality)
    "case1": ((2, 2), 15),
    "case2": ((3, 3), 20),
    "case3": ((2, 2, 2, 2), 15),
}


@dataclass
class SimData:
    xs: list            # list of (n, d_x) arrays, one per modality
    z: np.ndarray       # (n, D) true latents, modality blocks concatenated
    eta: np.ndarray     # (n, M * d_eta)
    G: np.ndarray       # (D, D) bool, G[i, j]: z_j -> z_i
    dims: tuple
    d_eta: int
    split: dict = field(default_factory=dict)  # name -> index array


def _random_mlp_fn(n_in, rng, hidden=16):
    W1 = rng.normal(size=(n_in, hidden)) * 1.5 / np.sqrt(max(n_in, 1))
    b1 = rng.uniform(-1, 1, size=hidden)
    W2 = rng.normal(size=(hidden,)) / np.sqrt(hidden)
    return lambda P: np.tanh(P @ W1 + b1) @ W2


def _ortho(n_in, n_out, rng):
    A = rng.normal(size=(max(n_in, n_out), max(n_in, n_out)))
    Q, _ = np.linalg.qr(A)
    return Q[:n_in, :n_out] * np.sqrt(max(n_in, n_out) / n_in)


def _mixing(n_in, d_x, rng):
    Ws = [_ortho(n_in, d_x, rng), _ortho(d_x, d_x, rng), _ortho(d_x, d_x, rng)]
    bs = [rng.normal(scale=0.1, size=d_x) for _ in range(3)]

    def g(u):
        h = u
        for k, (W, b) in enumerate(zip(Ws, bs)):
            h = h @ W + b
            if k < 2:
                h = np.where(h > 0, h, 0.2 * h)
        return h

    return g


def sample_latents(G, n, rng, noise="gaussian", sigma=0.5):
    D = G.shape[0]
    z = np.zeros((n, D))
    for i in range(D):  # index order is a topological order (G lower triangular)
        pa = np.flatnonzero(G[i])
        e = rng.normal(size=n) if noise == "gaussian" else rng.laplace(scale=1 / np.sqrt(2), size=n)
        if len(pa):
            f = _random_mlp_fn(len(pa), rng)(z[:, pa])
            f = (f - f.mean()) / (f.std() + 1e-8)
            zi = f + sigma * e
        else:
            zi = e
        z[:, i] = (zi - zi.mean()) / zi.std()
    return z


def make_sim(case="case1", seed=0, n=10000, sparsity=0.5, noise="gaussian", d_eta=1,
             graph="random", d_x=None, sigma=0.5):
    """Build one simulated dataset.

    graph: "random" (resampled until Condition 4.3 holds), "random_any"
    (no condition check) or "nested" (Case 1 ablation graphs).
    """
    dims, dx_default = CASES[case]
    d_x = d_x or dx_default
    rng = np.random.default_rng(1000 + seed)
    if graph == "nested":
        G = nested_ablation_graph(sparsity)
    else:
        G = sample_graph(dims, sparsity, rng, require_condition=(graph == "random"))
    z = sample_latents(G, n, rng, noise=noise, sigma=sigma)
    M = len(dims)
    eta = rng.normal(size=(n, M * d_eta))
    xs = []
    for m, s in enumerate(block_slices(dims)):
        u = np.concatenate([z[:, s], eta[:, m * d_eta:(m + 1) * d_eta]], 1)
        xs.append(_mixing(u.shape[1], d_x, rng)(u))
    perm = rng.permutation(n)
    n_tr, n_va = int(0.8 * n), int(0.1 * n)
    split = {"train": perm[:n_tr], "val": perm[n_tr:n_tr + n_va], "test": perm[n_tr + n_va:]}
    for m in range(M):
        mu = xs[m][split["train"]].mean(0)
        sd = xs[m][split["train"]].std(0) + 1e-8
        xs[m] = ((xs[m] - mu) / sd).astype(np.float32)
    return SimData(xs=xs, z=z.astype(np.float32), eta=eta.astype(np.float32), G=G,
                   dims=dims, d_eta=d_eta, split=split)
