"""Latent causal graphs for the multimodal simulations.

Conventions
-----------
Latents of all modalities are concatenated in modality order, so modality m
occupies the index block ``blocks[m]``.  A graph is a boolean ``D x D`` matrix
``G`` with ``G[i, j] = True`` meaning an edge ``z_j -> z_i`` (row = child).
Every graph we generate is strictly lower triangular in this order, which is
the same causal order that the estimator's lower-triangular mask assumes.
"""
from __future__ import annotations

import itertools
from functools import lru_cache

import numpy as np


def block_slices(dims):
    out, start = [], 0
    for d in dims:
        out.append(slice(start, start + d))
        start += d
    return out


def cross_mask(dims):
    """Boolean D x D mask of entries that belong to cross-modal blocks."""
    D = sum(dims)
    m = np.zeros((D, D), dtype=bool)
    sl = block_slices(dims)
    for a, sa in enumerate(sl):
        for b, sb in enumerate(sl):
            if a != b:
                m[sa, sb] = True
    return m


def lower_mask(D):
    return np.tril(np.ones((D, D), dtype=bool), k=-1)


def intra_chain(dims):
    """Within each modality: z_1 -> z_2 -> ... -> z_d (a chain)."""
    D = sum(dims)
    G = np.zeros((D, D), dtype=bool)
    for s in block_slices(dims):
        idx = list(range(s.start, s.stop))
        for a, b in zip(idx[:-1], idx[1:]):
            G[b, a] = True
    return G


def cross_candidates(dims):
    """All admissible cross-modal edges (source block earlier than target block)."""
    sl = block_slices(dims)
    cand = []
    for tgt in range(len(dims)):
        for src in range(tgt):
            for i in range(sl[tgt].start, sl[tgt].stop):
                for j in range(sl[src].start, sl[src].stop):
                    cand.append((i, j))
    return cand


def n_edges_for_ratio(n_candidates, sparsity):
    """Sparsity ratio = fraction of candidate cross-modal links that are absent."""
    return max(1, int(np.floor((1.0 - sparsity) * n_candidates + 0.5)))


# --------------------------------------------------------------------------
# Numerical check of Condition 4.3 (cross-modal structural sparsity)
# --------------------------------------------------------------------------
@lru_cache(maxsize=None)
def _invertible_patterns(d):
    """Support patterns of d x d matrices that are generically invertible."""
    perms = list(itertools.permutations(range(d)))
    pats = []
    for bits in range(1, 2 ** (d * d)):
        S = np.array([(bits >> k) & 1 for k in range(d * d)], dtype=bool).reshape(d, d)
        if any(all(S[i, p[i]] for i in range(d)) for p in perms):
            pats.append(S)
    return tuple(pats)


def _is_generalized_permutation(S):
    return S.sum() == S.shape[0] and (S.sum(0) == 1).all() and (S.sum(1) == 1).all()


def check_condition_43(G, dims, n_graph_draws=4, n_value_draws=2, rng=None, tol=1e-8):
    """Check Condition 4.3 for the support of a latent graph.

    For every block-diagonal T = diag(T_1..T_M) that is not a generalized
    permutation, the number of non-zeros in the cross-modal blocks of
    T^{-1} G T (union over several generic draws of the non-zero values of G,
    which mimics the Jacobian varying over the domain) must be strictly larger
    than in G.  T is enumerated over all generically invertible support
    patterns per block, with random values; we also try "tied" values for
    blocks with identical patterns.  Returns (ok, witness) where witness is a
    T pattern that violates the condition (None if ok).

    This is a numerical heuristic for the "for any T" in the condition: a
    violation is a certificate, a pass means no violating T was found.
    """
    rng = np.random.default_rng(0) if rng is None else rng
    G = np.asarray(G, dtype=bool)
    D = G.shape[0]
    sl = block_slices(dims)
    cm = cross_mask(dims)
    true_nnz = int((G & cm).sum())
    Gs = [rng.normal(size=(D, D)) * G for _ in range(n_graph_draws)]
    pats = [_invertible_patterns(d) for d in dims]
    for combo in itertools.product(*[range(len(p)) for p in pats]):
        S_blocks = [pats[m][k] for m, k in enumerate(combo)]
        if all(_is_generalized_permutation(S) for S in S_blocks):
            continue
        for variant in range(n_value_draws + 1):
            T = np.zeros((D, D))
            cache = {}
            for m, S in enumerate(S_blocks):
                key = (S.shape[0], S.tobytes())
                if variant == n_value_draws and key in cache:  # tied values
                    vals = cache[key]
                else:
                    vals = rng.normal(size=S.shape) * S
                    while abs(np.linalg.det(vals)) < 1e-3:
                        vals = rng.normal(size=S.shape) * S
                    cache[key] = vals
                T[sl[m], sl[m]] = vals
            Tinv = np.linalg.inv(T)
            union = np.zeros((D, D), dtype=bool)
            for Gv in Gs:
                H = Tinv @ Gv @ T
                union |= np.abs(H) > tol * (1 + np.abs(H).max())
            if int((union & cm).sum()) <= true_nnz:
                return False, S_blocks
    return True, None


def _try_sample(dims, k, rng, require_condition, max_tries):
    cand = cross_candidates(dims)
    sl = block_slices(dims)
    base = intra_chain(dims)
    for _ in range(max_tries):
        chosen = rng.choice(len(cand), size=k, replace=False)
        G = base.copy()
        for c in chosen:
            i, j = cand[c]
            G[i, j] = True
        cm = G & cross_mask(dims)
        touched = cm.any(0) | cm.any(1)
        if not all(touched[s].any() for s in sl):
            continue
        if require_condition:
            ok, _ = check_condition_43(G, dims, rng=np.random.default_rng(int(rng.integers(1 << 31))))
            if not ok:
                continue
        return G
    return None


def sample_graph(dims, sparsity, rng, require_condition=True, max_tries=300):
    """Sample a latent DAG: intra-modality chains plus random cross-modal edges.

    Each modality keeps at least one cross-modal link.  With
    ``require_condition`` the graph is resampled until it passes
    ``check_condition_43``.  If no graph with the requested number of
    cross-modal edges passes, the nearest edge counts are tried in turn
    (denser first on ties); the realised sparsity is reported by
    ``realised_sparsity``.
    """
    n_cand = len(cross_candidates(dims))
    k0 = n_edges_for_ratio(n_cand, sparsity)
    order = sorted(range(1, n_cand + 1), key=lambda k: (abs(k - k0), -k))
    for k in order:
        G = _try_sample(dims, k, rng, require_condition, max_tries)
        if G is not None:
            return G
    raise RuntimeError(f"no graph found for dims={dims}, sparsity={sparsity}")


def realised_sparsity(G, dims):
    n_cand = len(cross_candidates(dims))
    return 1.0 - (np.asarray(G, bool) & cross_mask(dims)).sum() / n_cand


def nested_ablation_graph(sparsity):
    """Case 1 ablation graphs (2 modalities x 2 latents), nested by sparsity.

    0%: all 4 cross pairs; 25%: 3; 50%: 2 (matched pairs); 75%: 1.
    """
    dims = (2, 2)
    G = intra_chain(dims)
    order = [(2, 0), (3, 1), (2, 1), (3, 0)]  # (child, parent)
    k = {0.0: 4, 0.25: 3, 0.5: 2, 0.75: 1}[float(sparsity)]
    for i, j in order[:k]:
        G[i, j] = True
    return G


def shd(G_true, G_est, mask=None):
    """Structural Hamming distance: extra + missing edges, a reversal counts once."""
    A = np.asarray(G_true, bool)
    B = np.asarray(G_est, bool)
    if mask is not None:
        A = A & mask
        B = B & mask
    diff = A ^ B
    rev = A & B.T & ~B & ~A.T
    return int(diff.sum() - rev.sum())
