"""Generic training loop: Adam + StepLR, sparsity warm-up, early stopping."""
from __future__ import annotations

import copy
import time

import numpy as np
import torch


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def _batches(idx, bs, rng=None):
    if rng is not None:
        idx = idx[rng.permutation(len(idx))]
    for k in range(0, len(idx), bs):
        yield idx[k:k + bs]


@torch.no_grad()
def evaluate_loss(model, xs, idx, bs):
    model.eval()
    vals = []
    for b in _batches(idx, bs):
        if len(b) < max(2, bs // 4) and vals:
            continue
        total, _ = model.loss([x[b] for x in xs])
        vals.append(total.item())
    model.train()
    return float(np.mean(vals))


def fit(model, xs, train_idx, val_idx, lr=1e-3, batch_size=256, max_epochs=300, patience=20,
        warmup=30, step_size=100, gamma=0.5, seed=0, log_every=0, time_limit=None,
        weight_decay=0.0, min_epochs=0):
    """Train ``model`` (anything with .loss(list_of_tensors) -> (loss, stats)).

    xs: list of tensors (already on the right device) indexed by sample.
    The sparsity term (if any) is ramped linearly over ``warmup`` epochs, and
    early stopping on the validation loss only starts after the warm-up
    (or after ``min_epochs``, whichever is later).
    Returns the best model (by validation loss) and a history dict.
    """
    set_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=step_size, gamma=gamma)
    best, best_state, wait = np.inf, None, 0
    hist = {"train": [], "val": [], "epoch_best": 0, "p_mean": []}
    prior = getattr(model, "prior", None)
    start = max(warmup, min_epochs)
    t0 = time.time()
    model.train()
    for ep in range(max_epochs):
        if hasattr(model, "sp_scale"):
            model.sp_scale = min(1.0, (ep + 1) / warmup) if warmup > 0 else 1.0
        tr = []
        for b in _batches(train_idx, batch_size, rng):
            if len(b) < 2:
                continue
            loss, _ = model.loss([x[b] for x in xs])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 100.0)
            opt.step()
            tr.append(loss.item())
        sched.step()
        val = evaluate_loss(model, xs, val_idx, batch_size)
        hist["train"].append(float(np.mean(tr)))
        hist["val"].append(val)
        if prior is not None and hasattr(prior, "edge_probs"):
            with torch.no_grad():
                hist["p_mean"].append(float(prior.edge_probs()[prior.allowed.bool()].mean()))
        if log_every and ep % log_every == 0:
            print(f"ep {ep:4d} train {hist['train'][-1]:.3f} val {val:.3f}", flush=True)
        if ep + 1 < start:
            continue
        improved = (not np.isfinite(best)) or val < best - 1e-4 * abs(best)
        if improved:
            best, best_state, wait = val, copy.deepcopy(model.state_dict()), 0
            hist["epoch_best"] = ep
        else:
            wait += 1
            if wait >= patience:
                break
        if time_limit and time.time() - t0 > time_limit:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    hist["best_val"] = float(best)
    hist["epochs"] = ep + 1
    hist["seconds"] = time.time() - t0
    return model, hist
