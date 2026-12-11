"""Multimodal causal representation learner (reimplementation of Sun et al., ICLR 2025).

Per modality m an encoder maps x^(m) to a Gaussian posterior over
(z^(m), eta^(m)) and a decoder maps [z^(m), eta^(m)] back to x^(m).  The
concatenated latents z feed a latent SCM prior defined by a conditional
affine flow: for every latent i,

    eps_i = (z_i - mu_i(A_i * z)) * exp(-s_i(A_i * z)),

where A is a gated adjacency matrix restricted by a strictly lower-triangular
mask (a fixed causal order over the concatenated latents).  The triangular
Jacobian gives log p(z) = sum_i [log N(eps_i) - s_i].

Objective (Eq. 6 of the paper):
    L = a_rec * sum_m ||x^(m) - xhat^(m)||^2 + a_ind * KL(q || p) + a_sp * ||A||_1
with KL(q || p) = E_q[log q(z, eta | x) - log p(z) - log N(eta)], i.e. the KL of
gamma = [eta, eps] to N(0, I) including the flow Jacobian.  Gates are
Bernoulli with a straight-through Gumbel-sigmoid estimator, and ||A||_1 is the
sum of the edge probabilities (expected number of edges).
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from .nets import flat_sq_err, gaussian_log_prob

LOG2PI = math.log(2 * math.pi)


class SCMPrior(nn.Module):
    def __init__(self, D, allowed, hidden=32, gate_init=2.0, fixed_graph=None,
                 tau=0.5, sparsity_scope="all", cross=None):
        super().__init__()
        self.D = D
        self.register_buffer("allowed", torch.as_tensor(allowed, dtype=torch.float32))
        cross = np.zeros((D, D), bool) if cross is None else cross
        self.register_buffer("cross", torch.as_tensor(cross, dtype=torch.float32))
        self.logits = nn.Parameter(torch.full((D, D), float(gate_init)))
        if fixed_graph is not None:
            self.register_buffer("fixed", torch.as_tensor(fixed_graph, dtype=torch.float32))
        else:
            self.fixed = None
        self.tau = tau
        self.sparsity_scope = sparsity_scope
        self.W1 = nn.Parameter(torch.randn(D, D, hidden) / math.sqrt(D))
        self.b1 = nn.Parameter(torch.zeros(D, hidden))
        self.W2 = nn.Parameter(torch.randn(D, hidden, 2) * 0.01)
        self.b2 = nn.Parameter(torch.zeros(D, 2))

    def edge_probs(self):
        if self.fixed is not None:
            return self.fixed
        return torch.sigmoid(self.logits) * self.allowed

    def graph(self):
        """Binary estimated graph (row = child)."""
        return (self.edge_probs() > 0.5).cpu().numpy()

    def gates(self, n):
        if self.fixed is not None:
            return self.fixed.expand(n, -1, -1)
        if not self.training:
            return ((torch.sigmoid(self.logits) > 0.5).float() * self.allowed).expand(n, -1, -1)
        u = torch.rand(n, self.D, self.D, device=self.logits.device).clamp(1e-6, 1 - 1e-6)
        soft = torch.sigmoid((self.logits + torch.log(u) - torch.log1p(-u)) / self.tau)
        hard = (soft > 0.5).float()
        return (hard + soft - soft.detach()) * self.allowed

    def forward(self, z):
        g = self.gates(z.shape[0])                       # (B, D, D)
        inp = z[:, None, :] * g                          # parents of each latent
        h = torch.nn.functional.leaky_relu(torch.einsum("bij,ijh->bih", inp, self.W1) + self.b1, 0.2)
        out = torch.einsum("bih,iho->bio", h, self.W2) + self.b2
        mu, s = out[..., 0], 3.0 * torch.tanh(out[..., 1] / 3.0)
        eps = (z - mu) * torch.exp(-s)
        logp = (-0.5 * (eps ** 2 + LOG2PI) - s).sum(1)
        return eps, logp

    def sparsity(self):
        if self.fixed is not None:
            return torch.zeros((), device=self.logits.device)
        p = torch.sigmoid(self.logits) * self.allowed
        if self.sparsity_scope == "cross":
            p = p * self.cross
        return p.sum()


class MultimodalCRL(nn.Module):
    """Encoders/decoders per modality + latent SCM prior over all z^(m)."""

    def __init__(self, encoders, decoders, dz, deta, prior, a_rec=10.0, a_ind=1e-2, a_sp=1.0,
                 reduction="sum"):
        super().__init__()
        self.encoders = nn.ModuleList(encoders)
        self.decoders = nn.ModuleList(decoders)
        self.dz, self.deta = list(dz), list(deta)
        self.prior = prior
        self.a_rec, self.a_ind, self.a_sp = a_rec, a_ind, a_sp
        self.reduction = reduction
        self.n_train = None  # needed for reduction="dataset"
        self.sp_scale = 1.0  # warm-up multiplier set by the trainer

    def encode(self, xs):
        """Posterior means and log-variances, split into z and eta parts."""
        out = []
        for m, x in enumerate(xs):
            h = self.encoders[m](x)
            k = self.dz[m] + self.deta[m]
            mu, logvar = h[:, :k], h[:, k:].clamp(-12, 6)
            out.append((mu, logvar))
        return out

    @torch.no_grad()
    def embed(self, xs):
        """Posterior means: returns (z_hat, eta_hat) as numpy arrays."""
        enc = self.encode(xs)
        z = torch.cat([mu[:, : self.dz[m]] for m, (mu, _) in enumerate(enc)], 1)
        eta = torch.cat([mu[:, self.dz[m]:] for m, (mu, _) in enumerate(enc)], 1)
        return z.cpu().numpy(), eta.cpu().numpy()

    def loss(self, xs):
        enc = self.encode(xs)
        zs, etas, logq, rec = [], [], 0.0, 0.0
        for m, (mu, logvar) in enumerate(enc):
            u = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
            logq = logq + gaussian_log_prob(u, mu, logvar).sum(1)
            zs.append(u[:, : self.dz[m]])
            etas.append(u[:, self.dz[m]:])
            xhat = self.decoders[m](u)
            rec = rec + flat_sq_err(xs[m], xhat)
        z = torch.cat(zs, 1)
        eta = torch.cat(etas, 1)
        _, logpz = self.prior(z)
        logpeta = (-0.5 * (eta ** 2 + LOG2PI)).sum(1) if eta.shape[1] else torch.zeros_like(logpz)
        kl = logq - logpz - logpeta
        sp = self.prior.sparsity()
        if self.reduction == "sum":        # sums over the minibatch
            total = self.a_rec * rec.sum() + self.a_ind * kl.sum() + self.a_sp * self.sp_scale * sp
        elif self.reduction == "mean":     # per-sample means, sparsity term unscaled
            total = self.a_rec * rec.mean() + self.a_ind * kl.mean() + self.a_sp * self.sp_scale * sp
        elif self.reduction == "dataset":  # Eq. 6 summed over the training set, divided by n_train
            total = (self.a_rec * rec.mean() + self.a_ind * kl.mean()
                     + self.a_sp * self.sp_scale * sp / self.n_train)
        else:
            raise ValueError(self.reduction)
        n = xs[0].shape[0]
        return total, {"rec": rec.mean().item(), "kl": kl.mean().item(), "sp": sp.item(), "n": n}


def build_mlp_model(d_x, dz, deta, h_dim=64, a_rec=10.0, a_ind=1e-2, a_sp=1.0,
                    reduction="sum", fixed_graph=None, gate_init=2.0, sparsity_scope="all",
                    prior_hidden=32):
    from .graphs import cross_mask, lower_mask
    from .nets import mlp
    M = len(dz)
    d_x = d_x if isinstance(d_x, (list, tuple)) else [d_x] * M
    enc = [mlp(d_x[m], 2 * (dz[m] + deta[m]), h_dim) for m in range(M)]
    dec = [mlp(dz[m] + deta[m], d_x[m], h_dim) for m in range(M)]
    D = sum(dz)
    prior = SCMPrior(D, lower_mask(D), hidden=prior_hidden, gate_init=gate_init,
                     fixed_graph=fixed_graph, sparsity_scope=sparsity_scope,
                     cross=cross_mask(dz))
    return MultimodalCRL(enc, dec, dz, deta, prior, a_rec, a_ind, a_sp, reduction)
