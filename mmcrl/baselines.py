"""Baselines: BetaVAE, unsupervised CausalVAE (linear SCM layer) and MCL.

All baselines see every modality and are scored on all of their latent codes.
BetaVAE and CausalVAE use one encoder on the concatenated modalities (images:
one CNN per modality, features concatenated).  MCL uses one encoder per
modality trained with a symmetric InfoNCE loss (Daunhawer et al., 2023).
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .nets import flat_sq_err


class JointEncoder(nn.Module):
    """Applies one feature network per modality and a shared head."""

    def __init__(self, feats, d_feat, d_out, h_dim=64):
        super().__init__()
        self.feats = nn.ModuleList(feats)
        self.head = nn.Sequential(nn.LeakyReLU(0.2), nn.Linear(d_feat, h_dim), nn.LeakyReLU(0.2),
                                  nn.Linear(h_dim, d_out))

    def forward(self, xs):
        return self.head(torch.cat([f(x) for f, x in zip(self.feats, xs)], 1))


class JointDecoder(nn.Module):
    def __init__(self, d_in, decoders):
        super().__init__()
        self.decoders = nn.ModuleList(decoders)

    def forward(self, u):
        return [d(u) for d in self.decoders]


class BetaVAE(nn.Module):
    def __init__(self, encoder, decoder, d_lat, beta=4.0, a_rec=10.0, reduction="sum"):
        super().__init__()
        self.encoder, self.decoder, self.d_lat = encoder, decoder, d_lat
        self.beta, self.a_rec, self.reduction = beta, a_rec, reduction

    def _post(self, xs):
        h = self.encoder(xs)
        return h[:, : self.d_lat], h[:, self.d_lat:].clamp(-12, 6)

    @torch.no_grad()
    def codes(self, xs):
        return self._post(xs)[0].cpu().numpy()

    def loss(self, xs):
        mu, logvar = self._post(xs)
        u = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        rec = sum(flat_sq_err(x, xh) for x, xh in zip(xs, self.decoder(u)))
        kl = 0.5 * (mu ** 2 + logvar.exp() - 1 - logvar).sum(1)
        red = torch.sum if self.reduction == "sum" else torch.mean
        total = self.a_rec * red(rec) + self.beta * red(kl)
        return total, {"rec": rec.mean().item(), "kl": kl.mean().item(), "n": xs[0].shape[0]}


class CausalVAE(nn.Module):
    """Unsupervised CausalVAE: z = (I - A^T)^{-1} eps with a learned linear DAG A.

    The concept labels used by Yang et al. (2021) are not available in our
    setting, so the label-alignment terms are dropped; acyclicity is enforced
    with the NOTEARS penalty h(A) = tr(exp(A*A)) - d.
    """

    def __init__(self, encoder, decoder, d_lat, a_rec=10.0, a_kl=1.0, a_dag=10.0, a_l1=1e-2,
                 reduction="sum"):
        super().__init__()
        self.encoder, self.decoder, self.d_lat = encoder, decoder, d_lat
        self.A = nn.Parameter(torch.zeros(d_lat, d_lat))
        self.a_rec, self.a_kl, self.a_dag, self.a_l1 = a_rec, a_kl, a_dag, a_l1
        self.reduction = reduction

    def _A(self):
        return self.A * (1 - torch.eye(self.d_lat, device=self.A.device))

    def _mix(self, eps):
        A = self._A()
        I = torch.eye(self.d_lat, device=A.device)
        return torch.linalg.solve(I - A.T, eps.T).T

    @torch.no_grad()
    def codes(self, xs):
        h = self.encoder(xs)
        return self._mix(h[:, : self.d_lat]).cpu().numpy()

    def loss(self, xs):
        h = self.encoder(xs)
        mu, logvar = h[:, : self.d_lat], h[:, self.d_lat:].clamp(-12, 6)
        eps = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        z = self._mix(eps)
        rec = sum(flat_sq_err(x, xh) for x, xh in zip(xs, self.decoder(z)))
        kl = 0.5 * (mu ** 2 + logvar.exp() - 1 - logvar).sum(1)
        A = self._A()
        dag = torch.trace(torch.matrix_exp(A * A)) - self.d_lat
        red = torch.sum if self.reduction == "sum" else torch.mean
        total = self.a_rec * red(rec) + self.a_kl * red(kl) + self.a_dag * dag + self.a_l1 * A.abs().sum()
        return total, {"rec": rec.mean().item(), "kl": kl.mean().item(), "dag": dag.item(),
                       "n": xs[0].shape[0]}


class MCL(nn.Module):
    """Multimodal contrastive learning with symmetric InfoNCE (two modalities)."""

    def __init__(self, encoders, tau=1.0, sim="l2"):
        super().__init__()
        assert len(encoders) == 2, "MCL is defined for exactly two modalities"
        self.encoders = nn.ModuleList(encoders)
        self.tau, self.sim = tau, sim

    @torch.no_grad()
    def codes(self, xs):
        return torch.cat([e(x) for e, x in zip(self.encoders, xs)], 1).cpu().numpy()

    def loss(self, xs):
        h1, h2 = [e(x) for e, x in zip(self.encoders, xs)]
        if self.sim == "l2":
            logits = -torch.cdist(h1, h2) ** 2 / self.tau
        else:
            logits = F.normalize(h1, dim=1) @ F.normalize(h2, dim=1).T / self.tau
        target = torch.arange(h1.shape[0], device=h1.device)
        total = 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target))
        return total, {"nce": total.item(), "n": h1.shape[0]}
