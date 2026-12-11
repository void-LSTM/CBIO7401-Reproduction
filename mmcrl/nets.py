"""Encoder and decoder networks (App. F, Table 5 of the target paper)."""
from __future__ import annotations

import torch
from torch import nn


def mlp(d_in, d_out, h_dim=64, n_hidden=2, slope=0.2):
    layers, d = [], d_in
    for _ in range(n_hidden):
        layers += [nn.Linear(d, h_dim), nn.LeakyReLU(slope)]
        d = h_dim
    layers.append(nn.Linear(d, d_out))
    return nn.Sequential(*layers)


class ConvEncoder(nn.Module):
    """Small CNN for 32x32 images (replaces the paper's ResNet18; see report)."""

    def __init__(self, in_ch, d_out, h_dim=256, slope=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 32, 4, 2, 1), nn.LeakyReLU(slope),
            nn.Conv2d(32, 64, 4, 2, 1), nn.LeakyReLU(slope),
            nn.Conv2d(64, 128, 4, 2, 1), nn.LeakyReLU(slope),
            nn.Flatten(), nn.Linear(128 * 4 * 4, h_dim), nn.LeakyReLU(slope),
            nn.Linear(h_dim, d_out),
        )

    def forward(self, x):
        return self.net(x)


class ConvDecoder(nn.Module):
    def __init__(self, d_in, out_ch, h_dim=256, slope=0.2):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(d_in, h_dim), nn.LeakyReLU(slope),
                                nn.Linear(h_dim, 128 * 4 * 4), nn.LeakyReLU(slope))
        self.net = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.LeakyReLU(slope),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.LeakyReLU(slope),
            nn.ConvTranspose2d(32, out_ch, 4, 2, 1),
        )

    def forward(self, u):
        return self.net(self.fc(u).view(-1, 128, 4, 4))


def flat_sq_err(x, xhat):
    """Per-sample sum of squared errors over all observed dimensions."""
    return ((x - xhat) ** 2).flatten(1).sum(1)


def gaussian_log_prob(x, mu, logvar):
    return -0.5 * (((x - mu) ** 2) * torch.exp(-logvar) + logvar + 1.8378770664093453)
