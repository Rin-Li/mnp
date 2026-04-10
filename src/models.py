from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def make_mlp(sizes, activation=nn.ReLU, last_activation=None):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(activation())
        elif last_activation is not None:
            layers.append(last_activation())
    return nn.Sequential(*layers)


class Enet(nn.Module):
    def __init__(self, latent_dim: int = 28):
        super().__init__()
        self.mlp1 = make_mlp([2, 64, 128, 1024])
        self.mlp2 = make_mlp([1024, latent_dim])

    def forward(self, xcloud: torch.Tensor) -> torch.Tensor:
        # xcloud: (B, N, 2)
        b, n, _ = xcloud.shape
        x = self.mlp1(xcloud)  # (B,N,1024)
        x = torch.max(x, dim=1).values  # (B,1024)
        z = self.mlp2(x)  # (B, latent_dim)
        return z


class Pnet(nn.Module):
    def __init__(self, latent_dim: int = 28, q_mix: int = 5, dim: int = 2):
        super().__init__()
        self.q_mix = q_mix
        self.dim = dim
        self.trunk = make_mlp([latent_dim + dim + dim, 1024, 1024, 512, 256, 32])
        self.head_alpha = nn.Linear(32, q_mix)
        self.head_mu = nn.Linear(32, q_mix * dim)
        self.head_sigma = nn.Linear(32, q_mix)

    def forward(self, z: torch.Tensor, ct: torch.Tensor, cgoal: torch.Tensor):
        # z: (B, latent_dim), ct/cgoal: (B,dim)
        x = torch.cat([z, ct, cgoal], dim=-1)
        h = self.trunk(x)
        alpha = F.softmax(self.head_alpha(h), dim=-1)
        mu = self.head_mu(h).view(-1, self.q_mix, self.dim)
        sigma = F.elu(self.head_sigma(h)) + 1.001  # positive, stable
        return alpha, mu, sigma


class MNP(nn.Module):
    def __init__(self, latent_dim: int = 28, q_mix: int = 5, dim: int = 2):
        super().__init__()
        self.enet = Enet(latent_dim=latent_dim)
        self.pnet = Pnet(latent_dim=latent_dim, q_mix=q_mix, dim=dim)

    def forward(self, xcloud: torch.Tensor, ct: torch.Tensor, cgoal: torch.Tensor):
        z = self.enet(xcloud)
        return self.pnet(z, ct, cgoal)
