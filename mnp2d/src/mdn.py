import math
from typing import Tuple

import torch


def mdn_log_prob(
    alpha: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor, target: torch.Tensor
) -> torch.Tensor:
    # alpha: (B, K), mu: (B, K, D), sigma: (B, K)
    # target: (B, D)
    b, k, d = mu.shape
    x = target.unsqueeze(1).expand(-1, k, -1)

    # Gaussian with shared sigma per component
    sigma = sigma.unsqueeze(-1)  # (B,K,1)
    var = sigma ** 2
    log_norm = -0.5 * d * math.log(2 * math.pi) - d * torch.log(sigma.squeeze(-1))
    log_exp = -0.5 * torch.sum((x - mu) ** 2 / var, dim=-1)
    log_prob = log_norm + log_exp  # (B,K)

    # log-sum-exp with mixture weights
    log_alpha = torch.log(alpha + 1e-9)
    return torch.logsumexp(log_alpha + log_prob, dim=-1)


def mdn_nll(alpha, mu, sigma, target) -> torch.Tensor:
    return -mdn_log_prob(alpha, mu, sigma, target).mean()


def mdn_sample(alpha, mu, sigma) -> torch.Tensor:
    # alpha: (B,K), mu: (B,K,D), sigma: (B,K)
    b, k, d = mu.shape
    cat = torch.distributions.Categorical(alpha)
    idx = cat.sample()  # (B,)
    mu_sel = mu[torch.arange(b), idx]  # (B,D)
    sigma_sel = sigma[torch.arange(b), idx].unsqueeze(-1)  # (B,1)
    eps = torch.randn_like(mu_sel)
    return mu_sel + eps * sigma_sel
