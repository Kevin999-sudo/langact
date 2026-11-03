"""Language-conditioned Gaussian policy with FiLM conditioning."""

from __future__ import annotations

import math

import torch
from torch import nn


class LanguagePolicy(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        vocab_size: int,
        action_dim: int = 4,
        text_dim: int = 32,
        hidden_dim: int = 256,
        min_std: float = 0.05,
        chunk_size: int = 1,
        goal_dim: int = 3,
        prev_action_dim: int = 4,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.chunk_size = chunk_size
        self.output_dim = action_dim * chunk_size
        self.min_std = min_std
        self.goal_dim = goal_dim
        self.prev_action_dim = prev_action_dim

        self.obs_encoder = nn.Sequential(
            nn.Linear(obs_dim + goal_dim + prev_action_dim, hidden_dim),
            nn.ReLU(),
        )
        self.text_encoder = nn.Sequential(
            nn.Linear(vocab_size, text_dim),
            nn.ReLU(),
        )
        self.film = nn.Linear(text_dim, hidden_dim * 2)
        self.trunk = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.mean_head = nn.Linear(hidden_dim, self.output_dim)
        self.log_std_head = nn.Linear(hidden_dim, self.output_dim)

    def forward(
        self,
        obs: torch.Tensor,
        text: torch.Tensor,
        goal: torch.Tensor | None = None,
        prev_action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if goal is None:
            goal = torch.zeros(
                (obs.shape[0], self.goal_dim), dtype=obs.dtype, device=obs.device
            )
        if prev_action is None:
            prev_action = torch.zeros(
                (obs.shape[0], self.prev_action_dim),
                dtype=obs.dtype,
                device=obs.device,
            )
        h = self.obs_encoder(torch.cat([obs, goal, prev_action], dim=-1))
        t = self.text_encoder(text)
        gamma, beta = self.film(t).chunk(2, dim=-1)
        h = h * (1.0 + gamma) + beta
        h = self.trunk(h)
        mean = torch.tanh(self.mean_head(h))
        log_std = torch.clamp(self.log_std_head(h), -3.0, 1.0)
        std = torch.exp(log_std).clamp_min(self.min_std)
        return mean, std

    def nll_loss(
        self,
        obs: torch.Tensor,
        text: torch.Tensor,
        action: torch.Tensor,
        goal: torch.Tensor | None = None,
        prev_action: torch.Tensor | None = None,
    ) -> torch.Tensor:
        mean, std = self.forward(obs, text, goal, prev_action)
        action = action.reshape(action.shape[0], -1)
        var = std.pow(2)
        return (
            0.5 * ((action - mean).pow(2) / var)
            + torch.log(std)
            + 0.5 * math.log(2.0 * math.pi)
        ).mean()

    @torch.no_grad()
    def act(
        self,
        obs: torch.Tensor,
        text: torch.Tensor,
        goal: torch.Tensor | None = None,
        prev_action: torch.Tensor | None = None,
        *,
        deterministic: bool = False,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        mean, std = self.forward(obs, text, goal, prev_action)
        if deterministic:
            action = mean
        else:
            action = mean + temperature * std * torch.randn_like(std)
        return action.clamp(-1.0, 1.0).reshape(
            action.shape[0], self.chunk_size, self.action_dim
        )
