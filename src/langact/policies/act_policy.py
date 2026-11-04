"""ACT-style action-chunking policy skeleton.

This module is intentionally a code skeleton: it defines the architecture and
temporal-ensemble interface, but it does not claim ACT-level results until it is
trained and evaluated against the same fresh-seed protocol.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class ACTConfig:
    obs_dim: int
    vocab_size: int
    action_dim: int = 4
    text_dim: int = 32
    min_std: float = 0.05
    chunk_size: int = 8
    goal_dim: int = 3
    prev_action_dim: int = 4
    history_length: int = 1
    d_model: int = 128
    nhead: int = 4
    num_encoder_layers: int = 2
    num_decoder_layers: int = 2
    dim_feedforward: int = 256
    dropout: float = 0.1


class ACTPolicy(nn.Module):
    def __init__(self, config: ACTConfig):
        super().__init__()
        if config.d_model % config.nhead != 0:
            raise ValueError("d_model must be divisible by nhead")
        if config.chunk_size < 1:
            raise ValueError("chunk_size must be >= 1")

        self.config = config
        self.obs_dim = config.obs_dim
        self.action_dim = config.action_dim
        self.chunk_size = config.chunk_size
        self.output_dim = config.action_dim * config.chunk_size
        self.min_std = config.min_std
        self.goal_dim = config.goal_dim
        self.prev_action_dim = config.prev_action_dim

        self.state_encoder = nn.Sequential(
            nn.Linear(config.obs_dim + config.goal_dim + config.prev_action_dim, config.d_model),
            nn.ReLU(),
        )
        self.text_encoder = nn.Sequential(
            nn.Linear(config.vocab_size, config.text_dim),
            nn.ReLU(),
            nn.Linear(config.text_dim, config.d_model),
        )
        self.condition_position = nn.Parameter(torch.zeros(1, 2, config.d_model))
        if config.history_length > 1:
            self.history_position = nn.Parameter(torch.zeros(1, config.history_length, config.d_model))
        else:
            self.history_position = None
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.nhead,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            activation="relu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=config.num_encoder_layers)

        self.action_queries = nn.Parameter(torch.zeros(1, config.chunk_size, config.d_model))
        self.action_position = nn.Parameter(torch.zeros(1, config.chunk_size, config.d_model))
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=config.d_model,
            nhead=config.nhead,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            activation="relu",
            batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=config.num_decoder_layers)

        self.mean_head = nn.Linear(config.d_model, config.action_dim)
        self.log_std_head = nn.Linear(config.d_model, config.action_dim)

        nn.init.normal_(self.action_queries, std=0.02)
        nn.init.normal_(self.action_position, std=0.02)
        nn.init.normal_(self.condition_position, std=0.02)
        if self.history_position is not None:
            nn.init.normal_(self.history_position, std=0.02)

    def forward(
        self,
        obs: torch.Tensor,
        text: torch.Tensor,
        goal: torch.Tensor | None = None,
        prev_action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size = obs.shape[0]
        if goal is None:
            goal = torch.zeros((batch_size, self.goal_dim), dtype=obs.dtype, device=obs.device)
        if prev_action is None:
            prev_action = torch.zeros(
                (batch_size, self.prev_action_dim),
                dtype=obs.dtype,
                device=obs.device,
            )

        text_token = self.text_encoder(text)
        if obs.dim() == 3:
            if self.history_position is None:
                raise ValueError("3D obs requires history_length > 1")
            history_length = obs.shape[1]
            goal_expanded = goal.unsqueeze(1).expand(-1, history_length, -1)
            prev_expanded = prev_action.unsqueeze(1).expand(-1, history_length, -1)
            state_tokens = self.state_encoder(
                torch.cat([obs, goal_expanded, prev_expanded], dim=-1)
            )
            state_tokens = state_tokens + self.history_position[:, :history_length]
            memory = torch.cat([state_tokens, text_token.unsqueeze(1)], dim=1)
        else:
            state = self.state_encoder(torch.cat([obs, goal, prev_action], dim=-1))
            memory = torch.stack([state, text_token], dim=1) + self.condition_position

        memory = self.encoder(memory)

        queries = self.action_queries.expand(batch_size, -1, -1) + self.action_position
        hidden = self.decoder(queries, memory)
        mean = torch.tanh(self.mean_head(hidden)).reshape(batch_size, self.output_dim)
        log_std = torch.clamp(self.log_std_head(hidden), -3.0, 1.0).reshape(
            batch_size, self.output_dim
        )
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

    def l1_loss(
        self,
        obs: torch.Tensor,
        text: torch.Tensor,
        action: torch.Tensor,
        goal: torch.Tensor | None = None,
        prev_action: torch.Tensor | None = None,
    ) -> torch.Tensor:
        mean, _ = self.forward(obs, text, goal, prev_action)
        action = action.reshape(action.shape[0], -1)
        return nn.functional.l1_loss(mean, action)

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


class TemporalEnsemblePolicy:
    """Wrap an ACTPolicy so evaluation executes one temporally ensembled action."""

    def __init__(self, policy: ACTPolicy, weights: list[float] | None = None):
        self.policy = policy
        self.horizon = policy.chunk_size
        self.weights = list(weights) if weights is not None else [
            math.exp(-0.5 * age) for age in range(self.horizon)
        ]
        if len(self.weights) != self.horizon:
            raise ValueError("weights length must match policy chunk_size")

        self.action_dim = policy.action_dim
        self.chunk_size = 1
        self.goal_dim = policy.goal_dim
        self.prev_action_dim = policy.prev_action_dim
        self.reset()

    def reset(self) -> None:
        self._queue: deque[torch.Tensor] = deque(maxlen=self.horizon)
        if hasattr(self.policy, "reset"):
            self.policy.reset()

    @torch.no_grad()
    def act(
        self,
        obs: torch.Tensor,
        text: torch.Tensor,
        goal: torch.Tensor | None = None,
        prev_action: torch.Tensor | None = None,
        *,
        deterministic: bool = True,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        chunk = self.policy.act(
            obs,
            text,
            goal,
            prev_action,
            deterministic=deterministic,
            temperature=temperature,
        )[0]
        self._queue.append(chunk)

        weighted_action = torch.zeros(self.action_dim, dtype=chunk.dtype, device=chunk.device)
        weight_sum = 0.0
        for age, prediction in enumerate(reversed(self._queue)):
            if age >= prediction.shape[0]:
                continue
            weight = self.weights[age]
            weighted_action += weight * prediction[age]
            weight_sum += weight

        action = weighted_action / max(weight_sum, 1e-8)
        return action.clamp(-1.0, 1.0).unsqueeze(0).unsqueeze(0)


class HistoryPolicyWrapper:
    """Maintain an observation history for ACT-style closed-loop evaluation."""

    def __init__(self, policy: ACTPolicy, history_length: int):
        if history_length < 1:
            raise ValueError("history_length must be >= 1")
        self.policy = policy
        self.history_length = history_length
        self.action_dim = policy.action_dim
        self.chunk_size = policy.chunk_size
        self.goal_dim = policy.goal_dim
        self.prev_action_dim = policy.prev_action_dim
        self.reset()

    def reset(self) -> None:
        self._obs_history: deque[torch.Tensor] = deque(maxlen=self.history_length)

    @torch.no_grad()
    def act(
        self,
        obs: torch.Tensor,
        text: torch.Tensor,
        goal: torch.Tensor | None = None,
        prev_action: torch.Tensor | None = None,
        *,
        deterministic: bool = True,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        current = obs.reshape(obs.shape[0], -1)[0]
        self._obs_history.append(current)

        padded = list(self._obs_history)
        while len(padded) < self.history_length:
            padded.insert(0, current)

        obs_history = torch.stack(padded, dim=0).unsqueeze(0)
        return self.policy.act(
            obs_history,
            text,
            goal,
            prev_action,
            deterministic=deterministic,
            temperature=temperature,
        )
