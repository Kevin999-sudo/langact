"""Compositional relation parser: instruction -> (depth, horizontal) -> goal."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from langact.envs.fetch_tasks import make_env
from langact.envs.language_templates import ALL_RELATIONS, goal_for_relation

DEPTHS: tuple[str, ...] = ("front", "center", "back")
HORIZONTALS: tuple[str, ...] = ("left", "center", "right")


def relation_labels(relation: str) -> tuple[str, str]:
    if "-" in relation:
        depth, horizontal = relation.split("-", maxsplit=1)
        return depth, horizontal
    if relation in ("left", "right"):
        return "center", relation
    if relation in ("front", "back"):
        return relation, "center"
    raise ValueError(f"Unknown relation {relation!r}")


def compose_relation(depth: str, horizontal: str) -> str | None:
    if depth == "center" and horizontal == "center":
        return None
    if depth == "center":
        return horizontal
    if horizontal == "center":
        return depth
    return f"{depth}-{horizontal}"


class RelationParser(nn.Module):
    def __init__(self, vocab_size: int, hidden_dim: int = 64):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(vocab_size, hidden_dim),
            nn.ReLU(),
        )
        self.depth_head = nn.Linear(hidden_dim, len(DEPTHS))
        self.horizontal_head = nn.Linear(hidden_dim, len(HORIZONTALS))

    def forward(self, text: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.trunk(text)
        return self.depth_head(hidden), self.horizontal_head(hidden)

    @torch.no_grad()
    def predict(self, text: torch.Tensor) -> tuple[str, str]:
        depth_logits, horizontal_logits = self.forward(text)
        depth = DEPTHS[int(depth_logits.argmax(dim=-1)[0])]
        horizontal = HORIZONTALS[int(horizontal_logits.argmax(dim=-1)[0])]
        return depth, horizontal


@dataclass
class RelationGoalGrid:
    goals: dict[str, np.ndarray]

    @classmethod
    def build(cls, task: str = "pick_place", seed: int = 0) -> "RelationGoalGrid":
        env = make_env(task, mask_goal=True, seed=seed)
        try:
            env.reset(seed=seed)
            raw = env.unwrapped
            reference = raw.initial_gripper_xpos.copy()
            if task != "reach":
                reference[2] = raw.height_offset
            return cls(
                goals={
                    relation: goal_for_relation(reference, relation).astype(np.float32)
                    for relation in ALL_RELATIONS
                }
            )
        finally:
            env.close()

    def __getitem__(self, relation: str) -> np.ndarray:
        return self.goals[relation]
