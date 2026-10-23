"""Instruction templates and spatial-relation helpers.

The coordinate convention follows Gymnasium-Robotics Fetch: +x is right,
+y is away from the robot (front/far).  These helpers are intentionally
simple; the exact relation thresholds will be calibrated on the collected
demonstrations during W1.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Sequence

import numpy as np

RELATION_OFFSETS: dict[str, tuple[float, float]] = {
    "left": (-0.12, 0.0),
    "right": (0.12, 0.0),
    "front": (0.0, 0.12),
    "back": (0.0, -0.12),
    "front-left": (-0.10, 0.10),
    "front-right": (0.10, 0.10),
    "back-left": (-0.10, -0.10),
    "back-right": (0.10, -0.10),
}
RELATIONS: tuple[str, ...] = tuple(RELATION_OFFSETS)


@dataclass(frozen=True)
class LanguageSpec:
    task: str
    templates: tuple[str, ...]


SPECS: dict[str, LanguageSpec] = {
    "reach": LanguageSpec(
        task="reach",
        templates=(
            "move the gripper to the {relation} target",
            "reach the {relation} target",
            "go to the target on the {relation} side",
        ),
    ),
    "push": LanguageSpec(
        task="push",
        templates=(
            "push the block to the {relation} goal",
            "move the block {relation}",
            "slide the block toward the {relation} target",
        ),
    ),
    "pick_place": LanguageSpec(
        task="pick_place",
        templates=(
            "pick up the block and place it at the {relation} target",
            "put the block on the {relation} target",
            "carry the block to the {relation} goal",
        ),
    ),
}


def goal_for_relation(reference: np.ndarray, relation: str) -> np.ndarray:
    """Return the canonical goal position for a spatial relation."""
    if relation not in RELATION_OFFSETS:
        raise ValueError(f"Unknown relation {relation!r}; choose from {sorted(RELATION_OFFSETS)}")
    reference = np.asarray(reference, dtype=np.float32)
    if reference.shape != (3,):
        raise ValueError("reference must be a 3D position")
    dx, dy = RELATION_OFFSETS[relation]
    return np.array(
        [reference[0] + dx, reference[1] + dy, reference[2]],
        dtype=np.float32,
    )


def relation_from_delta(dx: float, dy: float, threshold: float = 0.02) -> str:
    """Convert a goal offset into a spatial phrase.

    ``dx`` is the horizontal offset (+right) and ``dy`` is the depth offset
    (+front/far).  When both axes exceed the threshold, a compound phrase is
    returned (e.g. ``front-left``).
    """
    horizontal = "right" if dx > threshold else "left" if dx < -threshold else None
    depth = "front" if dy > threshold else "back" if dy < -threshold else None
    if horizontal and depth:
        return f"{depth}-{horizontal}"
    return horizontal or depth or "center"


def instruction_for_goal(
    task: str,
    goal: np.ndarray,
    reference: np.ndarray,
    *,
    rng: random.Random | None = None,
    relation: str | None = None,
    threshold: float = 0.02,
) -> str:
    """Build an instruction for a goal position relative to a reference point."""
    if task not in SPECS:
        raise ValueError(f"Unknown task {task!r}; choose from {sorted(SPECS)}")
    goal = np.asarray(goal, dtype=np.float32)
    reference = np.asarray(reference, dtype=np.float32)
    if goal.shape != (3,) or reference.shape != (3,):
        raise ValueError("goal and reference must be 3D positions")
    phrase = relation or relation_from_delta(
        float(goal[0] - reference[0]),
        float(goal[1] - reference[1]),
        threshold=threshold,
    )
    templates: Sequence[str] = SPECS[task].templates
    template = rng.choice(templates) if rng is not None else random.choice(templates)
    return template.format(relation=phrase)


# W1 composition split: hold out one spatial compound while keeping both of
# its component words in the training set.  This tests recombination rather
# than a new vocabulary item.
ALL_RELATIONS: tuple[str, ...] = RELATIONS
COMPOSITION_SPLIT: dict[str, tuple[str, ...]] = {
    "test_unseen": ("back-right",),
    "train": tuple(r for r in ALL_RELATIONS if r != "back-right"),
}
