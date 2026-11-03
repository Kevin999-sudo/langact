"""Fetch task registry and environment factory."""

from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import gymnasium_robotics  # noqa: F401  (registers Fetch environments)
from gymnasium.envs.registration import registry

from langact.envs.obs_wrapper import FetchGoalMaskWrapper
from langact.envs.state_perturbations import PerturbationWrapper, get_spec


@dataclass(frozen=True)
class TaskSpec:
    name: str
    env_id: str
    description: str


TASKS: dict[str, TaskSpec] = {
    "reach": TaskSpec(
        name="reach",
        env_id="FetchReach-v4",
        description="Move the gripper to the target position.",
    ),
    "push": TaskSpec(
        name="push",
        env_id="FetchPush-v4",
        description="Push the block to the target position.",
    ),
    "pick_place": TaskSpec(
        name="pick_place",
        env_id="FetchPickAndPlace-v4",
        description="Pick up the block and place it at the target position.",
    ),
}


def list_fetch_envs() -> list[str]:
    """Return registered Fetch v4 environment ids."""
    return sorted(key for key in registry if key.startswith("Fetch") and key.endswith("-v4"))


def resolve_env_id(task: str) -> str:
    try:
        env_id = TASKS[task].env_id
    except KeyError as exc:
        raise ValueError(f"Unknown task {task!r}; choose from {sorted(TASKS)}") from exc
    if env_id not in registry:
        raise RuntimeError(
            f"{env_id} is not registered. Install gymnasium-robotics and import it first."
        )
    return env_id


def make_env(
    task: str,
    *,
    seed: int | None = None,
    mask_goal: bool = True,
    render_mode: str | None = None,
    max_episode_steps: int | None = None,
    perturbation: str | None = None,
) -> gym.Env:
    """Create a Fetch environment.

    With ``mask_goal=True`` the returned observation is a flat float32 vector
    without ``desired_goal``/``achieved_goal``; the wrapper exposes
    ``last_goal``, ``last_achieved_goal`` and ``is_success`` for evaluation.

    ``perturbation`` names a level from
    :mod:`langact.envs.state_perturbations` and is applied at evaluation time,
    outside the goal mask, so the policy still cannot read the goal.
    """
    env_id = resolve_env_id(task)
    env = gym.make(
        env_id,
        render_mode=render_mode,
        max_episode_steps=max_episode_steps,
    )
    if mask_goal:
        env = FetchGoalMaskWrapper(env)
    if perturbation is not None:
        env = PerturbationWrapper(env, get_spec(perturbation))
    if seed is not None:
        env.action_space.seed(seed)
    return env
