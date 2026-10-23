"""Observation wrapper that keeps goal coordinates out of the policy input."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np


class FetchGoalMaskWrapper(gym.ObservationWrapper):
    """Expose only the robot/object state to the policy.

    Gymnasium-Robotics Fetch environments return a dict with ``observation``,
    ``achieved_goal`` and ``desired_goal``.  ``desired_goal`` and
    ``achieved_goal`` are retained on the wrapper for evaluation, but are
    never included in the policy observation.  The instruction text is the
    only source of goal information available to the policy.
    """

    def __init__(self, env: gym.Env, success_threshold: float = 0.05):
        super().__init__(env)
        base_space = env.observation_space
        if not isinstance(base_space, gym.spaces.Dict):
            raise TypeError("FetchGoalMaskWrapper expects a Dict observation space")
        if "observation" not in base_space.spaces:
            raise TypeError("Fetch observation space must contain an 'observation' key")

        obs_space = base_space["observation"]
        if not isinstance(obs_space, gym.spaces.Box):
            raise TypeError("'observation' must be a Box space")

        self.observation_space = gym.spaces.Box(
            low=np.asarray(obs_space.low, dtype=np.float32),
            high=np.asarray(obs_space.high, dtype=np.float32),
            dtype=np.float32,
        )
        self.success_threshold = float(success_threshold)
        self._last_goal: np.ndarray | None = None
        self._last_achieved_goal: np.ndarray | None = None

    def observation(self, observation: dict[str, Any]) -> np.ndarray:
        self._last_goal = np.asarray(observation["desired_goal"], dtype=np.float32).copy()
        self._last_achieved_goal = np.asarray(
            observation["achieved_goal"], dtype=np.float32
        ).copy()
        return np.asarray(observation["observation"], dtype=np.float32).copy()

    def set_goal(self, goal: np.ndarray) -> None:
        """Override the environment goal with a canonical discretized goal."""
        goal = np.asarray(goal, dtype=np.float64)
        if goal.shape != (3,):
            raise ValueError("goal must be a 3D position")
        self.unwrapped.goal = goal
        self._last_goal = goal.astype(np.float32)
        try:
            current = self.unwrapped._get_obs()
            self._last_achieved_goal = np.asarray(
                current["achieved_goal"], dtype=np.float32
            ).copy()
        except Exception:
            pass

    @property
    def last_goal(self) -> np.ndarray:
        if self._last_goal is None:
            raise RuntimeError("Call reset() before accessing last_goal")
        return self._last_goal

    @property
    def last_achieved_goal(self) -> np.ndarray:
        if self._last_achieved_goal is None:
            raise RuntimeError("Call reset() before accessing last_achieved_goal")
        return self._last_achieved_goal

    @property
    def goal_distance(self) -> float:
        return float(np.linalg.norm(self.last_achieved_goal - self.last_goal))

    @property
    def is_success(self) -> bool:
        return self.goal_distance < self.success_threshold
