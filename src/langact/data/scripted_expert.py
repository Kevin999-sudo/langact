"""Scripted experts for Fetch Reach / Push / PickAndPlace.

Fetch gripper convention: action[3] > 0 opens the gripper, < 0 closes it.
The expert is allowed to read the goal; the policy wrapper is not.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from langact.envs.fetch_tasks import make_env
from langact.envs.language_templates import (
    goal_for_relation,
    instruction_for_goal,
    relation_from_delta,
)


@dataclass
class Episode:
    task: str
    instruction: str
    relation: str = ""
    observations: list[np.ndarray] = field(default_factory=list)
    actions: list[np.ndarray] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)
    terminated: list[bool] = field(default_factory=list)
    truncated: list[bool] = field(default_factory=list)
    goal: np.ndarray | None = None
    object_start: np.ndarray | None = None
    success: bool = False

    def as_arrays(self) -> dict[str, np.ndarray | str | bool]:
        actions = (
            np.stack(self.actions).astype(np.float32)
            if self.actions
            else np.zeros((0, 4), dtype=np.float32)
        )
        return {
            "task": self.task,
            "instruction": self.instruction,
            "relation": self.relation,
            "observations": np.stack(self.observations).astype(np.float32),
            "actions": actions,
            "rewards": np.asarray(self.rewards, dtype=np.float32),
            "terminated": np.asarray(self.terminated, dtype=bool),
            "truncated": np.asarray(self.truncated, dtype=bool),
            "goal": self.goal.astype(np.float32),
            "object_start": self.object_start.astype(np.float32),
            "success": bool(self.success),
        }


def _grip_pos(env) -> np.ndarray:
    raw = env.unwrapped
    return raw._utils.get_site_xpos(raw.model, raw.data, "robot0:grip").copy()


def _object_pos(env) -> np.ndarray:
    raw = env.unwrapped
    return raw.generate_mujoco_observations()[1].copy()


class ScriptedExpert:
    def __init__(self, task: str, max_steps: int = 100, tol: float = 0.01):
        self.task = task
        self.max_steps = max_steps
        self.tol = tol
        self.episode: Episode | None = None
        self._steps = 0
        self._done = False

    def _reset_episode(self, env, seed: int, relation: str | None = None) -> None:
        obs, _ = env.reset(seed=seed)
        raw = env.unwrapped
        object_start = _object_pos(env) if self.task != "reach" else np.zeros(0, dtype=np.float32)
        # Goals are fixed in the robot's initial frame, not relative to the
        # movable object.  Otherwise a feed-forward policy cannot recover the
        # goal after the object starts moving.
        reference = raw.initial_gripper_xpos.copy()
        if self.task != "reach":
            reference[2] = raw.height_offset
        if relation is None:
            goal = env.last_goal.copy()
            relation = relation_from_delta(
                float(goal[0] - reference[0]),
                float(goal[1] - reference[1]),
            )
        else:
            goal = goal_for_relation(reference, relation)
            env.set_goal(goal)
        instruction = instruction_for_goal(
            self.task,
            goal,
            reference,
            rng=np.random.default_rng(seed),
            relation=relation,
        )
        self.episode = Episode(
            task=self.task,
            instruction=instruction,
            relation=relation,
            goal=goal,
            object_start=object_start,
        )
        self.episode.observations.append(np.asarray(obs, dtype=np.float32).copy())
        self._steps = 0
        self._done = False

    def _step(self, env, action: np.ndarray) -> bool:
        if self._done:
            return True
        obs, reward, terminated, truncated, info = env.step(action)
        self.episode.observations.append(np.asarray(obs, dtype=np.float32).copy())
        self.episode.actions.append(np.asarray(action, dtype=np.float32).copy())
        self.episode.rewards.append(float(reward))
        self.episode.terminated.append(bool(terminated))
        self.episode.truncated.append(bool(truncated))
        self.episode.success = bool(info.get("is_success", env.is_success))
        self._steps += 1
        self._done = bool(
            terminated
            or truncated
            or self.episode.success
            or self._steps >= self.max_steps
        )
        return self._done

    def _move_to(self, env, target: np.ndarray, gripper: float, max_steps: int = 60) -> bool:
        target = np.asarray(target, dtype=np.float64)
        for _ in range(max_steps):
            if self._done:
                return self.episode.success
            delta = target - _grip_pos(env)
            if np.linalg.norm(delta) < self.tol:
                return True
            action = np.zeros(4, dtype=np.float32)
            action[:3] = np.clip(delta / 0.05, -1.0, 1.0)
            action[3] = gripper
            self._step(env, action)
        return False

    def _hold(self, env, gripper: float, steps: int = 12) -> None:
        action = np.zeros(4, dtype=np.float32)
        action[3] = gripper
        for _ in range(steps):
            if self._done:
                return
            self._step(env, action)

    def _run_reach(self, env) -> None:
        goal = self.episode.goal
        self._move_to(env, goal, gripper=0.0, max_steps=self.max_steps)

    def _run_push(self, env) -> None:
        obj = _object_pos(env)
        goal = self.episode.goal
        direction = goal[:2] - obj[:2]
        norm = np.linalg.norm(direction)
        if norm < 1e-6:
            direction = np.array([1.0, 0.0])
        else:
            direction = direction / norm
        behind = obj[:2] - direction * 0.08
        push_z = obj[2]
        self._move_to(env, np.array([behind[0], behind[1], obj[2] + 0.15]), gripper=-1.0)
        self._move_to(env, np.array([behind[0], behind[1], push_z]), gripper=-1.0)

        # Feedback push: aim slightly ahead of the block so contact is maintained
        # while the block moves toward the goal.  A fixed behind-point target
        # tends to lose contact after the first few steps.
        for _ in range(60):
            if self._done:
                return
            obj = _object_pos(env)
            goal = self.episode.goal
            direction = goal[:2] - obj[:2]
            norm = np.linalg.norm(direction)
            if norm < 0.05:
                return
            direction = direction / norm
            target = np.array(
                [obj[0] + direction[0] * 0.02, obj[1] + direction[1] * 0.02, obj[2]]
            )
            action = np.zeros(4, dtype=np.float32)
            action[:3] = np.clip((target - _grip_pos(env)) / 0.05, -1.0, 1.0)
            action[3] = -1.0
            self._step(env, action)

    def _run_pick_place(self, env) -> None:
        obj = _object_pos(env)
        goal = self.episode.goal
        # Open, approach from above, descend, close, lift.
        self._move_to(env, obj + np.array([0.0, 0.0, 0.15]), gripper=1.0)
        self._move_to(env, obj + np.array([0.0, 0.0, 0.02]), gripper=1.0)
        self._hold(env, -1.0, steps=15)
        self._move_to(env, obj + np.array([0.0, 0.0, 0.25]), gripper=-1.0)
        # Move above the goal and descend while holding the block.
        raw = env.unwrapped
        in_air = bool(goal[2] > float(raw.height_offset) + 0.05)
        above_goal = np.array([goal[0], goal[1], max(goal[2], obj[2]) + 0.15])
        self._move_to(env, above_goal, gripper=-1.0)
        self._move_to(env, np.array([goal[0], goal[1], goal[2] + 0.02]), gripper=-1.0)
        if in_air:
            # The goal is above the table; opening would drop the block.
            self._hold(env, -1.0, steps=5)
            return
        self._hold(env, 1.0, steps=12)
        self._move_to(env, np.array([goal[0], goal[1], goal[2] + 0.12]), gripper=1.0, max_steps=20)

    def run(self, env, seed: int = 0, relation: str | None = None) -> Episode:
        self._reset_episode(env, seed, relation=relation)
        if self.task == "reach":
            self._run_reach(env)
        elif self.task == "push":
            self._run_push(env)
        elif self.task == "pick_place":
            self._run_pick_place(env)
        else:
            raise ValueError(f"Unknown task {self.task!r}")
        return self.episode


def collect_episode(
    task: str,
    seed: int = 0,
    max_steps: int = 100,
    relation: str | None = None,
) -> Episode:
    env = make_env(task, mask_goal=True, seed=seed, max_episode_steps=max_steps)
    try:
        return ScriptedExpert(task, max_steps=max_steps).run(
            env, seed=seed, relation=relation
        )
    finally:
        env.close()
