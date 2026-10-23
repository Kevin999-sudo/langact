"""Reactive scripted PickAndPlace expert for DAgger.

Unlike the open-loop demonstration script, this controller can be queried at
arbitrary student states and can recover after the block is dropped.
"""

from __future__ import annotations

import numpy as np


def _grip_pos(env) -> np.ndarray:
    raw = env.unwrapped
    return raw._utils.get_site_xpos(raw.model, raw.data, "robot0:grip").copy()


def _object_pos(env) -> np.ndarray:
    raw = env.unwrapped
    return raw.generate_mujoco_observations()[1].copy()


class MemorylessPushExpert:
    """State-feedback pushing controller with no hidden phase state."""

    def act(self, env) -> np.ndarray:
        grip = _grip_pos(env)
        obj = _object_pos(env)
        goal = np.asarray(env.last_goal, dtype=np.float64)
        direction = goal[:2] - obj[:2]
        norm = float(np.linalg.norm(direction))
        if norm < 1e-8:
            direction = np.array([1.0, 0.0])
        else:
            direction = direction / norm
        # Aim slightly ahead of the block so contact is maintained while the
        # block moves; this is the same feedback rule used by the demo expert.
        target = np.array(
            [obj[0] + direction[0] * 0.02, obj[1] + direction[1] * 0.02, obj[2]]
        )
        action = np.zeros(4, dtype=np.float32)
        action[:3] = np.clip((target - grip) / 0.05, -1.0, 1.0)
        action[3] = -1.0
        return action


class ReactivePushExpert:
    """Approach behind the block, then push toward the goal with feedback."""

    def __init__(self, position_tol: float = 0.015):
        self.position_tol = position_tol
        self.phase = "approach"

    def reset(self) -> None:
        self.phase = "approach"

    def _move_action(self, grip: np.ndarray, target: np.ndarray) -> np.ndarray:
        action = np.zeros(4, dtype=np.float32)
        action[:3] = np.clip((np.asarray(target) - grip) / 0.05, -1.0, 1.0)
        action[3] = -1.0
        return action

    def act(self, env) -> np.ndarray:
        grip = _grip_pos(env)
        obj = _object_pos(env)
        goal = np.asarray(env.last_goal, dtype=np.float64)
        direction = goal[:2] - obj[:2]
        norm = float(np.linalg.norm(direction))
        if norm < 1e-8:
            direction = np.array([1.0, 0.0])
        else:
            direction = direction / norm
        behind = np.array(
            [obj[0] - direction[0] * 0.08, obj[1] - direction[1] * 0.08, obj[2]]
        )
        above = behind + np.array([0.0, 0.0, 0.15])

        if self.phase == "push" and np.linalg.norm(grip - behind) > 0.04:
            self.phase = "approach"

        if self.phase == "approach":
            if np.linalg.norm(grip - above) > self.position_tol:
                return self._move_action(grip, above)
            self.phase = "descend"

        if self.phase == "descend":
            if np.linalg.norm(grip - behind) > self.position_tol:
                return self._move_action(grip, behind)
            self.phase = "push"

        target = np.array(
            [obj[0] + direction[0] * 0.02, obj[1] + direction[1] * 0.02, obj[2]]
        )
        return self._move_action(grip, target)


class MemorylessPickPlaceExpert:
    """State-feedback expert with no hidden phase or counters.

    The action is a deterministic function of (gripper pose, block pose,
    gripper opening, goal), so DAgger labels are consistent for a
    feed-forward student.
    """

    def __init__(self, position_tol: float = 0.015):
        self.position_tol = position_tol

    def _move_action(self, grip: np.ndarray, target: np.ndarray, gripper: float) -> np.ndarray:
        action = np.zeros(4, dtype=np.float32)
        action[:3] = np.clip((np.asarray(target) - grip) / 0.05, -1.0, 1.0)
        action[3] = gripper
        return action

    def act(self, env) -> np.ndarray:
        raw = env.unwrapped
        grip = _grip_pos(env)
        obj = _object_pos(env)
        goal = np.asarray(env.last_goal, dtype=np.float64)
        table_z = float(raw.height_offset)
        gripper_state = raw.generate_mujoco_observations()[3]
        closed = bool(np.mean(gripper_state) < 0.02)
        lifted = bool(obj[2] > table_z + 0.025)
        grasped = bool(np.linalg.norm(obj - grip) < 0.05 and lifted and closed)

        if grasped:
            xy_error = float(np.linalg.norm(obj[:2] - goal[:2]))
            if xy_error > 0.025:
                target = np.array([goal[0], goal[1], max(obj[2], goal[2]) + 0.10])
                return self._move_action(grip, target, gripper=-1.0)
            if obj[2] > goal[2] + 0.02:
                target = np.array([goal[0], goal[1], goal[2] + 0.02])
                return self._move_action(grip, target, gripper=-1.0)
            target = np.array([goal[0], goal[1], goal[2] + 0.12])
            return self._move_action(grip, target, gripper=1.0)

        if lifted:
            # Block is in the air but not held; let it fall and re-approach.
            return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)

        above = obj + np.array([0.0, 0.0, 0.15])
        grasp = obj + np.array([0.0, 0.0, 0.02])
        if np.linalg.norm(grip - above) > self.position_tol:
            return self._move_action(grip, above, gripper=1.0)
        if np.linalg.norm(grip - grasp) > self.position_tol:
            return self._move_action(grip, grasp, gripper=1.0)
        if not closed:
            return self._move_action(grip, grasp, gripper=-1.0)
        return self._move_action(grip, obj + np.array([0.0, 0.0, 0.15]), gripper=-1.0)


class ReactivePickPlaceExpert:
    def __init__(self, position_tol: float = 0.015):
        self.position_tol = position_tol
        self.phase = "approach"
        self.close_steps = 0
        self.place_steps = 0

    def reset(self) -> None:
        self.phase = "approach"
        self.close_steps = 0
        self.place_steps = 0

    def _move_action(self, grip: np.ndarray, target: np.ndarray, gripper: float) -> np.ndarray:
        action = np.zeros(4, dtype=np.float32)
        action[:3] = np.clip((np.asarray(target) - grip) / 0.05, -1.0, 1.0)
        action[3] = gripper
        return action

    def act(self, env) -> np.ndarray:
        raw = env.unwrapped
        grip = _grip_pos(env)
        obj = _object_pos(env)
        goal = np.asarray(env.last_goal, dtype=np.float64)
        table_z = float(raw.height_offset)
        grasped = bool(np.linalg.norm(obj - grip) < 0.05 and obj[2] > table_z + 0.025)

        if self.phase in ("carry", "place", "retreat") and not grasped:
            # Lost the block; go back and pick it up again.
            self.phase = "approach"
            self.close_steps = 0
            self.place_steps = 0

        if grasped:
            self.phase = "carry"
            xy_error = float(np.linalg.norm(obj[:2] - goal[:2]))
            if xy_error > 0.025:
                target = np.array([goal[0], goal[1], max(obj[2], goal[2]) + 0.10])
                return self._move_action(grip, target, gripper=-1.0)
            if obj[2] > goal[2] + 0.02:
                target = np.array([goal[0], goal[1], goal[2] + 0.02])
                return self._move_action(grip, target, gripper=-1.0)
            self.phase = "place"
            self.place_steps += 1
            if self.place_steps >= 10:
                self.phase = "retreat"
            return self._move_action(grip, np.array([goal[0], goal[1], goal[2] + 0.12]), gripper=1.0)

        if self.phase == "retreat":
            # Success was not recorded; restart the approach.
            self.phase = "approach"

        if obj[2] > table_z + 0.02:
            # Block is falling; wait with an open gripper until it lands.
            return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)

        above = obj + np.array([0.0, 0.0, 0.15])
        grasp = obj + np.array([0.0, 0.0, 0.02])

        if self.phase == "approach":
            if np.linalg.norm(grip - above) > self.position_tol:
                return self._move_action(grip, above, gripper=1.0)
            self.phase = "descend"

        if self.phase == "descend":
            if np.linalg.norm(grip - grasp) > self.position_tol:
                return self._move_action(grip, grasp, gripper=1.0)
            self.phase = "close"
            self.close_steps = 0

        if self.phase == "close":
            self.close_steps += 1
            if self.close_steps >= 10:
                self.phase = "lift"
            return self._move_action(grip, grasp, gripper=-1.0)

        if self.phase == "lift":
            target = obj + np.array([0.0, 0.0, 0.20])
            if obj[2] > table_z + 0.05:
                self.phase = "carry"
            return self._move_action(grip, target, gripper=-1.0)

        # Fallback: approach current object.
        self.phase = "approach"
        return self._move_action(grip, above, gripper=1.0)
