"""Probe Push controller variants."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from langact.envs.fetch_tasks import make_env


def grip_pos(env):
    raw = env.unwrapped
    return raw._utils.get_site_xpos(raw.model, raw.data, "robot0:grip").copy()


def object_pos(env):
    raw = env.unwrapped
    return raw.generate_mujoco_observations()[1].copy()


def move_to(env, target, gripper, steps=60, tol=0.01):
    target = np.asarray(target, dtype=np.float64)
    for _ in range(steps):
        delta = target - grip_pos(env)
        if np.linalg.norm(delta) < tol:
            return True
        action = np.zeros(4, dtype=np.float32)
        action[:3] = np.clip(delta / 0.05, -1.0, 1.0)
        action[3] = gripper
        _, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            return bool(info.get("is_success", False))
    return False


def hold(env, gripper, steps=12):
    action = np.zeros(4, dtype=np.float32)
    action[3] = gripper
    for _ in range(steps):
        _, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            return


def trial(seed: int, gripper: float, behind: float, z_offset: float, feedback: bool) -> bool:
    env = make_env("push", mask_goal=True, seed=seed)
    try:
        env.reset(seed=seed)
        obj = object_pos(env)
        goal = env.last_goal.copy()
        direction = goal[:2] - obj[:2]
        norm = np.linalg.norm(direction)
        direction = direction / norm if norm > 1e-6 else np.array([1.0, 0.0])
        behind_xy = obj[:2] - direction * behind
        move_to(env, np.array([behind_xy[0], behind_xy[1], obj[2] + 0.15]), gripper)
        move_to(env, np.array([behind_xy[0], behind_xy[1], obj[2] + z_offset]), gripper)
        if feedback:
            for _ in range(60):
                obj = object_pos(env)
                goal = env.last_goal.copy()
                direction = goal[:2] - obj[:2]
                norm = np.linalg.norm(direction)
                if norm < 0.05:
                    return True
                direction = direction / norm
                target = np.array([obj[0] - direction[0] * behind, obj[1] - direction[1] * behind, obj[2] + z_offset])
                action = np.zeros(4, dtype=np.float32)
                action[:3] = np.clip((target - grip_pos(env)) / 0.05, -1.0, 1.0)
                action[3] = gripper
                _, _, terminated, truncated, info = env.step(action)
                if info.get("is_success", False):
                    return True
                if terminated or truncated:
                    return bool(info.get("is_success", False))
            return False
        move_to(env, np.array([goal[0], goal[1], obj[2] + z_offset]), gripper, steps=50)
        return bool(env.is_success)
    finally:
        env.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=10)
    args = parser.parse_args()
    configs = [
        ("closed", -1.0, 0.08, 0.02, False),
        ("open", 1.0, 0.08, 0.02, False),
        ("closed", -1.0, 0.05, 0.02, False),
        ("closed", -1.0, 0.12, 0.02, False),
        ("closed-fb", -1.0, 0.08, 0.02, True),
        ("open-fb", 1.0, 0.08, 0.02, True),
        ("closed-fb-z0", -1.0, 0.08, 0.0, True),
        ("closed-fb-z4", -1.0, 0.08, 0.04, True),
    ]
    for name, gripper, behind, z_offset, feedback in configs:
        wins = 0
        for i in range(args.episodes):
            wins += int(trial(i, gripper, behind, z_offset, feedback))
        print(f"{name}: {wins}/{args.episodes} = {wins/args.episodes:.0%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
