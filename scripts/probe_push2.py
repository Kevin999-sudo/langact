"""Second Push probe: feedback targets slightly ahead of the block."""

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
        _, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            return True
    return False


def trial(seed: int, gripper: float, behind: float, z_offset: float, ahead: float) -> bool:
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
        for _ in range(60):
            obj = object_pos(env)
            goal = env.last_goal.copy()
            direction = goal[:2] - obj[:2]
            norm = np.linalg.norm(direction)
            if norm < 0.05:
                return True
            direction = direction / norm
            target = np.array([obj[0] + direction[0] * ahead, obj[1] + direction[1] * ahead, obj[2] + z_offset])
            action = np.zeros(4, dtype=np.float32)
            action[:3] = np.clip((target - grip_pos(env)) / 0.05, -1.0, 1.0)
            action[3] = gripper
            _, _, terminated, truncated, info = env.step(action)
            if info.get("is_success", False):
                return True
            if terminated or truncated:
                return bool(info.get("is_success", False))
        return bool(env.is_success)
    finally:
        env.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=6)
    args = parser.parse_args()
    configs = [
        ("ahead0", -1.0, 0.08, 0.02, 0.00),
        ("ahead1", -1.0, 0.08, 0.02, 0.01),
        ("ahead2", -1.0, 0.08, 0.02, 0.02),
        ("ahead3", -1.0, 0.08, 0.02, 0.03),
        ("ahead2-z0", -1.0, 0.08, 0.00, 0.02),
        ("ahead2-z4", -1.0, 0.08, 0.04, 0.02),
        ("ahead2-open", 1.0, 0.08, 0.02, 0.02),
        ("ahead2-b05", -1.0, 0.05, 0.02, 0.02),
        ("ahead2-b12", -1.0, 0.12, 0.02, 0.02),
    ]
    for name, gripper, behind, z_offset, ahead in configs:
        wins = 0
        for i in range(args.episodes):
            wins += int(trial(i, gripper, behind, z_offset, ahead))
        print(f"{name}: {wins}/{args.episodes} = {wins/args.episodes:.0%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
