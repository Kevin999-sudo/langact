"""Development probe for the Fetch PickAndPlace scripted expert."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from langact.envs.fetch_tasks import make_env


def grip_pos(env) -> np.ndarray:
    raw = env.unwrapped
    return raw._utils.get_site_xpos(raw.model, raw.data, "robot0:grip").copy()


def object_pos(env) -> np.ndarray:
    raw = env.unwrapped
    return raw.generate_mujoco_observations()[1].copy()


def move_to(env, target: np.ndarray, gripper: float = 0.0, steps: int = 80, tol: float = 0.008):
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


def hold_gripper(env, value: float, steps: int = 12) -> None:
    action = np.zeros(4, dtype=np.float32)
    action[3] = value
    for _ in range(steps):
        _, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            break


def trial(z_offset: float, seed: int) -> tuple[float, float, bool]:
    env = make_env("pick_place", mask_goal=True, seed=seed)
    try:
        env.reset(seed=seed)
        obj = object_pos(env)
        # Fetch gripper convention: +1 opens, -1 closes.
        move_to(env, obj + np.array([0.0, 0.0, 0.15]), gripper=1.0)
        move_to(env, obj + np.array([0.0, 0.0, z_offset]), gripper=1.0)
        hold_gripper(env, -1.0, 15)
        before = float(object_pos(env)[2])
        move_to(env, obj + np.array([0.0, 0.0, 0.25]), gripper=-1.0, steps=40)
        after = float(object_pos(env)[2])
        return before, after, after - before > 0.03
    finally:
        env.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    for offset in (0.02, 0.05, 0.08, 0.10, 0.12, 0.15):
        before, after, lifted = trial(offset, args.seed)
        print(f"z_offset={offset:.2f} before={before:.3f} after={after:.3f} lifted={lifted}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
