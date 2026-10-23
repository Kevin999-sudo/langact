"""First local milestone: MuJoCo Fetch + goal-mask smoke test."""

from __future__ import annotations

import argparse
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import gymnasium as gym
import gymnasium_robotics  # noqa: F401
import mujoco
import numpy as np

from langact.envs.fetch_tasks import TASKS, list_fetch_envs, make_env


def check_raw_observation(task: str, seed: int) -> None:
    raw = make_env(task, mask_goal=False, seed=seed)
    try:
        obs, _ = raw.reset(seed=seed)
        if not isinstance(obs, dict):
            raise AssertionError(f"{task}: raw observation is not a dict")
        missing = {"observation", "achieved_goal", "desired_goal"} - set(obs)
        if missing:
            raise AssertionError(f"{task}: raw observation missing keys {sorted(missing)}")
        print(
            f"  raw keys={list(obs)} "
            f"observation={obs['observation'].shape} "
            f"goal={obs['desired_goal'].shape}"
        )
    finally:
        raw.close()


def check_masked_observation(task: str, seed: int, render: bool) -> None:
    env = make_env(
        task,
        mask_goal=True,
        seed=seed,
        render_mode="rgb_array" if render else None,
    )
    try:
        obs, _ = env.reset(seed=seed)
        if not isinstance(obs, np.ndarray):
            raise AssertionError(f"{task}: masked observation is not an ndarray")
        if obs.dtype != np.float32:
            raise AssertionError(f"{task}: masked observation dtype is {obs.dtype}")
        if obs.ndim != 1:
            raise AssertionError(f"{task}: masked observation is not flat")
        if not env.observation_space.contains(obs):
            raise AssertionError(f"{task}: observation outside declared space")

        action = env.action_space.sample()
        next_obs, reward, terminated, truncated, info = env.step(action)
        if not env.observation_space.contains(next_obs):
            raise AssertionError(f"{task}: next observation outside declared space")

        goal = env.last_goal
        achieved = env.last_achieved_goal
        if goal.shape != (3,) or achieved.shape != (3,):
            raise AssertionError(f"{task}: goal shape is not (3,)")
        if not np.isfinite(env.goal_distance):
            raise AssertionError(f"{task}: non-finite goal distance")

        print(
            f"  masked obs={obs.shape} goal_shape={goal.shape} "
            f"goal_distance={env.goal_distance:.3f} "
            f"success={env.is_success} reward={float(reward):.3f} "
            f"terminated={terminated} truncated={truncated}"
        )

        if render:
            try:
                frame = env.render()
                if frame is None:
                    print("  render: returned None")
                else:
                    print(f"  render: frame={np.asarray(frame).shape}")
            except Exception as exc:  # Windows offscreen rendering is version-sensitive.
                print(f"  render: skipped ({type(exc).__name__}: {exc})")
    finally:
        env.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--render", action="store_true", help="also test offscreen rendering")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    print("LangAct Local smoke test")
    print(f"python={platform.python_version()} platform={platform.platform()}")
    print(
        f"gymnasium={gym.__version__} mujoco={mujoco.__version__} "
        f"gymnasium_robotics={gymnasium_robotics.__version__}"
    )
    print(f"fetch_envs={list_fetch_envs()}")

    failures = 0
    for task in TASKS:
        print(f"[{task}]")
        try:
            check_raw_observation(task, args.seed)
            check_masked_observation(task, args.seed, args.render)
        except Exception as exc:
            failures += 1
            print(f"  FAILED: {type(exc).__name__}: {exc}")

    if failures:
        print(f"SMOKE TEST FAILED: {failures} task(s)")
        return 1
    print("SMOKE TEST PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
