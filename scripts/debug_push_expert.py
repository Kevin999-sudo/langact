"""Trace the reactive Push expert."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from langact.envs.fetch_tasks import make_env
from langact.envs.language_templates import goal_for_relation
from langact.posttrain.reactive_expert import ReactivePushExpert, _grip_pos, _object_pos


def main() -> int:
    env = make_env("push", mask_goal=True, seed=0, max_episode_steps=120)
    expert = ReactivePushExpert()
    try:
        env.reset(seed=0)
        raw = env.unwrapped
        reference = raw.initial_gripper_xpos.copy()
        reference[2] = raw.height_offset
        env.set_goal(goal_for_relation(reference, "left"))
        for step in range(80):
            grip = _grip_pos(env)
            obj = _object_pos(env)
            action = expert.act(env)
            print(
                f"{step:3d} phase={expert.phase:8s} a={np.round(action,2)} "
                f"grip={np.round(grip,3)} obj={np.round(obj,3)} "
                f"dist={np.linalg.norm(grip-obj):.3f}"
            )
            _, _, terminated, truncated, info = env.step(action)
            if bool(info.get("is_success", env.is_success)):
                print("SUCCESS", step)
                return 0
            if terminated or truncated:
                print("DONE", step, info)
                return 1
        print("NO SUCCESS")
        return 1
    finally:
        env.close()


if __name__ == "__main__":
    raise SystemExit(main())
