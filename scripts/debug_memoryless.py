"""Trace the memoryless expert on one episode."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from langact.envs.fetch_tasks import make_env
from langact.envs.language_templates import goal_for_relation
from langact.posttrain.reactive_expert import (
    MemorylessPickPlaceExpert,
    _grip_pos,
    _object_pos,
)


def main() -> int:
    env = make_env("pick_place", mask_goal=True, seed=0, max_episode_steps=150)
    expert = MemorylessPickPlaceExpert()
    try:
        env.reset(seed=0)
        raw = env.unwrapped
        reference = raw.initial_gripper_xpos.copy()
        reference[2] = raw.height_offset
        env.set_goal(goal_for_relation(reference, "left"))
        for step in range(60):
            grip = _grip_pos(env)
            obj = _object_pos(env)
            gstate = raw.generate_mujoco_observations()[3]
            action = expert.act(env)
            lifted = bool(obj[2] > raw.height_offset + 0.025)
            closed = bool(np.mean(gstate) < 0.02)
            grasped = bool(np.linalg.norm(obj - grip) < 0.05 and lifted and closed)
            print(
                f"{step:3d} a={np.round(action,2)} grip={np.round(grip,3)} "
                f"obj={np.round(obj,3)} gs={np.round(gstate,3)} "
                f"closed={closed} lifted={lifted} grasped={grasped}"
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
