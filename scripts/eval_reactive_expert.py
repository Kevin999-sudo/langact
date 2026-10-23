"""Evaluate the reactive PickAndPlace expert from reset."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from langact.envs.fetch_tasks import make_env
from langact.envs.language_templates import ALL_RELATIONS, goal_for_relation
from langact.posttrain.reactive_expert import (
    MemorylessPickPlaceExpert,
    ReactivePickPlaceExpert,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=150)
    parser.add_argument("--expert", choices=("memoryless", "phase"), default="memoryless")
    args = parser.parse_args()

    for relation in ALL_RELATIONS:
        wins = 0
        steps = []
        for seed in range(args.seeds):
            env = make_env("pick_place", mask_goal=True, seed=seed, max_episode_steps=args.max_steps)
            expert = (
                MemorylessPickPlaceExpert()
                if args.expert == "memoryless"
                else ReactivePickPlaceExpert()
            )
            try:
                env.reset(seed=seed)
                raw = env.unwrapped
                reference = raw.initial_gripper_xpos.copy()
                reference[2] = raw.height_offset
                env.set_goal(goal_for_relation(reference, relation))
                success = False
                for step in range(args.max_steps):
                    action = expert.act(env)
                    _, _, terminated, truncated, info = env.step(action)
                    if bool(info.get("is_success", env.is_success)):
                        success = True
                        break
                    if terminated or truncated:
                        break
                wins += int(success)
                steps.append(step + 1)
            finally:
                env.close()
        print(f"{relation:12s} {wins}/{args.seeds} mean_steps={np.mean(steps):.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
