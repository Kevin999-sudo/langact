"""Trace one policy rollout against the recorded expert episode."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch

from langact.envs.fetch_tasks import make_env
from langact.eval.policy_eval import load_policy


def grip_pos(env):
    raw = env.unwrapped
    return raw._utils.get_site_xpos(raw.model, raw.data, "robot0:grip").copy()


def object_pos(env):
    raw = env.unwrapped
    return raw.generate_mujoco_observations()[1].copy()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="pick_place")
    parser.add_argument("--data", type=Path, default=Path("data/demos"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/pick_place_bc.pt"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=120)
    args = parser.parse_args()

    index = [
        json.loads(line)
        for line in (args.data / args.task / "index.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    entry = next(e for e in index if e["seed"] == args.seed)
    instruction = entry["instruction"]
    policy, vocab, obs_mean, obs_std, checkpoint = load_policy(args.checkpoint)
    print("instruction", instruction, "relation", entry["relation"], "goal", entry["goal"])

    demo = np.load(entry["path"], allow_pickle=False)
    print("expert first actions", demo["actions"][:8])

    env = make_env(args.task, mask_goal=True, seed=args.seed, max_episode_steps=args.max_steps)
    try:
        obs, _ = env.reset(seed=args.seed)
        env.set_goal(np.asarray(entry["goal"], dtype=np.float64))
        text = torch.from_numpy(vocab.encode(instruction)).unsqueeze(0)
        for step in range(args.max_steps):
            normalized = ((obs - obs_mean) / obs_std).astype(np.float32)
            action = policy.act(
                torch.from_numpy(normalized).unsqueeze(0), text, deterministic=True
            )[0, 0].numpy()
            obj = object_pos(env)
            grip = grip_pos(env)
            print(
                f"step={step:3d} action={np.round(action,2)} "
                f"grip={np.round(grip,2)} obj={np.round(obj,2)} "
                f"obj_z={obj[2]:.3f} dist={np.linalg.norm(grip-obj):.3f}"
            )
            obs, _, terminated, truncated, info = env.step(action)
            if bool(info.get("is_success", env.is_success)):
                print("SUCCESS", step)
                return 0
            if terminated or truncated:
                print("TERMINATED", step, info)
                return 1
        print("NO SUCCESS")
        return 1
    finally:
        env.close()


if __name__ == "__main__":
    raise SystemExit(main())
