"""Evaluate the scripted expert success rate before collecting demos."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from langact.data.scripted_expert import collect_episode


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", default=["reach", "push", "pick_place"])
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    for task in args.tasks:
        success = 0
        steps = []
        for i in range(args.episodes):
            seed = args.seed + i
            episode = collect_episode(task, seed=seed, max_steps=args.max_steps)
            success += int(episode.success)
            steps.append(len(episode.actions))
            print(
                f"{task} seed={seed} success={episode.success} "
                f"steps={len(episode.actions)} instruction={episode.instruction!r}"
            )
        rate = success / args.episodes
        print(f"SUMMARY {task}: {success}/{args.episodes} = {rate:.1%}, mean_steps={sum(steps)/len(steps):.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
