"""Check the scripted expert on every discrete relation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from langact.data.scripted_expert import collect_episode
from langact.envs.language_templates import ALL_RELATIONS


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", default=["reach", "push", "pick_place"])
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=120)
    args = parser.parse_args()

    for task in args.tasks:
        print(f"[{task}]")
        for relation in ALL_RELATIONS:
            wins = 0
            steps = []
            for i in range(args.seeds):
                episode = collect_episode(
                    task,
                    seed=i,
                    max_steps=args.max_steps,
                    relation=relation,
                )
                wins += int(episode.success)
                steps.append(len(episode.actions))
            print(
                f"  {relation:12s} {wins}/{args.seeds} "
                f"mean_steps={sum(steps)/len(steps):.1f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
