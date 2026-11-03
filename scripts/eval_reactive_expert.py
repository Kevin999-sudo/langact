"""Evaluate a reactive scripted expert under the same fresh-seed protocol as the policies.

DAgger can only pull a policy toward the expert, so the expert's own success rate
is the ceiling of any DAgger gain. This uses the same seed range, trivial-start
skip rule and perturbation switch as ``scripts/evaluate_fresh.py`` so the two
numbers are directly comparable.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from langact.envs.fetch_tasks import make_env
from langact.envs.language_templates import ALL_RELATIONS, goal_for_relation
from langact.envs.state_perturbations import get_spec
from langact.posttrain.reactive_expert import (
    MemorylessPickPlaceExpert,
    ReactivePickPlaceExpert,
)

EXPERTS = {"memoryless": MemorylessPickPlaceExpert, "phase": ReactivePickPlaceExpert}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="pick_place")
    parser.add_argument("--episodes-per-relation", type=int, default=50)
    parser.add_argument("--max-attempts-factor", type=int, default=4)
    parser.add_argument("--seed", type=int, default=100_000)
    parser.add_argument("--max-steps", type=int, default=150)
    parser.add_argument("--trivial-threshold", type=float, default=0.08)
    parser.add_argument("--expert", choices=tuple(EXPERTS), default="memoryless")
    parser.add_argument("--perturbation", default="nominal")
    parser.add_argument("--out", type=Path, default=Path("results/expert_pick_place"))
    args = parser.parse_args()

    get_spec(args.perturbation)
    expert_cls = EXPERTS[args.expert]
    records = []

    for relation_index, relation in enumerate(ALL_RELATIONS):
        wins = 0
        evaluated = 0
        attempts = 0
        skipped = 0
        steps: list[int] = []
        while evaluated < args.episodes_per_relation and attempts < args.max_attempts_factor * args.episodes_per_relation:
            seed = args.seed + relation_index * 10_000 + attempts
            attempts += 1
            env = make_env(
                args.task,
                mask_goal=True,
                seed=seed,
                max_episode_steps=args.max_steps,
                perturbation=args.perturbation,
            )
            expert = expert_cls()
            try:
                env.reset(seed=seed)
                reference = env.unwrapped.initial_gripper_xpos.copy()
                if args.task != "reach":
                    reference[2] = env.unwrapped.height_offset
                env.set_goal(goal_for_relation(reference, relation))
                if float(np.linalg.norm(env.last_achieved_goal - env.last_goal)) < args.trivial_threshold:
                    skipped += 1
                    continue

                success = False
                step = 0
                for step in range(args.max_steps):
                    action = expert.act(env)
                    _, _, terminated, truncated, info = env.step(action)
                    if bool(info.get("is_success", env.is_success)):
                        success = True
                        break
                    if terminated or truncated:
                        break
                evaluated += 1
                wins += int(success)
                steps.append(step + 1)
                records.append(
                    {
                        "relation": relation,
                        "seed": seed,
                        "success": bool(success),
                        "steps": step + 1,
                    }
                )
            finally:
                env.close()
        rate = wins / evaluated if evaluated else float("nan")
        print(
            f"{relation:12s} {wins}/{evaluated} ({rate:.1%}) "
            f"skipped_trivial={skipped} mean_steps={np.mean(steps):.1f}"
        )

    total = len(records)
    summary = {
        "task": args.task,
        "episodes": total,
        "successes": sum(int(r["success"]) for r in records),
        "success_rate": sum(int(r["success"]) for r in records) / total if total else None,
        "perturbation": args.perturbation,
        "expert": args.expert,
        "mean_steps": float(np.mean([r["steps"] for r in records])) if records else None,
        "by_relation": {
            relation: {
                "episodes": sum(1 for r in records if r["relation"] == relation),
                "successes": sum(1 for r in records if r["relation"] == relation and r["success"]),
            }
            for relation in ALL_RELATIONS
        },
    }
    print(json.dumps({k: v for k, v in summary.items() if k != "by_relation"}, indent=2))
    args.out.mkdir(parents=True, exist_ok=True)
    out_path = args.out / f"{args.task}_expert_eval.json"
    protocol = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    out_path.write_text(
        json.dumps({"summary": summary, "protocol": protocol, "results": records}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"saved {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
