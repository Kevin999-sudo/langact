"""Collect balanced successful demonstrations over a discrete relation set."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from langact.data.scripted_expert import collect_episode
from langact.envs.language_templates import ALL_RELATIONS


def collect_task(
    task: str,
    out_dir: Path,
    relations: list[str],
    episodes_per_relation: int,
    seed: int,
    max_steps: int,
    overwrite: bool,
) -> dict:
    task_dir = out_dir / task
    index_path = task_dir / "index.jsonl"
    if index_path.exists() and not overwrite:
        raise FileExistsError(
            f"{index_path} already exists; use a new --out or pass --overwrite explicitly"
        )
    task_dir.mkdir(parents=True, exist_ok=True)
    if overwrite:
        for old in task_dir.glob("episode_*.npz"):
            old.unlink()
        if index_path.exists():
            index_path.unlink()

    relation_counts: Counter[str] = Counter()
    total_successes = 0
    total_attempts = 0
    with index_path.open("w", encoding="utf-8") as index_file:
        for relation_index, relation in enumerate(relations):
            successes = 0
            attempts = 0
            max_attempts = episodes_per_relation * 2
            while successes < episodes_per_relation and attempts < max_attempts:
                episode_seed = seed + relation_index * 10_000 + attempts
                attempts += 1
                total_attempts += 1
                episode = collect_episode(
                    task,
                    seed=episode_seed,
                    max_steps=max_steps,
                    relation=relation,
                )
                if not episode.success:
                    print(
                        f"  skip failed attempt task={task} relation={relation} "
                        f"seed={episode_seed}"
                    )
                    continue

                arrays = episode.as_arrays()
                path = task_dir / f"episode_{total_successes:04d}.npz"
                np.savez_compressed(path, **arrays)
                record = {
                    "path": str(path.as_posix()),
                    "task": task,
                    "seed": episode_seed,
                    "steps": len(episode.actions),
                    "success": True,
                    "instruction": episode.instruction,
                    "relation": episode.relation,
                    "goal": episode.goal.tolist(),
                    "object_start": episode.object_start.tolist(),
                }
                index_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                relation_counts[relation] += 1
                total_successes += 1
                successes += 1
            if successes < episodes_per_relation:
                raise RuntimeError(
                    f"task={task} relation={relation}: only {successes}/{episodes_per_relation} "
                    f"successful episodes after {attempts} attempts"
                )
            print(
                f"  task={task} relation={relation} collected={successes}/"
                f"{episodes_per_relation} attempts={attempts}"
            )

    metadata = {
        "task": task,
        "episodes": total_successes,
        "attempts": total_attempts,
        "episodes_per_relation": episodes_per_relation,
        "relations": relations,
        "max_steps": max_steps,
        "seed": seed,
        "relation_counts": dict(sorted(relation_counts.items())),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    (task_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return metadata


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", default=["reach", "push", "pick_place"])
    parser.add_argument("--relations", nargs="+", default=list(ALL_RELATIONS))
    parser.add_argument("--episodes-per-relation", type=int, default=15)
    parser.add_argument("--max-steps", type=int, default=120)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("data/demos"))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for task in args.tasks:
        print(
            f"[{task}] collecting {args.episodes_per_relation} episodes × "
            f"{len(args.relations)} relations"
        )
        summary[task] = collect_task(
            task=task,
            out_dir=args.out,
            relations=args.relations,
            episodes_per_relation=args.episodes_per_relation,
            seed=args.seed,
            max_steps=args.max_steps,
            overwrite=args.overwrite,
        )
    summary_path = args.out / "summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"wrote {summary_path}")
    for task, meta in summary.items():
        print(f"{task}: {meta['episodes']} episodes, relations={meta['relation_counts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
