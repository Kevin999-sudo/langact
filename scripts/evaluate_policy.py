"""Evaluate a trained language-conditioned policy on a composition split."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from langact.data.dataset import DemoIndex, split_by_relation
from langact.envs.language_templates import COMPOSITION_SPLIT
from langact.eval.policy_eval import evaluate_entries, load_policy, summarize


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="pick_place")
    parser.add_argument("--data", type=Path, default=Path("data/demos"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=120)
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument("--split", choices=("train", "test"), default="test")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()

    index = DemoIndex.load(args.data / args.task, args.task)
    train_entries, test_entries = split_by_relation(
        index,
        test_relations=set(COMPOSITION_SPLIT["test_unseen"]),
    )
    entries = test_entries if args.split == "test" else train_entries
    if args.limit is not None:
        entries = entries[: args.limit]
    policy, vocab, obs_mean, obs_std, _ = load_policy(args.checkpoint)
    results = evaluate_entries(
        args.task,
        entries,
        policy,
        vocab,
        obs_mean,
        obs_std,
        max_steps=args.max_steps,
        deterministic=not args.stochastic,
    )
    summary = summarize(results)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    for row in results:
        print(
            f"seed={row['seed']} success={row['success']} steps={row['steps']} "
            f"relation={row['relation']} instruction={row['instruction']!r}"
        )
    args.out.mkdir(parents=True, exist_ok=True)
    out_path = args.out / f"{args.task}_{args.split}_eval.json"
    out_path.write_text(
        json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"saved {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
