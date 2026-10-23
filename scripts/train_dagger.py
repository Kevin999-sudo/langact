"""DAgger fine-tuning for a language-conditioned BC policy."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader

from langact.data.dataset import (
    CorrectionDataset,
    DemoIndex,
    TransitionDataset,
    split_by_relation,
)
from langact.envs.language_templates import COMPOSITION_SPLIT
from langact.eval.policy_eval import evaluate_entries, load_policy, summarize
from langact.posttrain.dagger import (
    collect_corrections,
    collect_corrections_push,
    collect_corrections_reactive,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="pick_place")
    parser.add_argument("--data", type=Path, default=Path("data/demos"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/pick_place_bc.pt"))
    parser.add_argument("--out", type=Path, default=Path("checkpoints"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--expert", choices=("retrieval", "reactive", "push"), default="reactive")
    parser.add_argument("--rollouts-per-relation", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=150)
    parser.add_argument("--distance-threshold", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-test", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    policy, vocab, obs_mean, obs_std, checkpoint = load_policy(args.checkpoint)
    if checkpoint["config"].get("chunk_size", 1) != 1:
        raise ValueError("DAgger currently expects a chunk_size=1 checkpoint")

    index = DemoIndex.load(args.data / args.task, args.task)
    train_entries, test_entries = split_by_relation(
        index, test_relations=set(COMPOSITION_SPLIT["test_unseen"])
    )
    policy.eval()
    correction_goals = None
    correction_prev_actions = None
    if args.expert == "push":
        (
            corrections_obs,
            corrections_actions,
            corrections_texts,
            correction_goals,
            correction_prev_actions,
            stats,
        ) = collect_corrections_push(
            args.task,
            train_entries,
            policy,
            vocab,
            obs_mean,
            obs_std,
            rollouts_per_relation=args.rollouts_per_relation,
            max_steps=args.max_steps,
        )
    elif args.expert == "reactive":
        corrections_obs, corrections_actions, corrections_texts, stats = (
            collect_corrections_reactive(
                args.task,
                train_entries,
                policy,
                vocab,
                obs_mean,
                obs_std,
                rollouts_per_relation=args.rollouts_per_relation,
                max_steps=args.max_steps,
            )
        )
    else:
        corrections_obs, corrections_actions, corrections_texts, stats = collect_corrections(
            args.task,
            train_entries,
            policy,
            vocab,
            obs_mean,
            obs_std,
            rollouts_per_relation=args.rollouts_per_relation,
            max_steps=args.max_steps,
            distance_threshold=args.distance_threshold,
        )
    print(f"dagger stats: {stats}")

    demo_ds = TransitionDataset(
        train_entries,
        chunk_size=1,
        vocab=vocab,
        obs_mean=obs_mean,
        obs_std=obs_std,
    )
    correction_ds = CorrectionDataset(
        corrections_obs,
        corrections_actions,
        corrections_texts,
        vocab=vocab,
        obs_mean=obs_mean,
        obs_std=obs_std,
        goals=correction_goals,
        prev_actions=correction_prev_actions,
    )
    dataset = ConcatDataset([demo_ds, correction_ds])
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)

    optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr)
    policy.train()
    for epoch in range(1, args.epochs + 1):
        losses = []
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = policy.nll_loss(
                batch["obs"],
                batch["text"],
                batch["action"],
                batch["goal"],
                batch["prev_action"],
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.item()))
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(f"epoch={epoch:3d} loss={np.mean(losses):.4f}")

    policy.eval()
    checkpoint["model_state"] = policy.state_dict()
    checkpoint["posttrain"] = {"method": "dagger", "stats": stats, "epochs": args.epochs}
    out_path = args.out / f"{args.task}_dagger.pt"
    torch.save(checkpoint, out_path)
    print(f"saved {out_path}")

    result = {"checkpoint": str(out_path), "dagger_stats": stats}
    if args.eval_test:
        results = evaluate_entries(
            args.task,
            test_entries,
            policy,
            vocab,
            obs_mean,
            obs_std,
            max_steps=args.max_steps,
            deterministic=True,
        )
        result["test_summary"] = summarize(results)
        result["test_results"] = results
        print(f"test composition summary: {result['test_summary']}")

    metrics_path = args.out / f"{args.task}_dagger_metrics.json"
    metrics_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved {metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
