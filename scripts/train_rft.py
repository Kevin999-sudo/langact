"""Rejection-sampling fine-tuning (RFT) for a language-conditioned BC policy."""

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
from langact.eval.policy_eval import load_policy
from langact.posttrain.rft import RFTConfig, sample_round


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="pick_place")
    parser.add_argument("--data", type=Path, default=Path("data/demos"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/pick_place_bc.pt"))
    parser.add_argument("--out", type=Path, default=Path("checkpoints"))
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--samples-per-instruction", type=int, default=12)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=150)
    parser.add_argument("--epochs", type=int, default=20, help="fine-tune epochs per round")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--no-demos", action="store_true", help="fine-tune on self-generated data only")
    parser.add_argument("--max-instructions", type=int, default=0, help="cap train instructions for a pilot run")
    parser.add_argument("--tag", default="rft", help="output name suffix, e.g. rft or dagger_rft")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    policy, vocab, obs_mean, obs_std, checkpoint = load_policy(args.checkpoint)
    if checkpoint["config"].get("chunk_size", 1) != 1:
        raise ValueError("RFT currently expects a chunk_size=1 checkpoint")

    index = DemoIndex.load(args.data / args.task, args.task)
    train_entries, _ = split_by_relation(
        index, test_relations=set(COMPOSITION_SPLIT["test_unseen"])
    )
    if args.max_instructions > 0:
        train_entries = sorted(train_entries, key=lambda e: (e["relation"], e["seed"]))[: args.max_instructions]

    demo_ds: TransitionDataset | None = None
    if not args.no_demos:
        demo_ds = TransitionDataset(
            train_entries,
            chunk_size=1,
            vocab=vocab,
            obs_mean=obs_mean,
            obs_std=obs_std,
        )

    config = RFTConfig(
        rounds=args.rounds,
        samples_per_instruction=args.samples_per_instruction,
        sample_temperature=args.temperature,
        max_steps=args.max_steps,
        seed=args.seed,
    )

    optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr)
    round_stats: list[dict] = []
    for round_index in range(config.rounds):
        (
            observations,
            actions,
            texts,
            goals,
            prev_actions,
            stats,
        ) = sample_round(
            args.task,
            train_entries,
            policy,
            vocab,
            obs_mean,
            obs_std,
            config,
            round_index=round_index,
        )
        round_stats.append(stats)
        print(
            f"round={round_index} episodes={stats['episodes']} "
            f"success_rate={stats['success_rate']:.3f} kept={stats['kept_transitions']} "
            f"paired_noise_spread={stats['paired_noise_spread_m'] * 100:.2f}cm "
            f"collapsed_pairs={stats['collapsed_pairs']}/{stats['pairs_measured']} "
            f"trivial_skipped={stats['trivial_starts_skipped']} "
            f"policy_std={stats['policy_std_mean']:.4f}"
        )
        if stats["collapsed_pairs"] > 0:
            print(
                f"WARNING: {stats['collapsed_pairs']} seed pairs produced identical terminals "
                "(sampling is not diverse for those episodes)"
            )

        rft_ds = CorrectionDataset(
            observations,
            actions,
            texts,
            vocab=vocab,
            obs_mean=obs_mean,
            obs_std=obs_std,
            goals=goals,
            prev_actions=prev_actions,
        )
        dataset = rft_ds if demo_ds is None else ConcatDataset([demo_ds, rft_ds])
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)

        policy.train()
        losses = []
        for epoch in range(1, args.epochs + 1):
            epoch_losses = []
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
                epoch_losses.append(float(loss.item()))
            losses.append(float(np.mean(epoch_losses)))
        print(f"round={round_index} fine-tuned {args.epochs} epochs, final loss={losses[-1]:.4f}")

    policy.eval()
    checkpoint["model_state"] = policy.state_dict()
    checkpoint["posttrain"] = {
        "method": "rft",
        "config": config.to_dict(),
        "mix_demos": demo_ds is not None,
        "epochs_per_round": args.epochs,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "max_instructions": args.max_instructions,
        "tag": args.tag,
        "seed": args.seed,
        "rounds": round_stats,
        "base_checkpoint": str(args.checkpoint),
    }
    out_path = args.out / f"{args.task}_{args.tag}.pt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, out_path)
    print(f"saved {out_path}")

    metrics = {
        "checkpoint": str(out_path),
        "base_checkpoint": str(args.checkpoint),
        "mix_demos": demo_ds is not None,
        "epochs_per_round": args.epochs,
        "lr": args.lr,
        "seed": args.seed,
        "rounds": round_stats,
    }
    metrics_path = args.out / f"{args.task}_{args.tag}_metrics.json"
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved {metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
