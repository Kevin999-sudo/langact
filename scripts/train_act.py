"""Train an ACT-style action-chunking policy on Fetch demonstrations."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
from torch.utils.data import DataLoader

from langact.data.dataset import DemoIndex, HistoryTransitionDataset, TransitionDataset, split_by_relation
from langact.envs.language_templates import COMPOSITION_SPLIT
from langact.policies.act_policy import ACTConfig, ACTPolicy


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="pick_place")
    parser.add_argument("--data", type=Path, default=Path("data/demos"))
    parser.add_argument("--out", type=Path, default=Path("checkpoints/experimental"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--chunk-size", type=int, default=8)
    parser.add_argument("--history-length", type=int, default=1)
    parser.add_argument("--text-dim", type=int, default=32)
    parser.add_argument("--min-std", type=float, default=0.05)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--num-encoder-layers", type=int, default=2)
    parser.add_argument("--num-decoder-layers", type=int, default=2)
    parser.add_argument("--dim-feedforward", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--loss", choices=("nll", "l1"), default="nll")
    args = parser.parse_args()

    set_seed(args.seed)
    task_dir = args.data / args.task
    index = DemoIndex.load(task_dir, args.task)
    test_relations = set(COMPOSITION_SPLIT["test_unseen"])
    train_entries, test_entries = split_by_relation(index, test_relations=test_relations)

    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(train_entries))
    val_size = max(1, int(round(len(train_entries) * args.val_fraction)))
    val_indices = set(order[:val_size].tolist())
    train_split = [e for i, e in enumerate(train_entries) if i not in val_indices]
    val_split = [e for i, e in enumerate(train_entries) if i in val_indices]

    dataset_class = HistoryTransitionDataset if args.history_length > 1 else TransitionDataset
    dataset_kwargs = {"chunk_size": args.chunk_size}
    if args.history_length > 1:
        dataset_kwargs["history_length"] = args.history_length

    train_ds = dataset_class(train_split, **dataset_kwargs)
    val_ds = dataset_class(
        val_split,
        vocab=train_ds.vocab,
        obs_mean=train_ds.obs_mean,
        obs_std=train_ds.obs_std,
        **dataset_kwargs,
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    config = {
        "model_type": "act",
        "task": args.task,
        "obs_dim": train_ds.obs_dim,
        "action_dim": train_ds.action_dim,
        "text_dim": args.text_dim,
        "hidden_dim": args.d_model,
        "min_std": args.min_std,
        "chunk_size": args.chunk_size,
        "history_length": args.history_length,
        "goal_dim": 3,
        "prev_action_dim": 4,
        "vocab_size": train_ds.vocab.size,
        "d_model": args.d_model,
        "nhead": args.nhead,
        "num_encoder_layers": args.num_encoder_layers,
        "num_decoder_layers": args.num_decoder_layers,
        "dim_feedforward": args.dim_feedforward,
        "dropout": args.dropout,
    }
    policy = ACTPolicy(
        ACTConfig(
            obs_dim=config["obs_dim"],
            vocab_size=config["vocab_size"],
            action_dim=config["action_dim"],
            text_dim=config["text_dim"],
            min_std=config["min_std"],
            chunk_size=config["chunk_size"],
            goal_dim=config["goal_dim"],
            prev_action_dim=config["prev_action_dim"],
            history_length=config["history_length"],
            d_model=config["d_model"],
            nhead=config["nhead"],
            num_encoder_layers=config["num_encoder_layers"],
            num_decoder_layers=config["num_decoder_layers"],
            dim_feedforward=config["dim_feedforward"],
            dropout=config["dropout"],
        )
    )
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr)
    loss_fn = policy.l1_loss if args.loss == "l1" else policy.nll_loss

    args.out.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    best_state = None
    history = []
    for epoch in range(1, args.epochs + 1):
        policy.train()
        train_losses = []
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(
                batch["obs"],
                batch["text"],
                batch["action"],
                batch["goal"],
                batch["prev_action"],
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()
            train_losses.append(float(loss.item()))

        policy.eval()
        val_losses = []
        with torch.no_grad():
            for batch in val_loader:
                val_losses.append(
                    float(
                        loss_fn(
                            batch["obs"],
                            batch["text"],
                            batch["action"],
                            batch["goal"],
                            batch["prev_action"],
                        ).item()
                    )
                )
        train_loss = float(np.mean(train_losses))
        val_loss = float(np.mean(val_losses))
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(f"epoch={epoch:3d} train={train_loss:.4f} val={val_loss:.4f}")

    assert best_state is not None
    policy.load_state_dict(best_state)
    checkpoint = {
        "model_state": best_state,
        "vocab": train_ds.vocab.to_dict(),
        "obs_mean": train_ds.obs_mean,
        "obs_std": train_ds.obs_std,
        "config": config,
        "task": args.task,
        "test_relations": sorted(test_relations),
        "train_episodes": len(train_split),
        "val_episodes": len(val_split),
        "test_episodes": len(test_entries),
        "best_val_loss": best_val,
        "history": history,
        "run_config": {
            "epochs": args.epochs,
            "lr": args.lr,
            "batch_size": args.batch_size,
            "val_fraction": args.val_fraction,
            "seed": args.seed,
            "data": str(args.data),
            "chunk_size": args.chunk_size,
            "history_length": args.history_length,
            "loss": args.loss,
            "recorded_from": "argparse at run time",
        },
    }
    checkpoint_path = args.out / f"{args.task}_act.pt"
    torch.save(checkpoint, checkpoint_path)
    print(f"saved {checkpoint_path}")

    result = {"checkpoint": str(checkpoint_path), "best_val_loss": best_val}
    metrics_path = args.out / f"{args.task}_act_metrics.json"
    metrics_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved {metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
