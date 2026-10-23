"""Train the compositional instruction -> relation parser."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
from torch import nn

from langact.data.dataset import DemoIndex, split_by_relation
from langact.envs.language_templates import COMPOSITION_SPLIT
from langact.policies.relation_parser import (
    DEPTHS,
    HORIZONTALS,
    RelationGoalGrid,
    RelationParser,
    compose_relation,
    relation_labels,
)
from langact.policies.text_encoder import TextVocabulary


def encode_entries(entries: list[dict], vocab: TextVocabulary):
    texts = np.stack([vocab.encode(entry["instruction"]) for entry in entries]).astype(np.float32)
    depth_labels = []
    horizontal_labels = []
    for entry in entries:
        depth, horizontal = relation_labels(entry["relation"])
        depth_labels.append(DEPTHS.index(depth))
        horizontal_labels.append(HORIZONTALS.index(horizontal))
    return (
        torch.from_numpy(texts),
        torch.tensor(depth_labels, dtype=torch.long),
        torch.tensor(horizontal_labels, dtype=torch.long),
    )


def accuracy(model: RelationParser, texts, depths, horizontals) -> dict:
    model.eval()
    with torch.no_grad():
        depth_logits, horizontal_logits = model(texts)
    depth_pred = depth_logits.argmax(dim=-1)
    horizontal_pred = horizontal_logits.argmax(dim=-1)
    composed = []
    for d, h in zip(depth_pred.tolist(), horizontal_pred.tolist()):
        composed.append(compose_relation(DEPTHS[d], HORIZONTALS[h]))
    return {
        "depth_accuracy": float((depth_pred == depths).float().mean()),
        "horizontal_accuracy": float((horizontal_pred == horizontals).float().mean()),
        "composed_predictions": composed,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="pick_place")
    parser.add_argument("--data", type=Path, default=Path("data/demos"))
    parser.add_argument("--policy-checkpoint", type=Path, default=Path("checkpoints/pick_place_bc.pt"))
    parser.add_argument("--out", type=Path, default=Path("checkpoints/pick_place_relation_parser.pt"))
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    policy_checkpoint = torch.load(args.policy_checkpoint, map_location="cpu", weights_only=False)
    vocab = TextVocabulary.from_dict(policy_checkpoint["vocab"])
    index = DemoIndex.load(args.data / args.task, args.task)
    train_entries, test_entries = split_by_relation(
        index, test_relations=set(COMPOSITION_SPLIT["test_unseen"])
    )

    train_texts, train_depths, train_horizontals = encode_entries(train_entries, vocab)
    test_texts, test_depths, test_horizontals = encode_entries(test_entries, vocab)

    model = RelationParser(vocab_size=vocab.size)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        depth_logits, horizontal_logits = model(train_texts)
        loss = loss_fn(depth_logits, train_depths) + loss_fn(horizontal_logits, train_horizontals)
        loss.backward()
        optimizer.step()
        if epoch == 1 or epoch % 20 == 0 or epoch == args.epochs:
            print(f"epoch={epoch:3d} loss={loss.item():.4f}")

    train_metrics = accuracy(model, train_texts, train_depths, train_horizontals)
    test_metrics = accuracy(model, test_texts, test_depths, test_horizontals)
    print("train", {k: v for k, v in train_metrics.items() if k != "composed_predictions"})
    print("test ", {k: v for k, v in test_metrics.items() if k != "composed_predictions"})
    print("test composed predictions", test_metrics["composed_predictions"][:10])
    print("test instructions", [e["instruction"] for e in test_entries[:5]])

    grid = RelationGoalGrid.build(args.task)
    checkpoint = {
        "model_state": model.state_dict(),
        "vocab": vocab.to_dict(),
        "config": {"vocab_size": vocab.size, "hidden_dim": 64},
        "relation_goals": {k: v.tolist() for k, v in grid.goals.items()},
        "train_metrics": {k: v for k, v in train_metrics.items() if k != "composed_predictions"},
        "test_metrics": {k: v for k, v in test_metrics.items() if k != "composed_predictions"},
        "test_composed_predictions": test_metrics["composed_predictions"],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, args.out)
    metrics_path = args.out.with_name(args.out.stem + "_metrics.json")
    metrics_path.write_text(
        json.dumps(
            {
                "train": checkpoint["train_metrics"],
                "test": checkpoint["test_metrics"],
                "test_composed_predictions": checkpoint["test_composed_predictions"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"saved {args.out}")
    print(f"saved {metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
