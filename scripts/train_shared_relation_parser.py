"""Train one compositional relation parser across Reach/Push/PickAndPlace."""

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
    RelationParser,
    compose_relation,
    relation_labels,
)
from langact.policies.text_encoder import TextVocabulary


def encode_entries(entries: list[dict], vocab: TextVocabulary):
    texts = np.stack([vocab.encode(entry["instruction"]) for entry in entries]).astype(np.float32)
    depths = []
    horizontals = []
    for entry in entries:
        depth, horizontal = relation_labels(entry["relation"])
        depths.append(DEPTHS.index(depth))
        horizontals.append(HORIZONTALS.index(horizontal))
    return (
        torch.from_numpy(texts),
        torch.tensor(depths, dtype=torch.long),
        torch.tensor(horizontals, dtype=torch.long),
    )


def predict_relations(model: RelationParser, texts) -> list[str | None]:
    model.eval()
    with torch.no_grad():
        depth_logits, horizontal_logits = model(texts)
    depth_pred = depth_logits.argmax(dim=-1)
    horizontal_pred = horizontal_logits.argmax(dim=-1)
    return [
        compose_relation(DEPTHS[int(d)], HORIZONTALS[int(h)])
        for d, h in zip(depth_pred, horizontal_pred)
    ]


def metrics_for(entries: list[dict], vocab: TextVocabulary, model: RelationParser) -> dict:
    texts, _, _ = encode_entries(entries, vocab)
    predictions = predict_relations(model, texts)
    true_depths = [relation_labels(e["relation"])[0] for e in entries]
    true_horizontals = [relation_labels(e["relation"])[1] for e in entries]
    pred_depths = []
    pred_horizontals = []
    for prediction in predictions:
        if prediction is None:
            pred_depths.append("center")
            pred_horizontals.append("center")
        else:
            depth, horizontal = relation_labels(prediction)
            pred_depths.append(depth)
            pred_horizontals.append(horizontal)
    return {
        "episodes": len(entries),
        "depth_accuracy": float(np.mean([a == b for a, b in zip(pred_depths, true_depths)])),
        "horizontal_accuracy": float(
            np.mean([a == b for a, b in zip(pred_horizontals, true_horizontals)])
        ),
        "composed_accuracy": float(
            np.mean([p == e["relation"] for p, e in zip(predictions, entries)])
        ),
        "composed_predictions": predictions,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", default=["reach", "push", "pick_place"])
    parser.add_argument("--data", type=Path, default=Path("data/demos"))
    parser.add_argument("--out", type=Path, default=Path("checkpoints/shared_relation_parser.pt"))
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train_entries: list[dict] = []
    test_entries: list[dict] = []
    for task in args.tasks:
        index = DemoIndex.load(args.data / task, task)
        train, test = split_by_relation(
            index, test_relations=set(COMPOSITION_SPLIT["test_unseen"])
        )
        train_entries.extend(train)
        test_entries.extend(test)

    vocab = TextVocabulary.build([entry["instruction"] for entry in train_entries])
    train_texts, train_depths, train_horizontals = encode_entries(train_entries, vocab)
    test_texts, test_depths, test_horizontals = encode_entries(test_entries, vocab)

    model = RelationParser(vocab_size=vocab.size, hidden_dim=args.hidden_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        depth_logits, horizontal_logits = model(train_texts)
        loss = loss_fn(depth_logits, train_depths) + loss_fn(horizontal_logits, train_horizontals)
        loss.backward()
        optimizer.step()
        if epoch == 1 or epoch % 50 == 0 or epoch == args.epochs:
            print(f"epoch={epoch:3d} loss={loss.item():.4f}")

    model.eval()
    with torch.no_grad():
        depth_logits, horizontal_logits = model(test_texts)
    test_metrics = {
        "episodes": len(test_entries),
        "depth_accuracy": float((depth_logits.argmax(dim=-1) == test_depths).float().mean()),
        "horizontal_accuracy": float(
            (horizontal_logits.argmax(dim=-1) == test_horizontals).float().mean()
        ),
    }
    predictions = predict_relations(model, test_texts)
    test_metrics["composed_accuracy"] = float(
        np.mean([p == e["relation"] for p, e in zip(predictions, test_entries)])
    )
    per_task = {}
    for task in args.tasks:
        task_entries = [e for e in test_entries if e["task"] == task]
        per_task[task] = metrics_for(task_entries, vocab, model)
    print("test", test_metrics)
    for task, task_metrics in per_task.items():
        print(task, {k: v for k, v in task_metrics.items() if k != "composed_predictions"})

    checkpoint = {
        "model_state": model.state_dict(),
        "vocab": vocab.to_dict(),
        "config": {"vocab_size": vocab.size, "hidden_dim": args.hidden_dim},
        "test_metrics": test_metrics,
        "per_task": {
            task: {k: v for k, v in m.items() if k != "composed_predictions"}
            for task, m in per_task.items()
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, args.out)
    metrics_path = args.out.with_name(args.out.stem + "_metrics.json")
    metrics_path.write_text(
        json.dumps(
            {"test": test_metrics, "per_task": checkpoint["per_task"]},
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
