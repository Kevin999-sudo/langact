"""Diagnose BC data/action alignment and prediction quality."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch

from langact.data.dataset import DemoIndex, TransitionDataset, split_by_relation
from langact.envs.language_templates import COMPOSITION_SPLIT
from langact.eval.policy_eval import load_policy


def main() -> int:
    task = "pick_place"
    index = DemoIndex.load(Path("data/demos") / task, task)
    train_entries, test_entries = split_by_relation(
        index, test_relations=set(COMPOSITION_SPLIT["test_unseen"])
    )
    policy, vocab, obs_mean, obs_std, checkpoint = load_policy(Path("checkpoints/pick_place_bc.pt"))
    chunk_size = checkpoint["config"].get("chunk_size", 1)
    dataset = TransitionDataset(
        train_entries,
        chunk_size=chunk_size,
        vocab=vocab,
        obs_mean=obs_mean,
        obs_std=obs_std,
    )
    print("chunk_size", chunk_size, "vocab_size", vocab.size, "samples", len(dataset))
    print("vocab", vocab.tokens)
    sample = dataset[0]
    print("instruction", repr(dataset._texts[0]))
    print("text_nonzero", int(sample["text"].sum().item()))
    print("obs", sample["obs"].shape, "action", sample["action"].shape)
    print("target_chunk", sample["action"].numpy())
    with torch.no_grad():
        mean, std = policy(sample["obs"].unsqueeze(0), sample["text"].unsqueeze(0))
    print("pred_mean", mean.reshape(chunk_size, -1).numpy())
    print("pred_std", std.reshape(chunk_size, -1).numpy())
    print("target_stats", sample["action"].numpy().min(), sample["action"].numpy().max(), sample["action"].numpy().mean())

    mses = []
    for i in range(min(500, len(dataset))):
        item = dataset[i]
        with torch.no_grad():
            mean, _ = policy(item["obs"].unsqueeze(0), item["text"].unsqueeze(0))
        target = item["action"].reshape(1, -1)
        mses.append(float(((mean - target) ** 2).mean()))
    print("sample_mse_mean", float(np.mean(mses)), "min", float(np.min(mses)), "max", float(np.max(mses)))

    # Show the first few actions of a demo and the first observation to check
    # whether the stored action stream looks sane.
    data = np.load(train_entries[0]["path"], allow_pickle=False)
    print("episode0 instruction", str(data["instruction"]))
    print("episode0 actions[:8]", data["actions"][:8])
    print("episode0 obs0", data["observations"][0])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
