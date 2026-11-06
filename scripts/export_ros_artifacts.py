"""Export ONNX/JSON artifacts needed by the ROS2 minimal closed loop."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch

from langact.policies.relation_parser import RelationGoalGrid, RelationParser
from langact.policies.text_encoder import TextVocabulary


def export_parser(checkpoint: Path, out_dir: Path) -> dict:
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    vocab = TextVocabulary.from_dict(ckpt["vocab"])
    model = RelationParser(vocab_size=vocab.size, hidden_dim=ckpt["config"]["hidden_dim"])
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    dummy = torch.zeros(1, vocab.size, dtype=torch.float32)
    onnx_path = out_dir / "relation_parser.onnx"
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["text"],
        output_names=["depth_logits", "horizontal_logits"],
        dynamic_axes={
            "text": {0: "batch"},
            "depth_logits": {0: "batch"},
            "horizontal_logits": {0: "batch"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    vocab_path = out_dir / "relation_parser_vocab.json"
    vocab_path.write_text(json.dumps(vocab.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "parser_onnx": str(onnx_path),
        "parser_vocab": str(vocab_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="pick_place")
    parser.add_argument("--parser-checkpoint", type=Path, default=ROOT / "checkpoints/shared_relation_parser.pt")
    parser.add_argument("--policy-checkpoint", type=Path, default=ROOT / "checkpoints/pick_place_bc.pt")
    parser.add_argument("--out", type=Path, default=ROOT / "checkpoints/onnx")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    paths = export_parser(args.parser_checkpoint, args.out)

    goals = {
        relation: np.asarray(goal, dtype=np.float32).tolist()
        for relation, goal in RelationGoalGrid.build(args.task).goals.items()
    }
    goals_path = args.out / "relation_goals.json"
    goals_path.write_text(json.dumps(goals, ensure_ascii=False, indent=2), encoding="utf-8")

    policy_ckpt = torch.load(args.policy_checkpoint, map_location="cpu", weights_only=False)
    norm = {
        "obs_mean": np.asarray(policy_ckpt["obs_mean"], dtype=np.float32).tolist(),
        "obs_std": np.asarray(policy_ckpt["obs_std"], dtype=np.float32).tolist(),
        "policy_vocab": policy_ckpt["vocab"],
    }
    norm_path = args.out / "policy_norm_vocab.json"
    norm_path.write_text(json.dumps(norm, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({**paths, "relation_goals": str(goals_path), "policy_norm_vocab": str(norm_path)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
