"""Export the shared relation parser to ONNX for ROS2 inference."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch

from langact.policies.relation_parser import RelationParser
from langact.policies.text_encoder import TextVocabulary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/shared_relation_parser.pt")
    parser.add_argument("--out", type=Path, default=ROOT / "checkpoints/onnx/relation_parser.onnx")
    parser.add_argument("--vocab-out", type=Path, default=ROOT / "checkpoints/onnx/relation_parser_vocab.json")
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    vocab = TextVocabulary.from_dict(ckpt["vocab"])
    model = RelationParser(vocab_size=vocab.size, hidden_dim=ckpt["config"]["hidden_dim"])
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    dummy = torch.zeros(1, vocab.size, dtype=torch.float32)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        str(args.out),
        input_names=["text"],
        output_names=["depth_logits", "horizontal_logits"],
        dynamic_axes={"text": {0: "batch"}, "depth_logits": {0: "batch"}, "horizontal_logits": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    args.vocab_out.write_text(json.dumps(vocab.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")
    print(f"wrote {args.vocab_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
