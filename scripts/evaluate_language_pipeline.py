"""End-to-end language -> relation -> goal -> policy evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch

from langact.data.dataset import DemoIndex, split_by_relation
from langact.envs.language_templates import COMPOSITION_SPLIT
from langact.eval.policy_eval import evaluate_entries, load_policy, summarize
from langact.policies.relation_parser import RelationParser, compose_relation
from langact.policies.text_encoder import TextVocabulary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="pick_place")
    parser.add_argument("--data", type=Path, default=Path("data/demos"))
    parser.add_argument("--policy-checkpoint", type=Path, default=Path("checkpoints/pick_place_bc.pt"))
    parser.add_argument("--parser-checkpoint", type=Path, default=Path("checkpoints/pick_place_relation_parser.pt"))
    parser.add_argument("--max-steps", type=int, default=120)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()

    policy, policy_vocab, obs_mean, obs_std, policy_ckpt = load_policy(args.policy_checkpoint)
    parser_ckpt = torch.load(args.parser_checkpoint, map_location="cpu", weights_only=False)
    parser_vocab = TextVocabulary.from_dict(parser_ckpt["vocab"])
    if parser_vocab.tokens != policy_vocab.tokens:
        raise ValueError("Parser and policy vocabularies differ")
    relation_parser = RelationParser(vocab_size=parser_vocab.size, hidden_dim=parser_ckpt["config"]["hidden_dim"])
    relation_parser.load_state_dict(parser_ckpt["model_state"])
    relation_parser.eval()
    relation_goals = {
        relation: np.asarray(goal, dtype=np.float32)
        for relation, goal in parser_ckpt["relation_goals"].items()
    }

    index = DemoIndex.load(args.data / args.task, args.task)
    _, test_entries = split_by_relation(
        index, test_relations=set(COMPOSITION_SPLIT["test_unseen"])
    )

    def goal_provider(entry: dict) -> tuple[np.ndarray, dict]:
        text = torch.from_numpy(parser_vocab.encode(entry["instruction"])).unsqueeze(0)
        depth, horizontal = relation_parser.predict(text)
        relation = compose_relation(depth, horizontal)
        if relation is None:
            relation = "left"
        return relation_goals[relation], {
            "predicted_relation": relation,
            "predicted_depth": depth,
            "predicted_horizontal": horizontal,
        }

    results = evaluate_entries(
        args.task,
        test_entries,
        policy,
        policy_vocab,
        obs_mean,
        obs_std,
        max_steps=args.max_steps,
        deterministic=True,
        goal_provider=goal_provider,
    )
    summary = summarize(results)
    relation_correct = sum(
        int(r["predicted_relation"] == r["relation"]) for r in results
    )
    summary["relation_accuracy"] = relation_correct / len(results)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    for row in results[:10]:
        print(
            f"seed={row['seed']} success={row['success']} steps={row['steps']} "
            f"relation={row['relation']} predicted={row['predicted_relation']} "
            f"instruction={row['instruction']!r}"
        )

    args.out.mkdir(parents=True, exist_ok=True)
    out_path = args.out / f"{args.task}_language_pipeline_eval.json"
    out_path.write_text(
        json.dumps(
            {
                "summary": summary,
                "results": results,
                "policy_checkpoint": str(args.policy_checkpoint),
                "parser_checkpoint": str(args.parser_checkpoint),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"saved {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
