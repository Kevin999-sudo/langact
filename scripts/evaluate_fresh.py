"""Fresh-seed evaluation of the full language -> parser -> policy pipeline."""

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

from langact.envs.fetch_tasks import make_env
from langact.deploy.onnx_policy import OnnxPolicy
from langact.envs.language_templates import ALL_RELATIONS, SPECS
from langact.envs.state_perturbations import get_spec
from langact.eval.policy_eval import load_policy
from langact.policies.act_policy import ACTPolicy, HistoryPolicyWrapper, TemporalEnsemblePolicy
from langact.policies.relation_parser import RelationGoalGrid, RelationParser, compose_relation
from langact.policies.text_encoder import TextVocabulary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="pick_place")
    parser.add_argument("--policy-checkpoint", type=Path, default=Path("checkpoints/pick_place_bc.pt"))
    parser.add_argument("--onnx-model", type=Path, default=None, help="evaluate an ONNX policy instead of PyTorch")
    parser.add_argument("--parser-checkpoint", type=Path, default=Path("checkpoints/pick_place_relation_parser.pt"))
    parser.add_argument("--episodes-per-relation", type=int, default=50)
    parser.add_argument("--seed", type=int, default=100_000)
    parser.add_argument("--max-steps", type=int, default=120)
    parser.add_argument("--trivial-threshold", type=float, default=0.08)
    parser.add_argument("--relations", nargs="+", default=list(ALL_RELATIONS))
    parser.add_argument("--no-goal", action="store_true", help="zero the language-derived goal vector")
    parser.add_argument(
        "--temporal-ensemble",
        action="store_true",
        help="wrap an ACTPolicy in temporal ensemble inference",
    )
    parser.add_argument(
        "--perturbation",
        default="nominal",
        help="evaluation-time perturbation level: nominal | moderate | severe",
    )
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()

    perturbation_spec = get_spec(args.perturbation)

    if args.onnx_model is not None:
        policy_ckpt = torch.load(args.policy_checkpoint, map_location="cpu", weights_only=False)
        policy_vocab = TextVocabulary.from_dict(policy_ckpt["vocab"])
        obs_mean = np.asarray(policy_ckpt["obs_mean"], dtype=np.float32)
        obs_std = np.asarray(policy_ckpt["obs_std"], dtype=np.float32)
        policy = OnnxPolicy(args.onnx_model, policy_ckpt["config"])
    else:
        policy, policy_vocab, obs_mean, obs_std, policy_ckpt = load_policy(args.policy_checkpoint)
    if isinstance(policy, ACTPolicy):
        history_length = int(policy_ckpt.get("config", {}).get("history_length", 1))
        if history_length > 1:
            policy = HistoryPolicyWrapper(policy, history_length=history_length)
    if args.temporal_ensemble:
        if not hasattr(policy, "chunk_size") or policy.chunk_size <= 1:
            raise ValueError("--temporal-ensemble requires a chunked policy")
        policy = TemporalEnsemblePolicy(policy)
    parser_ckpt = torch.load(args.parser_checkpoint, map_location="cpu", weights_only=False)
    parser_vocab = TextVocabulary.from_dict(parser_ckpt["vocab"])
    relation_parser = RelationParser(vocab_size=parser_vocab.size, hidden_dim=parser_ckpt["config"]["hidden_dim"])
    relation_parser.load_state_dict(parser_ckpt["model_state"])
    relation_parser.eval()
    relation_goals = {
        relation: np.asarray(goal, dtype=np.float32)
        for relation, goal in RelationGoalGrid.build(args.task).goals.items()
    }

    all_results = []
    for relation_index, relation in enumerate(args.relations):
        successes = 0
        failures = 0
        attempts = 0
        skipped = 0
        parser_correct = 0
        steps_list = []
        while successes + failures < args.episodes_per_relation:
            seed = args.seed + relation_index * 10_000 + attempts
            attempts += 1
            env = make_env(
                args.task,
                mask_goal=True,
                seed=seed,
                max_episode_steps=args.max_steps,
                perturbation=args.perturbation,
            )
            try:
                obs, _ = env.reset(seed=seed)
                intended_goal = relation_goals[relation]
                env.set_goal(intended_goal)
                initial_distance = float(np.linalg.norm(env.last_achieved_goal - intended_goal))
                if initial_distance < args.trivial_threshold:
                    skipped += 1
                    continue

                rng = random.Random(seed)
                template = rng.choice(SPECS[args.task].templates)
                instruction = template.format(relation=relation)
                parser_text = torch.from_numpy(parser_vocab.encode(instruction)).unsqueeze(0)
                policy_text = torch.from_numpy(policy_vocab.encode(instruction)).unsqueeze(0)
                depth, horizontal = relation_parser.predict(parser_text)
                predicted_relation = compose_relation(depth, horizontal)
                if predicted_relation is None:
                    predicted_relation = "left"
                if predicted_relation == relation:
                    parser_correct += 1
                policy_goal = relation_goals[predicted_relation]
                if args.no_goal:
                    goal_tensor = torch.zeros((1, 3), dtype=torch.float32)
                else:
                    goal_vector = (policy_goal - obs_mean[:3]) / obs_std[:3]
                    goal_tensor = torch.from_numpy(goal_vector.astype(np.float32)).unsqueeze(0)
                prev_action = torch.zeros((1, 4), dtype=torch.float32)
                if hasattr(policy, "reset"):
                    policy.reset()

                success = False
                step = 0
                for step in range(args.max_steps):
                    normalized = ((obs - obs_mean) / obs_std).astype(np.float32)
                    action = policy.act(
                        torch.from_numpy(normalized).unsqueeze(0),
                        policy_text,
                        goal_tensor,
                        prev_action,
                        deterministic=True,
                    )[0, 0].numpy()
                    obs, _, terminated, truncated, info = env.step(action)
                    prev_action = torch.from_numpy(action).unsqueeze(0)
                    if bool(info.get("is_success", env.is_success)):
                        success = True
                        break
                    if terminated or truncated:
                        break
                successes += int(success)
                failures += int(not success)
                steps_list.append(step + 1)
                all_results.append(
                    {
                        "relation": relation,
                        "seed": seed,
                        "instruction": instruction,
                        "predicted_relation": predicted_relation,
                        "success": success,
                        "steps": step + 1,
                    }
                )
            finally:
                env.close()

        evaluated = successes + failures
        print(
            f"{relation:12s} success={successes}/{evaluated} "
            f"({successes/evaluated:.1%}) skipped_trivial={skipped} "
            f"parser_correct={parser_correct}/{evaluated} "
            f"mean_steps={np.mean(steps_list):.1f}"
        )

    summary = {
        "episodes": len(all_results),
        "successes": sum(int(r["success"]) for r in all_results),
        "success_rate": sum(int(r["success"]) for r in all_results) / len(all_results),
        "parser_accuracy": sum(
            int(r["predicted_relation"] == r["relation"]) for r in all_results
        )
        / len(all_results),
        "no_goal_ablation": bool(args.no_goal),
        "perturbation": args.perturbation,
        "by_relation": {
            relation: {
                "episodes": sum(1 for r in all_results if r["relation"] == relation),
                "successes": sum(
                    1 for r in all_results if r["relation"] == relation and r["success"]
                ),
            }
            for relation in ALL_RELATIONS
        },
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    args.out.mkdir(parents=True, exist_ok=True)
    out_path = args.out / f"{args.task}_fresh_eval.json"
    out_path.write_text(
        json.dumps(
            {
                "summary": summary,
                "protocol": {
                    "policy_checkpoint": str(args.policy_checkpoint),
                    "onnx_model": str(args.onnx_model) if args.onnx_model else None,
                    "parser_checkpoint": str(args.parser_checkpoint),
                    "episodes_per_relation": args.episodes_per_relation,
                    "seed_base": args.seed,
                    "max_steps": args.max_steps,
                    "trivial_threshold": args.trivial_threshold,
                    "relations": list(args.relations),
                    "no_goal": bool(args.no_goal),
                    "temporal_ensemble": bool(args.temporal_ensemble),
                    "perturbation": perturbation_spec.to_dict(),
                },
                "results": all_results,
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
