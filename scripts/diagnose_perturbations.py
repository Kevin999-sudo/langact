"""Decompose which perturbation component destroys a nominal-trained policy.

Runs the full instruction -> parser -> goal -> policy pipeline over a small
episode budget for each single-component perturbation, so a collapse in a
combined level can be attributed instead of hand-waved.
"""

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
from langact.envs.language_templates import SPECS
from langact.envs.state_perturbations import PerturbationSpec, PerturbationWrapper, get_spec
from langact.eval.policy_eval import load_policy
from langact.policies.relation_parser import RelationGoalGrid, RelationParser, compose_relation
from langact.policies.text_encoder import TextVocabulary

RELATIONS = ("left", "right", "front", "back", "front-left", "back-right")


def build_components() -> dict[str, PerturbationSpec]:
    moderate = get_spec("moderate")
    return {
        "nominal": get_spec("nominal"),
        "position_only": PerturbationSpec("position_only", object_position_noise=moderate.object_position_noise),
        "mass_only": PerturbationSpec("mass_only", object_mass_scale=moderate.object_mass_scale),
        "friction_only": PerturbationSpec("friction_only", object_frictionloss=moderate.object_frictionloss),
        "action_noise_only": PerturbationSpec("action_noise_only", action_noise=moderate.action_noise),
        "delay_only": PerturbationSpec("delay_only", action_delay=moderate.action_delay),
        "moderate_all": moderate,
    }


def run_component(
    task: str,
    spec: PerturbationSpec,
    policy,
    policy_vocab: TextVocabulary,
    parser_vocab: TextVocabulary,
    relation_parser: RelationParser,
    goals: dict[str, np.ndarray],
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
    *,
    episodes_per_relation: int,
    max_steps: int,
    seed_base: int,
) -> dict:
    successes = 0
    episodes = 0
    goal_distances: list[float] = []
    per_relation: dict[str, str] = {}

    for relation_index, relation in enumerate(RELATIONS):
        relation_successes = 0
        for attempt in range(episodes_per_relation):
            seed = seed_base + relation_index * 1_000 + attempt
            env = make_env(task, mask_goal=True, seed=seed, max_episode_steps=max_steps)
            wrapped = PerturbationWrapper(env, spec)
            try:
                obs, _ = wrapped.reset(seed=seed)
                intended_goal = goals[relation]
                wrapped.set_goal(intended_goal)
                if np.linalg.norm(wrapped.last_achieved_goal - intended_goal) < 0.08:
                    continue

                rng = random.Random(seed)
                instruction = rng.choice(SPECS[task].templates).format(relation=relation)
                text = torch.from_numpy(policy_vocab.encode(instruction)).unsqueeze(0)
                parser_text = torch.from_numpy(parser_vocab.encode(instruction)).unsqueeze(0)
                predicted = relation_parser.predict(parser_text)
                policy_goal = goals[compose_relation(*predicted) or relation]
                goal_vector = ((policy_goal - obs_mean[:3]) / obs_std[:3]).astype(np.float32)
                goal_tensor = torch.from_numpy(goal_vector).unsqueeze(0)
                prev_action = torch.zeros((1, 4), dtype=torch.float32)

                success = False
                for _ in range(max_steps):
                    normalized = ((obs - obs_mean) / obs_std).astype(np.float32)
                    action = policy.act(
                        torch.from_numpy(normalized).unsqueeze(0),
                        text,
                        goal_tensor,
                        prev_action,
                        deterministic=True,
                    )[0, 0].numpy()
                    obs, _, terminated, truncated, info = wrapped.step(action)
                    prev_action = torch.from_numpy(action).unsqueeze(0)
                    if bool(info.get("is_success", wrapped.is_success)):
                        success = True
                        break
                    if terminated or truncated:
                        break

                episodes += 1
                successes += int(success)
                relation_successes += int(success)
                goal_distances.append(float(wrapped.goal_distance))
            finally:
                wrapped.close()
        per_relation[relation] = f"{relation_successes}/{episodes_per_relation}"

    return {
        "component": spec.name,
        "episodes": episodes,
        "successes": successes,
        "success_rate": round(successes / episodes, 4) if episodes else None,
        "mean_final_goal_distance_m": round(float(np.mean(goal_distances)), 4) if goal_distances else None,
        "per_relation": per_relation,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="pick_place")
    parser.add_argument("--policy-checkpoint", type=Path, default=Path("checkpoints/pick_place_bc.pt"))
    parser.add_argument("--parser-checkpoint", type=Path, default=Path("checkpoints/shared_relation_parser.pt"))
    parser.add_argument("--episodes-per-relation", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=120)
    parser.add_argument("--seed", type=int, default=900_000)
    parser.add_argument("--out", type=Path, default=Path("results/diagnose_perturbations.json"))
    args = parser.parse_args()

    policy, policy_vocab, obs_mean, obs_std, _ = load_policy(args.policy_checkpoint)
    parser_ckpt = torch.load(args.parser_checkpoint, map_location="cpu", weights_only=False)
    parser_vocab = TextVocabulary.from_dict(parser_ckpt["vocab"])
    relation_parser = RelationParser(
        vocab_size=parser_vocab.size, hidden_dim=parser_ckpt["config"]["hidden_dim"]
    )
    relation_parser.load_state_dict(parser_ckpt["model_state"])
    relation_parser.eval()
    goals = {
        relation: np.asarray(goal, dtype=np.float32)
        for relation, goal in RelationGoalGrid.build(args.task).goals.items()
    }

    rows = []
    for name, spec in build_components().items():
        row = run_component(
            args.task,
            spec,
            policy,
            policy_vocab,
            parser_vocab,
            relation_parser,
            goals,
            obs_mean,
            obs_std,
            episodes_per_relation=args.episodes_per_relation,
            max_steps=args.max_steps,
            seed_base=args.seed,
        )
        rows.append(row)
        print(
            f"{name:18s} success={row['successes']}/{row['episodes']} "
            f"({row['success_rate']}) mean_final_distance={row['mean_final_goal_distance_m']}m "
            f"{row['per_relation']}"
        )

    payload = {
        "task": args.task,
        "policy_checkpoint": str(args.policy_checkpoint),
        "episodes_per_relation": args.episodes_per_relation,
        "moderate_spec": get_spec("moderate").to_dict(),
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
