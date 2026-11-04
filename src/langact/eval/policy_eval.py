"""Roll out a language-conditioned policy on recorded demo seeds."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import torch

from langact.envs.fetch_tasks import make_env
from langact.policies.act_policy import ACTConfig, ACTPolicy
from langact.policies.language_policy import LanguagePolicy
from langact.policies.text_encoder import TextVocabulary


def load_policy(
    checkpoint_path: Path,
) -> tuple[LanguagePolicy | ACTPolicy, TextVocabulary, np.ndarray, np.ndarray, dict]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    vocab = TextVocabulary.from_dict(checkpoint["vocab"])
    model_type = config.get("model_type", "mlp")
    if model_type == "act":
        policy = ACTPolicy(
            ACTConfig(
                obs_dim=config["obs_dim"],
                vocab_size=vocab.size,
                action_dim=config["action_dim"],
                text_dim=config["text_dim"],
                min_std=config["min_std"],
                chunk_size=config.get("chunk_size", 1),
                goal_dim=config.get("goal_dim", 0),
                prev_action_dim=config.get("prev_action_dim", 0),
                history_length=config.get("history_length", 1),
                d_model=config.get("d_model", config.get("hidden_dim", 128)),
                nhead=config.get("nhead", 4),
                num_encoder_layers=config.get("num_encoder_layers", 2),
                num_decoder_layers=config.get("num_decoder_layers", 2),
                dim_feedforward=config.get("dim_feedforward", 256),
                dropout=config.get("dropout", 0.1),
            )
        )
    else:
        policy = LanguagePolicy(
            obs_dim=config["obs_dim"],
            vocab_size=vocab.size,
            action_dim=config["action_dim"],
            text_dim=config["text_dim"],
            hidden_dim=config["hidden_dim"],
            min_std=config["min_std"],
            chunk_size=config.get("chunk_size", 1),
            goal_dim=config.get("goal_dim", 0),
            prev_action_dim=config.get("prev_action_dim", 0),
        )
    policy.load_state_dict(checkpoint["model_state"])
    policy.eval()
    return (
        policy,
        vocab,
        np.asarray(checkpoint["obs_mean"], dtype=np.float32),
        np.asarray(checkpoint["obs_std"], dtype=np.float32),
        checkpoint,
    )


@torch.no_grad()
def evaluate_entries(
    task: str,
    entries: list[dict],
    policy: LanguagePolicy | ACTPolicy,
    vocab: TextVocabulary,
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
    *,
    max_steps: int = 120,
    deterministic: bool = True,
    goal_provider: Callable[[dict], tuple[np.ndarray, dict]] | None = None,
) -> list[dict]:
    results: list[dict] = []
    for entry in entries:
        seed = int(entry["seed"])
        instruction = entry["instruction"]
        env = make_env(task, mask_goal=True, seed=seed, max_episode_steps=max_steps)
        try:
            obs, _ = env.reset(seed=seed)
            intended_goal = np.asarray(entry["goal"], dtype=np.float32)
            env.set_goal(intended_goal)
            if goal_provider is None:
                policy_goal = intended_goal
                provider_meta: dict = {}
            else:
                policy_goal, provider_meta = goal_provider(entry)
            text = torch.from_numpy(vocab.encode(instruction)).unsqueeze(0)
            goal_tensor = None
            if policy.goal_dim:
                goal_vector = (policy_goal - obs_mean[:3]) / obs_std[:3]
                goal_tensor = torch.from_numpy(goal_vector.astype(np.float32)).unsqueeze(0)
            prev_action = torch.zeros((1, 4), dtype=torch.float32)
            success = False
            steps = 0
            done = False
            while steps < max_steps and not done:
                normalized = ((obs - obs_mean) / obs_std).astype(np.float32)
                obs_tensor = torch.from_numpy(normalized).unsqueeze(0)
                prev_arg = prev_action if policy.prev_action_dim else None
                chunk = policy.act(
                    obs_tensor,
                    text,
                    goal_tensor,
                    prev_arg,
                    deterministic=deterministic,
                )[0].numpy()
                for action in chunk:
                    obs, _, terminated, truncated, info = env.step(action)
                    prev_action = torch.from_numpy(action).unsqueeze(0)
                    steps += 1
                    if bool(info.get("is_success", env.is_success)):
                        success = True
                        done = True
                        break
                    if terminated or truncated or steps >= max_steps:
                        done = True
                        break
            results.append(
                {
                    "seed": seed,
                    "instruction": instruction,
                    "relation": entry["relation"],
                    "policy_goal": np.asarray(policy_goal, dtype=np.float32).tolist(),
                    "success": success,
                    "steps": steps,
                    **provider_meta,
                }
            )
        finally:
            env.close()
    return results


def summarize(results: list[dict]) -> dict:
    successes = sum(int(r["success"]) for r in results)
    return {
        "episodes": len(results),
        "successes": successes,
        "success_rate": successes / len(results) if results else 0.0,
        "mean_steps": float(np.mean([r["steps"] for r in results])) if results else 0.0,
    }
