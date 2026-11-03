"""Rejection-sampling fine-tuning (RFT) for a language-conditioned policy.

The policy rolls itself out stochastically on fresh environment seeds.
Transitions belonging to *successful* episodes are kept and used, together with
the demonstrations, to fine-tune the policy.  Unlike DAgger this needs no
expert, so it applies to every task, but it can only reinforce behaviour the
policy already achieves.

Seeds are drawn from a range disjoint from both the demonstration seeds and the
evaluation seeds, so no evaluation episode can leak into training.  Each seed is
used for exactly two rollouts that differ only in the action noise; the distance
between their terminal achieved goals is therefore a direct measure of sampling
diversity, which a collapsed Gaussian head would drive to zero.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch

from langact.envs.fetch_tasks import make_env
from langact.policies.language_policy import LanguagePolicy
from langact.policies.text_encoder import TextVocabulary

EVAL_SEED_BASE = 100_000
RFT_SEED_BASE = 500_000
ROLLS_PER_SEED = 2


@dataclass
class RFTConfig:
    rounds: int = 2
    samples_per_instruction: int = 12
    sample_temperature: float = 1.0
    max_steps: int = 150
    trivial_threshold: float = 0.08
    max_attempts_per_sample: int = 4
    seed: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


@torch.no_grad()
def sample_round(
    task: str,
    entries: list[dict],
    policy: LanguagePolicy,
    vocab: TextVocabulary,
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
    config: RFTConfig,
    *,
    round_index: int,
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray, np.ndarray, dict]:
    if RFT_SEED_BASE <= EVAL_SEED_BASE:
        raise ValueError("RFT seeds must not overlap the evaluation seed range")

    policy.eval()
    goal_mean = obs_mean[:3]
    goal_std = obs_std[:3]

    kept_observations: list[np.ndarray] = []
    kept_actions: list[np.ndarray] = []
    kept_texts: list[str] = []
    kept_goals: list[np.ndarray] = []
    kept_prev_actions: list[np.ndarray] = []

    pair_spreads: list[float] = []
    entry_spreads: list[float] = []
    collapsed_pairs = 0
    episodes = 0
    successes = 0
    trivial_skipped = 0
    std_total = 0.0
    std_count = 0

    pairs_per_entry = max(1, config.samples_per_instruction // ROLLS_PER_SEED)

    for entry_index, entry in enumerate(sorted(entries, key=lambda e: (e["relation"], e["seed"]))):
        instruction = str(entry["instruction"])
        goal = np.asarray(entry["goal"], dtype=np.float32)
        text = torch.from_numpy(vocab.encode(instruction)).unsqueeze(0)
        goal_vector = ((goal - goal_mean) / goal_std).astype(np.float32)
        goal_tensor = torch.from_numpy(goal_vector).unsqueeze(0)

        entry_terminals: list[np.ndarray] = []
        collected = 0
        attempts = 0
        while collected < pairs_per_entry and attempts < config.max_attempts_per_sample * pairs_per_entry:
            seed = RFT_SEED_BASE + config.seed + round_index * 100_000 + entry_index * 1_000 + attempts
            attempts += 1

            env = make_env(task, mask_goal=True, seed=seed, max_episode_steps=config.max_steps)
            try:
                env.reset(seed=seed)
                env.set_goal(goal)
                initial_distance = float(np.linalg.norm(env.last_achieved_goal - goal))
                if initial_distance < config.trivial_threshold:
                    trivial_skipped += 1
                    continue

                terminals: list[np.ndarray] = []
                for roll in range(ROLLS_PER_SEED):
                    noise_seed = seed * 10 + roll
                    torch.manual_seed(noise_seed)
                    np.random.seed(noise_seed % (2**32))

                    episodes += 1
                    episode_observations: list[np.ndarray] = []
                    episode_actions: list[np.ndarray] = []
                    episode_prev_actions: list[np.ndarray] = []
                    prev_action = torch.zeros((1, policy.action_dim), dtype=torch.float32)
                    success = False

                    obs, _ = env.reset(seed=seed)
                    env.set_goal(goal)
                    for _ in range(config.max_steps):
                        normalized = ((obs - obs_mean) / obs_std).astype(np.float32)
                        obs_tensor = torch.from_numpy(normalized).unsqueeze(0)
                        _, std = policy.forward(obs_tensor, text, goal_tensor, prev_action)
                        std_total += float(std.mean())
                        std_count += 1

                        action = policy.act(
                            obs_tensor,
                            text,
                            goal_tensor,
                            prev_action,
                            temperature=config.sample_temperature,
                        )[0, 0].numpy()

                        episode_observations.append(np.asarray(obs, dtype=np.float32).copy())
                        episode_actions.append(action.copy())
                        episode_prev_actions.append(prev_action[0].numpy().copy())
                        prev_action = torch.from_numpy(action).unsqueeze(0)

                        obs, _, terminated, truncated, info = env.step(action)
                        if bool(info.get("is_success", env.is_success)):
                            success = True
                            break
                        if terminated or truncated:
                            break
                    terminals.append(np.asarray(env.last_achieved_goal, dtype=np.float32).copy())

                    if success:
                        successes += 1
                        kept_observations.extend(episode_observations)
                        kept_actions.extend(episode_actions)
                        kept_prev_actions.extend(episode_prev_actions)
                        kept_texts.extend([instruction] * len(episode_observations))
                        kept_goals.extend([goal] * len(episode_observations))

                if len(terminals) == ROLLS_PER_SEED:
                    spread = float(np.linalg.norm(terminals[0] - terminals[1]))
                    pair_spreads.append(spread)
                    if spread < 1e-4:
                        collapsed_pairs += 1
                    entry_terminals.extend(terminals)
                    collected += 1
            finally:
                env.close()

        if len(entry_terminals) >= 2:
            entry_spreads.append(float(np.std(np.stack(entry_terminals), axis=0).mean()))

    if not kept_observations:
        raise RuntimeError(
            "RFT collected no successful trajectories; the policy cannot solve this task "
            f"yet (episodes={episodes}, successes={successes})"
        )

    stats = {
        "method": "rft",
        "round": round_index,
        "config": config.to_dict(),
        "instructions": len(entries),
        "episodes": episodes,
        "successes": successes,
        "success_rate": successes / episodes if episodes else 0.0,
        "trivial_starts_skipped": trivial_skipped,
        "kept_transitions": len(kept_observations),
        "transitions_per_success": len(kept_observations) / successes if successes else 0.0,
        "paired_noise_spread_m": float(np.mean(pair_spreads)) if pair_spreads else 0.0,
        "collapsed_pairs": collapsed_pairs,
        "pairs_measured": len(pair_spreads),
        "entry_terminal_spread_m": float(np.mean(entry_spreads)) if entry_spreads else 0.0,
        "policy_std_mean": std_total / std_count if std_count else 0.0,
    }
    return (
        np.stack(kept_observations),
        np.stack(kept_actions),
        kept_texts,
        np.stack(kept_goals),
        np.stack(kept_prev_actions),
        stats,
    )

