"""DAgger with a nearest-demonstration correction expert.

A feed-forward BC policy leaves the demonstration manifold after small action
errors.  DAgger collects the states the student actually visits and labels
them with the action from the nearest demonstration state of the same
relation.  The policy is then fine-tuned on demonstrations + corrections.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from langact.envs.fetch_tasks import make_env
from langact.policies.language_policy import LanguagePolicy
from langact.policies.text_encoder import TextVocabulary
from langact.posttrain.reactive_expert import ReactivePickPlaceExpert, ReactivePushExpert


@dataclass
class RetrievalExpert:
    by_relation: dict[str, tuple[np.ndarray, np.ndarray]]
    obs_mean: np.ndarray
    obs_std: np.ndarray

    @classmethod
    def from_entries(
        cls,
        entries: list[dict],
        *,
        obs_mean: np.ndarray,
        obs_std: np.ndarray,
    ) -> "RetrievalExpert":
        grouped: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
        for entry in entries:
            data = np.load(entry["path"], allow_pickle=False)
            observations = np.asarray(data["observations"], dtype=np.float32)
            actions = np.asarray(data["actions"], dtype=np.float32)
            # Observations include the reset frame, actions do not; align the
            # state that produced each action.
            usable = min(observations.shape[0], actions.shape[0])
            observations = observations[:usable]
            actions = actions[:usable]
            normalized = (observations - obs_mean) / obs_std
            grouped.setdefault(entry["relation"], []).append((normalized, actions))

        by_relation: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for relation, chunks in grouped.items():
            states = np.concatenate([chunk[0] for chunk in chunks], axis=0)
            actions = np.concatenate([chunk[1] for chunk in chunks], axis=0)
            by_relation[relation] = (states.astype(np.float32), actions.astype(np.float32))
        return cls(by_relation=by_relation, obs_mean=obs_mean, obs_std=obs_std)

    def query(self, observation: np.ndarray, relation: str) -> tuple[np.ndarray, float]:
        states, actions = self.by_relation[relation]
        normalized = (observation - self.obs_mean) / self.obs_std
        distances = np.linalg.norm(states - normalized, axis=1)
        index = int(np.argmin(distances))
        return actions[index].copy(), float(distances[index])


@torch.no_grad()
def collect_corrections(
    task: str,
    train_entries: list[dict],
    policy: LanguagePolicy,
    vocab: TextVocabulary,
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
    *,
    rollouts_per_relation: int = 3,
    max_steps: int = 120,
    distance_threshold: float = 2.0,
    deterministic: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[str], dict]:
    expert = RetrievalExpert.from_entries(
        train_entries, obs_mean=obs_mean, obs_std=obs_std
    )
    grouped: dict[str, list[dict]] = {}
    for entry in train_entries:
        grouped.setdefault(entry["relation"], []).append(entry)

    observations: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    texts: list[str] = []
    rollouts = 0
    student_successes = 0
    skipped = 0

    for relation, entries in sorted(grouped.items()):
        for entry in entries[:rollouts_per_relation]:
            rollouts += 1
            seed = int(entry["seed"])
            instruction = entry["instruction"]
            env = make_env(task, mask_goal=True, seed=seed, max_episode_steps=max_steps)
            try:
                obs, _ = env.reset(seed=seed)
                env.set_goal(np.asarray(entry["goal"], dtype=np.float64))
                text = torch.from_numpy(vocab.encode(instruction)).unsqueeze(0)
                for _ in range(max_steps):
                    expert_action, distance = expert.query(obs, relation)
                    if distance <= distance_threshold:
                        observations.append(np.asarray(obs, dtype=np.float32).copy())
                        actions.append(expert_action)
                        texts.append(instruction)
                    else:
                        skipped += 1

                    normalized = ((obs - obs_mean) / obs_std).astype(np.float32)
                    obs_tensor = torch.from_numpy(normalized).unsqueeze(0)
                    action = policy.act(obs_tensor, text, deterministic=deterministic)[0, 0].numpy()
                    obs, _, terminated, truncated, info = env.step(action)
                    if bool(info.get("is_success", env.is_success)):
                        student_successes += 1
                        break
                    if terminated or truncated:
                        break
            finally:
                env.close()

    stats = {
        "rollouts": rollouts,
        "student_successes": student_successes,
        "student_success_rate": student_successes / rollouts if rollouts else 0.0,
        "corrections": len(observations),
        "skipped_far_states": skipped,
    }
    if not observations:
        raise RuntimeError(f"No corrections collected: {stats}")
    return (
        np.stack(observations),
        np.stack(actions),
        texts,
        stats,
    )


@torch.no_grad()
def collect_corrections_reactive(
    task: str,
    train_entries: list[dict],
    policy: LanguagePolicy,
    vocab: TextVocabulary,
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
    *,
    rollouts_per_relation: int = 5,
    max_steps: int = 150,
    deterministic: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[str], dict]:
    """Collect DAgger states labeled by the reactive scripted expert."""
    if task != "pick_place":
        raise ValueError("The reactive expert is currently implemented for pick_place only")

    grouped: dict[str, list[dict]] = {}
    for entry in train_entries:
        grouped.setdefault(entry["relation"], []).append(entry)

    observations: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    texts: list[str] = []
    rollouts = 0
    student_successes = 0

    for relation, entries in sorted(grouped.items()):
        for entry in entries[:rollouts_per_relation]:
            rollouts += 1
            seed = int(entry["seed"])
            instruction = entry["instruction"]
            env = make_env(task, mask_goal=True, seed=seed, max_episode_steps=max_steps)
            expert = ReactivePickPlaceExpert()
            try:
                obs, _ = env.reset(seed=seed)
                env.set_goal(np.asarray(entry["goal"], dtype=np.float64))
                text = torch.from_numpy(vocab.encode(instruction)).unsqueeze(0)
                for _ in range(max_steps):
                    expert_action = expert.act(env)
                    observations.append(np.asarray(obs, dtype=np.float32).copy())
                    actions.append(expert_action)
                    texts.append(instruction)

                    normalized = ((obs - obs_mean) / obs_std).astype(np.float32)
                    obs_tensor = torch.from_numpy(normalized).unsqueeze(0)
                    action = policy.act(obs_tensor, text, deterministic=deterministic)[0, 0].numpy()
                    obs, _, terminated, truncated, info = env.step(action)
                    if bool(info.get("is_success", env.is_success)):
                        student_successes += 1
                        break
                    if terminated or truncated:
                        break
            finally:
                env.close()

    stats = {
        "expert": "reactive",
        "rollouts": rollouts,
        "student_successes": student_successes,
        "student_success_rate": student_successes / rollouts if rollouts else 0.0,
        "corrections": len(observations),
    }
    if not observations:
        raise RuntimeError(f"No reactive corrections collected: {stats}")
    return np.stack(observations), np.stack(actions), texts, stats


@torch.no_grad()
def collect_corrections_push(
    task: str,
    train_entries: list[dict],
    policy: LanguagePolicy,
    vocab: TextVocabulary,
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
    *,
    rollouts_per_relation: int = 5,
    max_steps: int = 120,
    deterministic: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray, np.ndarray, dict]:
    """Collect DAgger states for Push, labeled by the reactive push expert."""
    if task != "push":
        raise ValueError("collect_corrections_push expects task='push'")

    grouped: dict[str, list[dict]] = {}
    for entry in train_entries:
        grouped.setdefault(entry["relation"], []).append(entry)

    observations: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    texts: list[str] = []
    goals: list[np.ndarray] = []
    prev_actions: list[np.ndarray] = []
    rollouts = 0
    student_successes = 0

    for relation, entries in sorted(grouped.items()):
        for entry in entries[:rollouts_per_relation]:
            rollouts += 1
            seed = int(entry["seed"])
            instruction = entry["instruction"]
            env = make_env(task, mask_goal=True, seed=seed, max_episode_steps=max_steps)
            expert = ReactivePushExpert()
            try:
                obs, _ = env.reset(seed=seed)
                env.set_goal(np.asarray(entry["goal"], dtype=np.float64))
                text = torch.from_numpy(vocab.encode(instruction)).unsqueeze(0)
                prev_action = torch.zeros((1, 4), dtype=torch.float32)
                for _ in range(max_steps):
                    expert_action = expert.act(env)
                    goal = np.asarray(env.last_goal, dtype=np.float32)
                    observations.append(np.asarray(obs, dtype=np.float32).copy())
                    actions.append(expert_action)
                    texts.append(instruction)
                    goals.append(goal)
                    prev_actions.append(prev_action[0].numpy().copy())

                    normalized = ((obs - obs_mean) / obs_std).astype(np.float32)
                    goal_vector = (goal - obs_mean[:3]) / obs_std[:3]
                    action = policy.act(
                        torch.from_numpy(normalized).unsqueeze(0),
                        text,
                        torch.from_numpy(goal_vector.astype(np.float32)).unsqueeze(0),
                        prev_action,
                        deterministic=deterministic,
                    )[0, 0].numpy()
                    obs, _, terminated, truncated, info = env.step(action)
                    prev_action = torch.from_numpy(action).unsqueeze(0)
                    if bool(info.get("is_success", env.is_success)):
                        student_successes += 1
                        break
                    if terminated or truncated:
                        break
            finally:
                env.close()

    stats = {
        "expert": "reactive_push",
        "rollouts": rollouts,
        "student_successes": student_successes,
        "student_success_rate": student_successes / rollouts if rollouts else 0.0,
        "corrections": len(observations),
    }
    if not observations:
        raise RuntimeError(f"No push corrections collected: {stats}")
    return (
        np.stack(observations),
        np.stack(actions),
        texts,
        np.stack(goals),
        np.stack(prev_actions),
        stats,
    )
