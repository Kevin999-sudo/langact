"""Dataset loading for demonstration transitions."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from langact.policies.text_encoder import TextVocabulary


@dataclass
class DemoIndex:
    task: str
    entries: list[dict]
    task_dir: Path

    @classmethod
    def load(cls, task_dir: Path, task: str) -> "DemoIndex":
        index_path = task_dir / "index.jsonl"
        entries = [
            json.loads(line)
            for line in index_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        return cls(task=task, entries=entries, task_dir=task_dir)


class TransitionDataset(Dataset):
    def __init__(
        self,
        entries: list[dict],
        *,
        chunk_size: int = 1,
        vocab: TextVocabulary | None = None,
        obs_mean: np.ndarray | None = None,
        obs_std: np.ndarray | None = None,
    ):
        if chunk_size < 1:
            raise ValueError("chunk_size must be >= 1")
        self.entries = entries
        self.chunk_size = chunk_size
        self._observations: list[np.ndarray] = []
        self._actions: list[np.ndarray] = []
        self._texts: list[str] = []
        self._goals: list[np.ndarray] = []
        self._prev_actions: list[np.ndarray] = []

        for entry in entries:
            data = np.load(entry["path"], allow_pickle=False)
            observations = np.asarray(data["observations"], dtype=np.float32)
            actions = np.asarray(data["actions"], dtype=np.float32)
            instruction = str(data["instruction"])
            goal = np.asarray(entry["goal"], dtype=np.float32)
            max_start = actions.shape[0] - chunk_size + 1
            for t in range(max_start):
                self._observations.append(observations[t])
                self._actions.append(actions[t : t + chunk_size])
                self._texts.append(instruction)
                self._goals.append(goal)
                self._prev_actions.append(
                    actions[t - 1] if t > 0 else np.zeros(actions.shape[1], dtype=np.float32)
                )

        if not self._observations:
            raise ValueError("No transitions found")

        all_obs = np.stack(self._observations)
        self.obs_mean = (
            np.asarray(obs_mean, dtype=np.float32)
            if obs_mean is not None
            else all_obs.mean(axis=0).astype(np.float32)
        )
        self.obs_std = (
            np.asarray(obs_std, dtype=np.float32)
            if obs_std is not None
            else (all_obs.std(axis=0) + 1e-6).astype(np.float32)
        )
        self.vocab = vocab or TextVocabulary.build(self._texts)
        self._text_vectors = np.stack([self.vocab.encode(text) for text in self._texts])
        self._goal_vectors = np.stack(
            [
                (goal - self.obs_mean[:3]) / self.obs_std[:3]
                for goal in self._goals
            ]
        ).astype(np.float32)

    def __len__(self) -> int:
        return len(self._observations)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        obs = (self._observations[index] - self.obs_mean) / self.obs_std
        return {
            "obs": torch.from_numpy(obs.astype(np.float32)),
            "text": torch.from_numpy(self._text_vectors[index]),
            "goal": torch.from_numpy(self._goal_vectors[index]),
            "prev_action": torch.from_numpy(self._prev_actions[index]),
            "action": torch.from_numpy(self._actions[index]),
        }

    @property
    def obs_dim(self) -> int:
        return int(self._observations[0].shape[0])

    @property
    def action_dim(self) -> int:
        return int(self._actions[0].shape[-1])


class HistoryTransitionDataset(Dataset):
    def __init__(
        self,
        entries: list[dict],
        *,
        history_length: int,
        chunk_size: int = 1,
        vocab: TextVocabulary | None = None,
        obs_mean: np.ndarray | None = None,
        obs_std: np.ndarray | None = None,
    ):
        if history_length < 1:
            raise ValueError("history_length must be >= 1")
        if chunk_size < 1:
            raise ValueError("chunk_size must be >= 1")
        self.entries = entries
        self.history_length = history_length
        self.chunk_size = chunk_size
        self._observations: list[np.ndarray] = []
        self._actions: list[np.ndarray] = []
        self._texts: list[str] = []
        self._goals: list[np.ndarray] = []
        self._prev_actions: list[np.ndarray] = []

        for entry in entries:
            data = np.load(entry["path"], allow_pickle=False)
            observations = np.asarray(data["observations"], dtype=np.float32)
            actions = np.asarray(data["actions"], dtype=np.float32)
            instruction = str(data["instruction"])
            goal = np.asarray(entry["goal"], dtype=np.float32)
            max_start = actions.shape[0] - chunk_size + 1
            for t in range(history_length - 1, max_start):
                history = observations[t - history_length + 1 : t + 1]
                if history.shape[0] < history_length:
                    pad = np.repeat(history[:1], history_length - history.shape[0], axis=0)
                    history = np.concatenate([pad, history], axis=0)
                self._observations.append(history)
                self._actions.append(actions[t : t + chunk_size])
                self._texts.append(instruction)
                self._goals.append(goal)
                self._prev_actions.append(
                    actions[t - 1] if t > 0 else np.zeros(actions.shape[1], dtype=np.float32)
                )

        if not self._observations:
            raise ValueError("No transitions found")

        all_obs = np.concatenate(self._observations, axis=0)
        self.obs_mean = (
            np.asarray(obs_mean, dtype=np.float32)
            if obs_mean is not None
            else all_obs.mean(axis=0).astype(np.float32)
        )
        self.obs_std = (
            np.asarray(obs_std, dtype=np.float32)
            if obs_std is not None
            else (all_obs.std(axis=0) + 1e-6).astype(np.float32)
        )
        self.vocab = vocab or TextVocabulary.build(self._texts)
        self._text_vectors = np.stack([self.vocab.encode(text) for text in self._texts])
        self._goal_vectors = np.stack(
            [
                (goal - self.obs_mean[:3]) / self.obs_std[:3]
                for goal in self._goals
            ]
        ).astype(np.float32)

    def __len__(self) -> int:
        return len(self._observations)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        obs = (self._observations[index] - self.obs_mean) / self.obs_std
        return {
            "obs": torch.from_numpy(obs.astype(np.float32)),
            "text": torch.from_numpy(self._text_vectors[index]),
            "goal": torch.from_numpy(self._goal_vectors[index]),
            "prev_action": torch.from_numpy(self._prev_actions[index]),
            "action": torch.from_numpy(self._actions[index]),
        }

    @property
    def obs_dim(self) -> int:
        return int(self._observations[0].shape[-1])

    @property
    def action_dim(self) -> int:
        return int(self._actions[0].shape[-1])


class CorrectionDataset(Dataset):
    """In-memory states with expert correction actions."""

    def __init__(
        self,
        observations: np.ndarray,
        actions: np.ndarray,
        texts: list[str],
        *,
        vocab: TextVocabulary,
        obs_mean: np.ndarray,
        obs_std: np.ndarray,
        goals: np.ndarray | None = None,
        prev_actions: np.ndarray | None = None,
    ):
        if len(observations) != len(actions) or len(observations) != len(texts):
            raise ValueError("observations/actions/texts must have the same length")
        self.observations = np.asarray(observations, dtype=np.float32)
        self.actions = np.asarray(actions, dtype=np.float32)
        self.texts = list(texts)
        self.vocab = vocab
        self.obs_mean = np.asarray(obs_mean, dtype=np.float32)
        self.obs_std = np.asarray(obs_std, dtype=np.float32)
        self._text_vectors = np.stack([vocab.encode(text) for text in self.texts])
        if goals is None:
            goals = np.zeros((len(self.observations), 3), dtype=np.float32)
        self._goal_vectors = (
            (np.asarray(goals, dtype=np.float32) - self.obs_mean[:3]) / self.obs_std[:3]
        )
        if prev_actions is None:
            prev_actions = np.zeros((len(self.observations), 4), dtype=np.float32)
        self._prev_actions = np.asarray(prev_actions, dtype=np.float32)

    def __len__(self) -> int:
        return len(self.observations)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        obs = (self.observations[index] - self.obs_mean) / self.obs_std
        return {
            "obs": torch.from_numpy(obs.astype(np.float32)),
            "text": torch.from_numpy(self._text_vectors[index]),
            "goal": torch.from_numpy(self._goal_vectors[index]),
            "prev_action": torch.from_numpy(self._prev_actions[index]),
            "action": torch.from_numpy(self.actions[index]).unsqueeze(0),
        }


def split_by_relation(
    index: DemoIndex,
    *,
    test_relations: set[str],
) -> tuple[list[dict], list[dict]]:
    train_entries = [e for e in index.entries if e["relation"] not in test_relations]
    test_entries = [e for e in index.entries if e["relation"] in test_relations]
    if not train_entries or not test_entries:
        raise ValueError(
            f"Split produced empty side: train={len(train_entries)} test={len(test_entries)}"
        )
    return train_entries, test_entries
