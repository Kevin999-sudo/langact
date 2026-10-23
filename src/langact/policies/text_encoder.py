"""Lightweight bag-of-words instruction encoder.

Hyphenated spatial compounds are split into component words so that a
held-out compound such as ``back-right`` is represented by words seen during
training (``back`` and ``right``).  This is deliberate: the composition split
tests recombination, not a new vocabulary item.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


@dataclass
class TextVocabulary:
    tokens: list[str]

    @classmethod
    def build(cls, instructions: list[str]) -> "TextVocabulary":
        vocab = sorted({token for text in instructions for token in tokenize(text)})
        return cls(tokens=vocab)

    @property
    def size(self) -> int:
        return len(self.tokens)

    def encode(self, text: str) -> np.ndarray:
        vector = np.zeros(self.size, dtype=np.float32)
        index = {token: i for i, token in enumerate(self.tokens)}
        for token in tokenize(text):
            i = index.get(token)
            if i is not None:
                vector[i] = 1.0
        return vector

    def to_dict(self) -> dict:
        return {"tokens": self.tokens}

    @classmethod
    def from_dict(cls, data: dict) -> "TextVocabulary":
        return cls(tokens=list(data["tokens"]))
