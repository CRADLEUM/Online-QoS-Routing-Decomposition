from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Transition:


    episode_key: str
    request_idx: int
    candidate_paths: tuple[tuple[int, ...], ...]
    action: int
    reward: float
    done: bool = True
    next_request_idx: int | None = None
    next_candidate_paths: tuple[tuple[int, ...], ...] | None = None


    residual: np.ndarray | None = None
    next_residual: np.ndarray | None = None


    discount: float | None = None


class ReplayBuffer:


    def __init__(self, capacity: int = 100_000, seed: int = 0):
        self.capacity = int(capacity)
        self._items: deque[Transition] = deque(maxlen=self.capacity)
        self._rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self._items)

    def push(self, transition: Transition) -> None:
        self._items.append(transition)

    def sample(self, batch_size: int) -> list[Transition]:
        n = min(int(batch_size), len(self._items))
        return self._rng.sample(list(self._items), n) if n else []

    def ready(self, minimum: int) -> bool:
        return len(self._items) >= int(minimum)
