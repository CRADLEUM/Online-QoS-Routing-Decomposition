from __future__ import annotations

import time
from dataclasses import dataclass


def pin_threads(n: int = 1) -> None:

    try:
        import torch
        torch.set_num_threads(int(n))
    except ImportError:
        pass


@dataclass
class TimingStats:
    count: int
    median_ns: float
    p95_ns: float
    p99_ns: float
    max_ns: float
    mean_ns: float

    def as_dict(self, unit: str = "ms") -> dict:
        div = {"ns": 1.0, "us": 1e3, "ms": 1e6, "s": 1e9}[unit]
        return {f"count": self.count,
                f"median_{unit}": round(self.median_ns / div, 6),
                f"p95_{unit}": round(self.p95_ns / div, 6),
                f"p99_{unit}": round(self.p99_ns / div, 6),
                f"max_{unit}": round(self.max_ns / div, 6),
                f"mean_{unit}": round(self.mean_ns / div, 6)}


def summarise_ns(samples) -> TimingStats:
    xs = sorted(int(s) for s in samples)
    if not xs:
        return TimingStats(0, 0.0, 0.0, 0.0, 0.0, 0.0)

    def q(p: float) -> float:
        idx = min(len(xs) - 1, max(0, int(round(p * (len(xs) - 1)))))
        return float(xs[idx])

    return TimingStats(count=len(xs), median_ns=q(0.50), p95_ns=q(0.95),
                       p99_ns=q(0.99), max_ns=float(xs[-1]),
                       mean_ns=sum(xs) / len(xs))


class Stopwatch:


    __slots__ = ("elapsed_ns", "_t0")

    def __enter__(self) -> "Stopwatch":
        self.elapsed_ns = 0
        self._t0 = time.perf_counter_ns()
        return self

    def __exit__(self, *exc) -> None:
        self.elapsed_ns = time.perf_counter_ns() - self._t0


def warm_up(fn, rounds: int = 20) -> None:

    for _ in range(max(0, int(rounds))):
        fn()
