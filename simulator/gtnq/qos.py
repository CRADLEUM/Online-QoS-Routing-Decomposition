from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .graph import A_BW_FREE, A_DELAY, A_LOSS, SparseGraph

EPS = 1e-12
TOL = 1e-9


def loss_to_cost(loss: float) -> float:

    return -math.log(max(1.0 - loss, EPS))


def cost_to_loss(cost: float) -> float:
    return 1.0 - math.exp(-cost)


@dataclass(frozen=True)
class QoSClass:


    name: str
    d_max: float
    b_min: float
    l_max: float
    weight: float = 1.0

    @property
    def c_max(self) -> float:
        return loss_to_cost(self.l_max)


@dataclass(frozen=True)
class Request:


    idx: int
    src: int
    dst: int
    qos: QoSClass
    bandwidth: float
    arrival: float = 0.0
    duration: float = math.inf

    @property
    def d_max(self) -> float:
        return self.qos.d_max

    @property
    def b_min(self) -> float:
        return max(self.qos.b_min, self.bandwidth)

    @property
    def l_max(self) -> float:
        return self.qos.l_max


@dataclass
class PathEval:


    path: list[int]
    rows: list[int]
    delay: float
    bottleneck_bw: float
    loss: float
    hops: int
    feasible_delay: bool
    feasible_bw: bool
    feasible_loss: bool
    violations: tuple[str, ...] = field(default_factory=tuple)

    @property
    def satisfied(self) -> bool:

        return self.feasible_delay and self.feasible_bw and self.feasible_loss


def evaluate_path(graph: SparseGraph, path, request: Request,
                  residual: bool = True) -> PathEval:

    if path is None or len(path) < 2:
        raise ValueError("path must contain at least two nodes")
    if int(path[0]) != request.src or int(path[-1]) != request.dst:
        raise ValueError(
            f"path runs {path[0]}->{path[-1]}, request is {request.src}->{request.dst}"
        )
    if len(set(map(int, path))) != len(path):
        raise ValueError("path revisits a node")

    rows = graph.rows_for_path(path)
    attr = graph.edge_attr
    bw_col = A_BW_FREE if residual else 1
    delay = float(attr[rows, A_DELAY].sum())
    bottleneck = float(attr[rows, bw_col].min())
    cost = float(sum(loss_to_cost(x) for x in attr[rows, A_LOSS]))
    loss = cost_to_loss(cost)

    ok_d = delay <= request.d_max + TOL
    ok_b = bottleneck >= request.b_min - TOL
    ok_l = loss <= request.l_max + TOL
    bad = tuple(
        name for name, ok in (("delay", ok_d), ("bandwidth", ok_b), ("loss", ok_l))
        if not ok
    )
    return PathEval(
        path=[int(x) for x in path], rows=rows, delay=delay, bottleneck_bw=bottleneck,
        loss=loss, hops=len(rows), feasible_delay=ok_d, feasible_bw=ok_b,
        feasible_loss=ok_l, violations=bad,
    )


def classes_from_config(entries) -> list[QoSClass]:
    return [QoSClass(**dict(e)) for e in entries]


def sample_requests(graph: SparseGraph, classes: list[QoSClass], count: int,
                    rng: np.random.Generator, bandwidth_range=(0.0, 0.0),
                    start_idx: int = 0, poisson_load: float | None = None,
                    mean_duration: float = 60.0) -> list[Request]:

    weights = np.asarray([c.weight for c in classes], dtype=float)
    weights = weights / weights.sum()
    out: list[Request] = []
    clock = 0.0
    for k in range(count):
        src, dst = rng.choice(graph.n, size=2, replace=False).tolist()
        qos = classes[int(rng.choice(len(classes), p=weights))]
        lo, hi = bandwidth_range
        bw = float(rng.uniform(lo, hi)) if hi > lo else 0.0
        if poisson_load:
            clock += float(rng.exponential(1.0 / poisson_load))
            duration = float(rng.exponential(mean_duration))
        else:
            clock, duration = 0.0, math.inf
        out.append(Request(idx=start_idx + k, src=int(src), dst=int(dst), qos=qos,
                           bandwidth=bw, arrival=clock, duration=duration))
    return out
