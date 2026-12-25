from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

from .. import oracle
from ..graph import SparseGraph
from ..qos import Request, evaluate_path, loss_to_cost
from .base import Decision


BANDWIDTH_TOL = 1e-9
ADDITIVE_TOL = 1e-12


@dataclass
class ExactSearchStats:

    objective: str
    expanded: int = 0
    edges_considered: int = 0
    edges_preprocessed: int = 0
    labels_generated: int | None = None
    labels_dominated: int | None = None
    peak_queue: int | None = None
    objective_value: float | None = None


class _CountingAdjacency:

    def __init__(self, adjacency, stats: ExactSearchStats):
        self.adjacency = adjacency
        self.stats = stats

    def __getitem__(self, node):
        outgoing = self.adjacency[node]
        self.stats.expanded += 1
        self.stats.edges_considered += len(outgoing)
        return outgoing


def _check_request(graph: SparseGraph, request: Request) -> None:
    if not (0 <= request.src < graph.n and 0 <= request.dst < graph.n):
        raise ValueError("Request endpoints are outside the graph")
    if request.src == request.dst:
        raise ValueError("This simulator requires distinct source and destination")
    if not (math.isfinite(request.d_max) and request.d_max >= 0
            and math.isfinite(request.b_min) and request.b_min >= 0
            and math.isfinite(request.l_max) and 0 <= request.l_max < 1):
        raise ValueError("Request bounds must be finite and within their physical ranges")


def _validated_decision(graph: SparseGraph, request: Request, path,
                        stats: ExactSearchStats) -> Decision:
    if path is None:
        return Decision(None, rejected=True, expanded=stats.expanded,
                        note="Exact search exhausted: no feasible path")
    if not evaluate_path(graph, path, request).satisfied:
        raise RuntimeError("Exact search returned a path rejected by the shared validator")
    return Decision(path=list(path), expanded=stats.expanded)


class ExactMinDelay:

    name = "exact_min_delay"
    validates = True

    def __init__(self):
        self.last_stats = ExactSearchStats(objective="delay")

    def reset(self, graph: SparseGraph) -> None:
        self.last_stats = ExactSearchStats(objective="delay")

    def route(self, graph: SparseGraph, request: Request, adj=None) -> Decision:
        _check_request(graph, request)
        self.last_stats = ExactSearchStats(objective="delay")
        adjacency = graph.adjacency() if adj is None else adj
        counted = _CountingAdjacency(adjacency, self.last_stats)
        result = oracle.solve_request(graph, request, adj=counted)
        self.last_stats.objective_value = result.delay
        return _validated_decision(graph, request, result.path, self.last_stats)


class ExactInverseBandwidth:

    name = "exact_inverse_bandwidth"
    validates = True

    def __init__(self):
        self.last_stats = self._new_stats()

    @staticmethod
    def _new_stats() -> ExactSearchStats:
        return ExactSearchStats(objective="sum_inverse_residual_bandwidth",
                                labels_generated=0, labels_dominated=0, peak_queue=0)

    def reset(self, graph: SparseGraph) -> None:
        self.last_stats = self._new_stats()

    def route(self, graph: SparseGraph, request: Request, adj=None) -> Decision:
        _check_request(graph, request)
        stats = self.last_stats = self._new_stats()
        adjacency = graph.adjacency() if adj is None else adj
        loss_limit = loss_to_cost(request.l_max)

        pruned = [[] for _ in range(graph.n)]
        for node in range(graph.n):
            stats.edges_preprocessed += len(adjacency[node])
            for nxt, delay, bandwidth, loss, *_ in adjacency[node]:
                if not (math.isfinite(delay) and delay > 0
                        and math.isfinite(bandwidth) and bandwidth >= -BANDWIDTH_TOL
                        and math.isfinite(loss) and 0 <= loss < 1):
                    raise ValueError("Exact search requires valid finite physical link attributes")
                if bandwidth < request.b_min - BANDWIDTH_TOL:
                    continue
                inverse = 1.0 / bandwidth if bandwidth > 0 else math.inf
                pruned[node].append((int(nxt), delay, loss_to_cost(loss), inverse))

        queue = [(0.0, 0.0, 0.0, int(request.src), (int(request.src),))]
        stats.labels_generated = stats.peak_queue = 1
        settled: dict[int, list[tuple[float, float, float]]] = {}
        while queue:
            objective, delay, loss, node, path = heapq.heappop(queue)
            if node == request.dst:
                stats.objective_value = objective
                return _validated_decision(graph, request, path, stats)

            labels = settled.setdefault(node, [])
            if any(o <= objective and d <= delay and l <= loss for o, d, l in labels):
                stats.labels_dominated += 1
                continue
            labels.append((objective, delay, loss))
            stats.expanded += 1
            stats.edges_considered += len(pruned[node])

            for nxt, edge_delay, edge_loss, edge_inverse in pruned[node]:
                if nxt in path:
                    continue
                next_delay = delay + edge_delay
                next_loss = loss + edge_loss
                if (next_delay > request.d_max + ADDITIVE_TOL
                        or next_loss > loss_limit + ADDITIVE_TOL):
                    continue
                next_objective = objective + edge_inverse
                if any(o <= next_objective and d <= next_delay and l <= next_loss
                       for o, d, l in settled.get(nxt, ())):
                    stats.labels_dominated += 1
                    continue
                heapq.heappush(queue, (next_objective, next_delay, next_loss,
                                       nxt, path + (nxt,)))
                stats.labels_generated += 1
            stats.peak_queue = max(stats.peak_queue, len(queue))

        return _validated_decision(graph, request, None, stats)
